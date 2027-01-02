//! C: 公開AIモデル Mapperatorinator V32 (MIT) で譜面を作る。

pub mod decode;
pub mod flow;
pub mod gpu;
pub mod mania;
pub mod mel;
pub mod model;
mod post;
pub mod setup;
mod taiko;
pub mod tokens;

use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Arc, Weak};

use anyhow::{Result, bail};

use crate::analysis::{FPS, Features};
use crate::audio::Audio;
use crate::check;
use crate::generate::{Made, Options, Song, quiet_limit, set_breaks, timing_shell};
use crate::math::interp;
use crate::osufile::{Beatmap, HitObject, Kind, Mode};
pub use flow::jump;
pub use model::{Device, Model};
pub use tokens::Ruleset;

/// AIに渡す音（16kHz モノラル、最大音量を 1 にそろえる）。
/// 元の実装は、折り返しを防がずただ直線でつないで 16kHz にした音を使っている。きれいに変換すると
/// 高い音の見え方が変わってしまうので、同じ方法に合わせる。
pub fn listen_track(audio: &Audio) -> Vec<f32> {
    let y = audio.mono(audio.rate);
    let step = audio.rate as f64 / decode::RATE as f64;
    let mut x: Vec<f32> = (0..)
        .map(|k| k as f64 * step)
        .map(|p| (p as usize, p.fract() as f32))
        .take_while(|(i, f)| i + (*f > 0.0) as usize <= y.len().saturating_sub(1) && !y.is_empty())
        .map(|(i, f)| if f > 0.0 { y[i] * (1.0 - f) + y[i + 1] * f } else { y[i] })
        .collect();
    let top = x.iter().fold(0f32, |m, v| m.max(v.abs()));
    if top > 0.0 {
        x.iter_mut().for_each(|v| *v /= top);
    }
    x
}

/// 試作に使う長さ (秒) と、そこの★が曲全体の★に占める割合（人の譜面 150 枚での中央値）
const TRIAL: f64 = 25.0;
const TRIAL_SHARE: f64 = 0.92;
const TRIES: usize = 2;
/// 狙いとの差がこれ以内なら、指示を直さない
const CLOSE: f64 = 0.35;
/// 「★を合わせる」(`Options::careful`) で、全体を作る回数の上限と、作り直しをやめる差
const CAREFUL_TRIES: usize = 4;
const CAREFUL_CLOSE: f64 = 0.3;
/// 指示を1上げたときに上がる★（3曲の実測）。8 より上は指示しても★が上がらない
const SLOPE: f64 = 0.93;
const MIN_ASK: f64 = 1.0;
const MAX_ASK: f64 = 8.0;
/// osu!mania は同時押しを減らして、catch は横の動きを狭めて★を下げられるので、その分だけ難しめに作らせる
const LIFT: f64 = 0.25;
const LIFT_CATCH: f64 = 0.5;
/// osu! はジャンプを自然に整えるだけにし、AIが元の難易度でバランスよく作れるようにする
const LIFT_STD: f64 = 0.0;

/// 曲中では、無音がこれだけ (秒) 続いたらノーツを置かない。短い「止め」は曲の一部とみなす
const REST: f64 = 1.0;
/// 無音に入る手前で切ったスピナーは、これより短ければ (ms) 置かない
const MIN_SPIN: i32 = 500;

/// 何を作るか
pub enum Job {
    /// 曲全体。AIは★をきっちり守らないので、先に一部を試作して指示を合わせる
    Whole,
    /// start..end (ms) の前後だけ。ask は曲全体を作ったときの指示 (`Made::ask`)、
    /// jump はそのジャンプの大きさ (`jump`)
    Part { start: i32, end: i32, ask: f64, jump: Option<f64> },
}

/// 同じ曲で分かった (指示, 結果の★)。ほかの難易度を作るとき、試作の代わりにする。
/// AIは曲と拍と★の指示（mania では鍵数と長押しの率も）だけで作るので、ほかの設定 (`Options`) が
/// 違っても使ってよい。
#[derive(Default)]
pub struct Known {
    song: Weak<Features>,
    /// 拍の区間 (始まり, 1拍)
    beats: Vec<(f64, f64)>,
    /// 遊び方と長押しの率とすっきり設定
    game: (Mode, Option<f64>, bool),
    pairs: Vec<(f64, f64)>,
}

impl Known {
    const MOST: usize = 16;
    /// ★がこれより離れた結果は当てにしない。ずれ方は★によって変わることがある
    const REACH: f64 = 1.5;

    /// song について分かっていること。前と違う曲や拍、遊び方なら、空から始める。
    fn of(&mut self, song: &Song, opt: &Options) -> &mut Self {
        let now = Arc::downgrade(&song.features);
        let beats: Vec<_> = song.tempo.segments.iter().map(|s| (s.time, s.beat_length)).collect();
        let game = (opt.mode, opt.slider, opt.clean && opt.mode == Mode::Std);
        if !self.song.ptr_eq(&now) || self.beats != beats || self.game != game {
            *self = Self { song: now, beats, game, pairs: vec![] };
        }
        self
    }

    fn add(&mut self, ask: f64, got: f64) {
        if !(MIN_ASK < ask && ask < MAX_ASK) {
            return; // 頭打ちの結果からは、ほかの★での効き方が分からない
        }
        if self.pairs.len() == Self::MOST {
            self.pairs.remove(0);
        }
        self.pairs.push((ask, got));
    }

    /// 狙いに近い結果
    fn near(&self, stars: f64) -> Vec<(f64, f64)> {
        self.pairs.iter().copied().filter(|p| (p.1 - stars).abs() < Self::REACH).collect()
    }
}

fn lift_for(song: &Song, stars: f64, mode: Mode) -> f64 {
    match mode {
        Mode::Mania(_) => LIFT,
        Mode::Catch => LIFT_CATCH,
        // 遅い曲ややさしい譜面では、広げても★があまり上がらない
        Mode::Std => {
            let beat = song.tempo.segments.iter().map(|s| s.beat_length).fold(f64::MAX, f64::min);
            LIFT_STD * interp(beat, &[0.36, 0.5], &[1.0, 0.4]) * interp(stars, &[2.5, 4.0], &[0.5, 1.0])
        }
        Mode::Taiko => 0.0,
    }
}

fn eased_log(mode: Mode, raw: f64, got: f64, log: &dyn Fn(&str)) {
    if got < raw || mode == Mode::Std && got != raw {
        let how = match mode {
            Mode::Std => "ジャンプの幅と短い連打の数を整えて",
            Mode::Catch => "横の動きを狭めて",
            _ => "同時押しを減らして",
        };
        log(&format!("★{raw:.2} だったので、{how} ★{got:.2} にしました"));
    }
}

#[cfg(test)]
fn format_eta(elapsed_secs: f64, done: usize, total: usize) -> String {
    if done == 0 || done >= total {
        return String::new();
    }
    let secs = (elapsed_secs / done as f64 * (total - done) as f64).round() as u64;
    if secs >= 60 {
        let (m, s) = (secs / 60, secs % 60);
        if s == 0 { format!("（あと約 {m}分）") } else { format!("（あと約 {m}分{s:02}秒）") }
    } else {
        format!("（あと約 {}秒）", secs.max(1))
    }
}

fn format_progress(done: usize, total: usize, elapsed_secs: Option<f64>, tokens: usize) -> String {
    let mut parts = vec![format!("{done}/{total}")];
    if let Some(secs) = elapsed_secs {
        if secs > 0.05 && tokens > 0 {
            let tps = tokens as f64 / secs;
            parts.push(format!("{tps:.0} tok/s"));
        }
        if done > 1 && done < total {
            let rem = (secs / (done - 1) as f64 * (total - done) as f64).round() as u64;
            let eta = if rem >= 60 {
                let (m, s) = (rem / 60, rem % 60);
                if s == 0 { format!("あと約 {m}分") } else { format!("あと約 {m}分{s:02}秒") }
            } else {
                format!("あと約 {}秒", rem.max(1))
            };
            parts.push(eta);
        }
    }
    format!("（{}）", parts.join("、"))
}

fn rounded_ask(tried: &[(f64, f64)], aim: f64, lift: f64) -> f64 {
    let ask = next_ask(tried, aim);
    if lift > 0.0 { (ask * 2.0).round() / 2.0 } else { ask }
}

/// 同じ曲・同じ遊び方・同じ長押し設定の複数の難易度を、GPU でまとめて作る。
/// 1件だけ・CPU のときは `make_map_knowing` と同じ。
pub fn make_maps_knowing(
    model: &mut Model,
    song: &Song,
    audio: &[f32],
    items: &[(Options, f64)],
    known: &mut Known,
    log: &dyn Fn(&str),
) -> Result<Vec<Made>> {
    if !model.on_gpu() || items.len() <= 1 {
        return items
            .iter()
            .map(|(opt, stars)| make_map_knowing(model, song, audio, *stars, opt, Job::Whole, known, log))
            .collect();
    }
    let first_opt = &items[0].0;
    let mode = first_opt.mode;
    debug_assert!(items.iter().all(|(o, _)| o.mode == mode && o.slider == first_opt.slider));
    let trial = (song.end - song.start > 2.5 * TRIAL).then(|| busiest(song));
    let stop = model.stop.clone();

    // まだこの曲の傾向が分からない長い曲は、最初の1つで試作して全体を合わせる
    if let Some(range) = trial
        && known
            .of(song, first_opt)
            .near(items[0].1.clamp(1.0, 9.0) + lift_for(song, items[0].1, mode))
            .is_empty()
    {
        let stars0 = items[0].1.clamp(1.0, 9.0);
        let lift0 = lift_for(song, stars0, mode);
        let aim0 = stars0 + lift0;
        let mut ask = rounded_ask(&[], aim0, lift0);
        let mut tried = vec![];
        for _ in 0..TRIES {
            let (_, raw) = attempt(model, song, audio, stars0, ask, first_opt, Some(range), &|p, eta| {
                log(&format!("AIで難しさを合わせています {p}%{eta}"))
            })?;
            let est = raw / TRIAL_SHARE;
            tried.push((ask, est));
            let next = rounded_ask(&tried, aim0, lift0);
            let settled = (est - aim0).abs() < CLOSE || (next - ask).abs() < 0.3;
            ask = next;
            if settled {
                break;
            }
        }
        tried.iter().for_each(|t| known.add(t.0, t.1));
    }

    let mut out = Vec::with_capacity(items.len());
    for chunk in items.chunks(model::MAX_BATCH) {
        if stop.load(Relaxed) {
            bail!("中止しました");
        }
        let specs: Vec<(Options, f64, f64, f64)> = chunk
            .iter()
            .map(|(opt, s)| {
                let stars = s.clamp(1.0, 9.0);
                let lift = lift_for(song, stars, mode);
                let aim = stars + lift;
                let ask = rounded_ask(&known.of(song, opt).near(aim), aim, lift);
                (opt.clone(), stars, ask, lift)
            })
            .collect();
        let n = specs.len();
        let batch_got = attempt_batch(model, song, audio, &specs, &|p, eta| {
            log(&format!("AIで生成中（{n}譜面まとめて） {p}%{eta}"))
        })?;
        for ((made, raw), (opt, stars, ask, _lift)) in batch_got.into_iter().zip(specs) {
            known.of(song, &opt).add(ask, raw);
            eased_log(mode, raw, made.stars, log);
            let need_retry = (opt.careful && (made.stars - stars).abs() >= CAREFUL_CLOSE)
                || (trial.is_none() && (made.stars - stars).abs() >= CLOSE);
            let mut best_made = if !need_retry || stop.load(Relaxed) {
                made
            } else {
                // 外れたものだけ、これまでの結果を使って作り直す
                let max_tries = if opt.careful { CAREFUL_TRIES - 1 } else { 1 };
                let close = if opt.careful { CAREFUL_CLOSE } else { CLOSE };
                let mut tried = vec![(ask, raw)];
                let mut best = (made, 0usize);
                let mut next = next_ask(&tried, stars + lift_for(song, stars, mode));
                let mut cur_ask = ask;
                for k in 0..max_tries {
                    let stuck = (next - cur_ask).abs() < if opt.careful { 0.05 } else { 0.3 };
                    if stuck && (!opt.careful || (best.0.stars - stars).abs() > 1.0) {
                        break;
                    }
                    log(&format!("★{:.2} でした。★{stars} に近づくよう作り直します", best.0.stars));
                    let retry_opt = Options { seed: opt.seed.wrapping_add((k + 1) as u64), ..opt.clone() };
                    let got = attempt(model, song, audio, stars, next, &retry_opt, None, &|p, eta| {
                        log(&format!("AIで生成中（{}回目） {p}%{eta}", k + 2))
                    });
                    let (m2, raw2) = match got {
                        Ok(v) => v,
                        Err(_) if stop.load(Relaxed) => break,
                        Err(e) => {
                            log(&format!("作り直しに失敗しました: {e:#}"));
                            break;
                        }
                    };
                    known.of(song, &opt).add(next, raw2);
                    tried.push((next, raw2));
                    eased_log(mode, raw2, m2.stars, log);
                    if (m2.stars - stars).abs() < (best.0.stars - stars).abs() {
                        best = (m2, k + 1);
                    }
                    cur_ask = next;
                    next = next_ask(&tried, stars + lift_for(song, stars, mode));
                    if (best.0.stars - stars).abs() < close {
                        break;
                    }
                }
                if best.1 > 0 {
                    log(&format!("{}回目の ★{:.2} を使います", best.1 + 1, best.0.stars));
                }
                best.0
            };
            if !stop.load(Relaxed) {
                best_made = repair_loud_gaps(model, song, audio, best_made, &opt, known, log)?;
            }
            out.push(best_made);
        }
    }
    Ok(out)
}

/// 拍はこちらから渡し、ノーツだけをAIに作らせる。
pub fn make_map(
    model: &mut Model,
    song: &Song,
    audio: &[f32],
    stars: f64,
    opt: &Options,
    job: Job,
    log: &dyn Fn(&str),
) -> Result<Made> {
    make_map_knowing(model, song, audio, stars, opt, job, &mut Known::default(), log)
}

/// `make_map` と同じ。known に覚えたことを、同じ曲の次の難易度で使う。
#[allow(clippy::too_many_arguments)]
pub fn make_map_knowing(
    model: &mut Model,
    song: &Song,
    audio: &[f32],
    stars: f64,
    opt: &Options,
    job: Job,
    known: &mut Known,
    log: &dyn Fn(&str),
) -> Result<Made> {
    let stars = stars.clamp(1.0, 9.0);
    let on = if model.on_gpu() { "" } else { "（CPU）" };
    let stop = model.stop.clone();
    let mut run = |ask, seed, range, what: &str| {
        let opt = Options { seed, ..opt.clone() };
        attempt(model, song, audio, stars, ask, &opt, range, &|p, eta| log(&format!("{what}{on} {p}%{eta}")))
    };
    if let Job::Part { start, end, ask, jump } = job {
        let mut made = run(ask, opt.seed, Some((start, end)), "AIで作り直し中")?.0;
        if opt.mode == Mode::Std {
            made.beatmap = flow::match_to(&made.beatmap, stars, jump, &song.features, opt.clean);
        }
        return Ok(made);
    }
    // 短い曲は、試作の代わりに全体を作ってみる
    let trial = (song.end - song.start > 2.5 * TRIAL).then(|| busiest(song));
    let lift = lift_for(song, stars, opt.mode);
    let plan = Plan { stars, lift, trial: trial.is_some(), careful: opt.careful };
    let made = plan.carry_out(known.of(song, opt), &|| stop.load(Relaxed), log, |t| match t.round {
        None => {
            let (made, raw) = run(t.ask, opt.seed, trial, "AIで難しさを合わせています")?;
            Ok((made, raw / TRIAL_SHARE, 0.0))
        }
        Some(k) => {
            let nth = if opt.careful || k > 0 { format!("（{}回目）", k + 1) } else { String::new() };
            let (made, raw) = run(t.ask, opt.seed.wrapping_add(k as u64), None, &format!("AIで生成中{nth}"))?;
            let got = made.stars;
            eased_log(opt.mode, raw, got, log);
            Ok((made, raw, got))
        }
    })?;
    repair_loud_gaps(model, song, audio, made, opt, known, log)
}

/// 曲が鳴り続けているのに AI が途中で 3.2 秒以上の空白（休憩）を作ってしまった区間 (ms) を探す。
pub(crate) fn loud_gaps(bm: &Beatmap, song: &Song) -> Vec<(i32, i32)> {
    const MIN_GAP_MS: i32 = 3200;
    const EDGE_PAD_MS: i32 = 350;
    let raw = &song.features.loud;
    if raw.is_empty() {
        return vec![];
    }
    // 1秒ごとの最大音量（ビートの合間には左右されず、本当に静かな箇所だけを見分ける）
    let step = FPS.round() as usize;
    let blocks: Vec<f32> =
        raw.chunks(step.max(1)).map(|c| c.iter().copied().fold(f32::NEG_INFINITY, f32::max)).collect();
    let p90 = crate::math::quantile(&blocks, 0.9);
    let block_at = |ms: i32| ((ms.max(0) as f64 / 1000.0 * FPS) as usize / step.max(1)).min(blocks.len());
    bm.objects
        .windows(2)
        .filter_map(|w| {
            let (a, b) = (w[0].end(), w[1].time);
            if b - a < MIN_GAP_MS {
                return None;
            }
            let (i0, i1) = (block_at(a + EDGE_PAD_MS), block_at(b - EDGE_PAD_MS));
            if i1 <= i0 + 1 {
                return None;
            }
            let med = crate::math::quantile(&blocks[i0..i1], 0.5);
            let low = crate::math::quantile(&blocks[i0..i1], 0.1);
            (med >= p90 - 9.0 && low >= p90 - 14.0).then_some((a, b))
        })
        .collect()
}

fn gap_remains(bm: &Beatmap, song: &Song, a: i32, b: i32) -> bool {
    loud_gaps(bm, song).into_iter().any(|(ga, gb)| ga < b && gb > a)
}

/// 曲が鳴っている途中の不自然な空白を、AI なし・ルールベース生成で自然に埋め直す（埋めた区間を返す）。
pub(crate) fn fill_loud_gaps_with_rules(song: &Song, made: &mut Made, opt: &Options) -> Vec<(i32, i32)> {
    let gaps = loud_gaps(&made.beatmap, song);
    if gaps.is_empty() {
        return vec![];
    }
    let rule_opt = Options { engine: crate::generate::Engine::Rule, ..opt.clone() };
    let Ok(mut rule_made) = crate::generate::make_map(song, made.target, &rule_opt, &|_| {}) else {
        return vec![];
    };
    if opt.mode == Mode::Std {
        rule_made.beatmap =
            flow::match_to(&rule_made.beatmap, made.target, jump(&made.beatmap), &song.features, opt.clean);
    }
    let mut filled = Vec::new();
    for (a, b) in gaps {
        let (start, end) = (a + 1, b - 1);
        if end - start < 500 {
            continue;
        }
        let has_rule = rule_made.beatmap.objects.iter().any(|o| o.time >= start && o.end() <= end);
        if !has_rule {
            continue;
        }
        if let Ok(spliced) = crate::generate::splice(song, made, &rule_made, start, end)
            && !gap_remains(&spliced.beatmap, song, a, b)
        {
            *made = spliced;
            filled.push((a, b));
        }
    }
    if !filled.is_empty() && opt.mode == Mode::Std {
        let changed = flow::calm_weird_sliders(&mut made.beatmap)
            + flow::calm_sudden_fast_moves(&mut made.beatmap, made.stars);
        if changed > 0
            && let Ok(st) = check::stars(&made.beatmap)
        {
            made.stars = st;
        }
    }
    filled
}

/// 音量の大きい所で不自然な長い空白ができたら、その区間だけ別の乱数で埋め直す。
/// AI が複数回試しても埋まらない場合はルール生成で補い、無音ではない空白を残さない。
fn repair_loud_gaps(
    model: &mut Model,
    song: &Song,
    audio: &[f32],
    mut made: Made,
    opt: &Options,
    known: &mut Known,
    log: &dyn Fn(&str),
) -> Result<Made> {
    let gaps = loud_gaps(&made.beatmap, song);
    if gaps.is_empty() {
        return Ok(made);
    }
    let stop = model.stop.clone();
    let mut changed = false;
    for (idx, (a, b)) in gaps.into_iter().take(4).enumerate() {
        if stop.load(Relaxed) {
            break;
        }
        let (start, end) = (a + 1, b - 1);
        if end - start < 500 {
            continue;
        }
        log(&format!(
            "音の大きい所の長い空白（{:.1}〜{:.1}秒）を埋め直しています",
            a as f64 / 1000.0,
            b as f64 / 1000.0
        ));
        let mut best: Option<Made> = None;
        let mut best_max_gap = b - a;
        for trial_k in 0..3u64 {
            if stop.load(Relaxed) {
                break;
            }
            let retry_opt = Options {
                seed: opt.seed.wrapping_add(10_000 + trial_k * 10_000 + idx as u64),
                ..opt.clone()
            };
            let ask = (made.ask + 0.5 * trial_k as f64).min(MAX_ASK);
            let job = Job::Part { start, end, ask, jump: jump(&made.beatmap) };
            let Ok(part) = make_map_knowing(model, song, audio, made.target, &retry_opt, job, known, log)
            else {
                if stop.load(Relaxed) {
                    bail!("中止しました");
                }
                continue;
            };
            let has_notes = part.beatmap.objects.iter().any(|o| o.time >= start && o.end() <= end);
            if !has_notes {
                continue;
            }
            let Ok(spliced) = crate::generate::splice(song, &made, &part, start, end) else {
                continue;
            };
            if !gap_remains(&spliced.beatmap, song, a, b) {
                best = Some(spliced);
                break;
            }
            let sub_max = spliced
                .beatmap
                .objects
                .windows(2)
                .filter(|w| w[0].end() < b && w[1].time > a)
                .map(|w| w[1].time - w[0].end())
                .max()
                .unwrap_or(b - a);
            if sub_max < best_max_gap {
                best_max_gap = sub_max;
                best = Some(spliced);
            }
        }
        if let Some(spliced) = best {
            made = spliced;
            changed = true;
        }
    }
    if !stop.load(Relaxed) && !fill_loud_gaps_with_rules(song, &mut made, opt).is_empty() {
        changed = true;
    }
    if changed && opt.mode == Mode::Std {
        let fixed = flow::calm_weird_sliders(&mut made.beatmap)
            + flow::calm_sudden_fast_moves(&mut made.beatmap, made.stars);
        if fixed > 0
            && let Ok(st) = check::stars(&made.beatmap)
        {
            made.stars = st;
        }
    }
    Ok(made)
}

/// 1回分の頼み方。round は全体を作る何回目か（0 から）、None なら試作。
struct Try {
    ask: f64,
    round: Option<usize>,
}

/// 狙いの★に近いものを作る段取り。
struct Plan {
    stars: f64,
    /// AIには、狙いよりこれだけ高く（負なら低く）作らせる
    lift: f64,
    /// 先に一部を試作する
    trial: bool,
    careful: bool,
}

impl Plan {
    /// run は頼んだとおりに作り、できたものと、AIが作ったままの★、仕上げたあとの★を返す。
    /// 試作では、どちらの★も曲全体にしたときのもの（仕上げはしない）。
    fn carry_out<T>(
        &self,
        known: &mut Known,
        stopped: &dyn Fn() -> bool,
        log: &dyn Fn(&str),
        mut run: impl FnMut(Try) -> Result<(T, f64, f64)>,
    ) -> Result<T> {
        let (stars, aim) = (self.stars, self.stars + self.lift);
        // AIは指示を 0.5 刻みに切り捨てて読む。その分低くならないよう、あとで下げられるときは丸めて頼む
        let next_ask = |tried: &[_]| {
            let ask = next_ask(tried, aim);
            if self.lift > 0.0 { (ask * 2.0).round() / 2.0 } else { ask }
        };
        let near = known.near(aim);
        let mut ask = next_ask(&near);
        let mut tried = vec![];
        for _ in 0..if self.trial && near.is_empty() { TRIES } else { 0 } {
            let got = run(Try { ask, round: None })?.1;
            tried.push((ask, got));
            let next = next_ask(&tried);
            let settled = (got - aim).abs() < CLOSE || (next - ask).abs() < 0.3;
            ask = next;
            if settled {
                break;
            }
        }
        tried.iter().for_each(|t| known.add(t.0, t.1));

        let (rounds, close) = match (self.careful, self.trial) {
            (true, _) => (CAREFUL_TRIES, CAREFUL_CLOSE),
            (_, true) => (1, CLOSE),
            _ => (TRIES, CLOSE),
        };
        let mut best: Option<(T, f64, usize)> = None;
        let mut again = false;
        for k in 0..rounds {
            let (made, raw, got) = match (run(Try { ask, round: Some(k) }), &best) {
                (Ok(v), _) => v,
                (Err(e), None) => return Err(e),
                // できているものは捨てない
                (Err(_), Some(_)) if stopped() => break,
                (Err(e), Some(_)) => {
                    log(&format!("作り直しに失敗しました: {e:#}"));
                    break;
                }
            };
            known.add(ask, raw);
            tried.push((ask, raw));
            let miss = (got - stars).abs();
            if best.as_ref().is_none_or(|b| miss < (b.1 - stars).abs()) {
                best = Some((made, got, k));
            }
            let next = next_ask(&tried);
            // 指示を変えられないのに大きく外れているなら、この曲では届かない
            let stuck = (next - ask).abs() < if self.careful { 0.05 } else { 0.3 };
            if k + 1 == rounds || miss < close || stuck && (!self.careful || miss > 1.0) {
                break;
            }
            log(&format!("{}回目は ★{got:.2} でした。★{stars} に近づくよう作り直します", k + 1));
            (ask, again) = (next, true);
        }
        let (made, got, k) = best.unwrap();
        if again {
            log(&format!("{}回目の ★{got:.2} を使います", k + 1));
        }
        Ok(made)
    }
}

/// これまでの (指示, 結果) から、次の指示を決める。同じ指示でも結果は ±0.3 ほどばらつくので、
/// 効き方の傾きは測定値に固定し、曲ごとのずれだけを平均から求める。
fn next_ask(tried: &[(f64, f64)], stars: f64) -> f64 {
    let shift = tried.iter().map(|t| t.1 - SLOPE * t.0).sum::<f64>() / tried.len().max(1) as f64;
    ((stars - shift) / SLOPE).clamp(MIN_ASK, MAX_ASK)
}

/// いちばん盛り上がる所（ms）
pub fn busiest(song: &Song) -> (i32, i32) {
    let loud = &song.features.loud;
    let (n, from) = ((TRIAL * FPS) as usize, (song.start * FPS) as usize);
    let to = ((song.end * FPS) as usize).min(loud.len());
    let mut sum: f64 = loud[from..from + n].iter().map(|v| *v as f64).sum();
    let (mut best, mut at) = (sum, from);
    for i in from + 1..=to - n {
        sum += loud[i + n - 1] as f64 - loud[i - 1] as f64;
        if sum > best {
            (best, at) = (sum, i);
        }
    }
    let start = song.kiai.iter().map(|k| k.0).find(|k| k + TRIAL < song.end).unwrap_or(at as f64 / FPS);
    ((start * 1000.0) as i32, ((start + TRIAL) * 1000.0) as i32)
}

fn game(mode: Mode, holds: Option<f64>, shell: &Beatmap) -> tokens::Game {
    let (slider_multiplier, cs) = (shell.slider_multiplier, shell.cs);
    match mode {
        Mode::Std => tokens::Game::Std { slider_multiplier, cs },
        Mode::Taiko => tokens::Game::Taiko,
        Mode::Catch => tokens::Game::Catch { slider_multiplier, cs },
        Mode::Mania(keys) => tokens::Game::Mania { keys, holds },
    }
}

/// 複数の難易度をまとめて1回ずつ作る。specs は (Options, 目標★, AIへの指示★, lift)。
fn attempt_batch(
    model: &mut Model,
    song: &Song,
    audio: &[f32],
    specs: &[(Options, f64, f64, f64)],
    tell: &dyn Fn(usize, &str),
) -> Result<Vec<(Made, f64)>> {
    let song_length = audio.len() as f64 * 1000.0 / decode::RATE as f64;
    let shells: Vec<Beatmap> = specs
        .iter()
        .map(|(opt, stars, _, _)| {
            let mut sh = timing_shell(song, *stars, opt);
            sh.timing.retain(|p| p.uninherited);
            sh
        })
        .collect();
    let orders: Vec<tokens::Order> = specs
        .iter()
        .zip(&shells)
        .map(|((opt, _, ask, _), sh)| tokens::Order {
            stars: *ask,
            year: 2022,
            hitsounds: true,
            game: game(opt.mode, opt.slider, sh),
            song_length,
        })
        .collect();
    let reds: Vec<_> = shells[0].timing.iter().map(|p| (p.time, p.beat_length, p.meter)).collect();
    let timing = decode::timing_track(orders[0].vocab(), &reds, song_length);
    let silent = silences(song);
    let windows = decode::windows(audio.len(), None);
    let mut rngs: Vec<_> = specs.iter().map(|(opt, _, _, _)| fastrand::Rng::with_seed(opt.seed)).collect();
    let mut timer: Option<std::time::Instant> = None;
    let mut tokens = 0usize;
    let all_events = decode::run_batch(&orders, &timing, &windows, |i, prompts, rules| {
        if model.stop.load(Relaxed) {
            bail!("中止しました");
        }
        let n = prompts.len();
        let mut sinces = vec![None; n];
        let mut guards: Vec<_> = specs
            .iter()
            .zip(prompts)
            .map(|((opt, _, _, _), p)| opt.mode.keys().map(|k| mania::Guard::new(k, p)))
            .collect();
        let refs: Vec<&[i64]> = prompts.iter().map(Vec::as_slice).collect();
        let counting = timer.is_some();
        let got =
            model.write_batch(&audio[windows[i].sample.min(audio.len())..], &refs, rules, |b, logits| {
                if let Some(g) = &guards[b] {
                    g.apply(logits);
                    mania::keep_to_the_beat(logits);
                }
                rules.apply(logits, sinces[b], decode::TEMPERATURE);
                let t = decode::sample(logits, decode::TOP_P, &mut rngs[b]);
                if counting {
                    tokens += 1;
                }
                if let Some(g) = &mut guards[b] {
                    g.saw(t);
                }
                if tokens::TIME.contains(&t) {
                    sinces[b] = Some(t);
                }
                t
            });
        let percent = (i + 1) * 100 / windows.len();
        let detail = match timer {
            Some(t) => format_progress(i + 1, windows.len(), Some(t.elapsed().as_secs_f64()), tokens),
            None => {
                // 最初の窓はセッション準備を含むため、次の窓から見積もる
                timer = Some(std::time::Instant::now());
                format_progress(i + 1, windows.len(), None, 0)
            }
        };
        tell(percent, &detail);
        got
    })?;
    all_events
        .into_iter()
        .zip(specs)
        .zip(shells)
        .map(|((events, (opt, stars, ask, _)), shell)| {
            finish_map(shell, &events, song, *stars, *ask, opt, None, &silent)
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn finish_map(
    shell: Beatmap,
    events: &[tokens::Event],
    song: &Song,
    stars: f64,
    ask: f64,
    opt: &Options,
    range: Option<(i32, i32)>,
    silent: &[(f64, f64)],
) -> Result<(Made, f64)> {
    let mut bm = post::assemble(&shell, events, &song.kiai);
    let placed = !bm.objects.is_empty();
    let empty = range.is_some_and(|r| silent.iter().any(|s| s.0 <= r.0 as f64 && r.1 as f64 <= s.1));
    clear_silence(&mut bm, silent, song.features.duration * 1000.0);
    // 一部の作り直しでは、無音だったので何も残らない、ということもある
    if bm.objects.is_empty() && !(empty || placed && range.is_some()) {
        bail!("AIがノーツを1つも置きませんでした。★か曲の範囲を変えてみてください");
    }
    set_breaks(&mut bm);
    if opt.mode.keys().is_some() {
        mania::trim_long_holds(&mut bm);
        crate::mania::even_scroll(&mut bm);
    }
    let raw = check::stars(&bm)?;
    let mut got = raw;
    let eased = match opt.mode {
        _ if range.is_some() => None,
        Mode::Std => Some(flow::smooth(&bm, stars, &song.features, opt.clean)?),
        Mode::Catch => crate::catch::ease(&bm, stars)?,
        _ => crate::mania::match_stars(&bm, stars, &song.features)?,
    };
    if let Some((eased, stars)) = eased {
        (bm, got) = (eased, stars);
    }
    let mut issues = check::problems(&bm, song.features.duration * 1000.0);
    // 狙いどおりとは限らないので、結果で名付ける
    bm.version = opt.mode.level(got);
    if range.is_none() && (got - stars).abs() > 0.7 {
        issues.push(format!("★{stars} を狙いましたが、AIでは ★{got:.2} になりました"));
    }
    Ok((Made { stars: got, target: stars, beatmap: bm, issues, borrowed: 0.0, ask }, raw))
}

/// 1回作る。仕上げたものと、仕上げる前の★を返す。
#[allow(clippy::too_many_arguments)]
fn attempt(
    model: &mut Model,
    song: &Song,
    audio: &[f32],
    stars: f64,
    ask: f64,
    opt: &Options,
    range: Option<(i32, i32)>,
    tell: &dyn Fn(usize, &str),
) -> Result<(Made, f64)> {
    let mut shell = timing_shell(song, stars, opt);
    shell.timing.retain(|p| p.uninherited);
    let order = tokens::Order {
        stars: ask,
        year: 2022,
        hitsounds: true,
        game: game(opt.mode, opt.slider, &shell),
        song_length: audio.len() as f64 * 1000.0 / decode::RATE as f64,
    };
    let reds: Vec<_> = shell.timing.iter().map(|p| (p.time, p.beat_length, p.meter)).collect();
    let timing = decode::timing_track(order.vocab(), &reds, order.song_length);
    let silent = silences(song);
    // 選んだ範囲が丸ごと無音なら、聴かせるまでもなく空にする
    let empty = range.is_some_and(|r| silent.iter().any(|s| s.0 <= r.0 as f64 && r.1 as f64 <= s.1));
    let windows = if empty { vec![] } else { decode::windows(audio.len(), range) };
    let mut rng = fastrand::Rng::with_seed(opt.seed);
    let mut timer: Option<std::time::Instant> = None;
    let mut tokens = 0usize;
    let events = decode::run(&order, &timing, &windows, range, |i, prompt, rules| {
        if model.stop.load(Relaxed) {
            bail!("中止しました");
        }
        let mut since = None;
        let mut guard = opt.mode.keys().map(|k| mania::Guard::new(k, prompt));
        let counting = timer.is_some();
        let got = model.write(&audio[windows[i].sample.min(audio.len())..], prompt, rules, |logits| {
            if let Some(g) = &guard {
                g.apply(logits);
                mania::keep_to_the_beat(logits);
            }
            rules.apply(logits, since, decode::TEMPERATURE);
            let t = decode::sample(logits, decode::TOP_P, &mut rng);
            if counting {
                tokens += 1;
            }
            if let Some(g) = &mut guard {
                g.saw(t);
            }
            if tokens::TIME.contains(&t) {
                since = Some(t);
            }
            t
        });
        let percent = (i + 1) * 100 / windows.len();
        let detail = match timer {
            Some(t) => format_progress(i + 1, windows.len(), Some(t.elapsed().as_secs_f64()), tokens),
            None => {
                timer = Some(std::time::Instant::now());
                format_progress(i + 1, windows.len(), None, 0)
            }
        };
        tell(percent, &detail);
        got
    })?;
    finish_map(shell, &events, song, stars, ask, opt, range, &silent)
}

/// 音のない所 (ms)。曲の前後と、曲中の長い無音。どこからを無音とするかはルール版と同じ。
fn silences(song: &Song) -> Vec<(f64, f64)> {
    let (loud, limit) = (&song.features.loud, quiet_limit(&song.features));
    let ms = |frame: usize| frame as f64 / FPS * 1000.0;
    let mut out = vec![];
    let mut i = 0;
    while i < loud.len() {
        let n = loud[i..].iter().take_while(|v| **v <= limit).count();
        let (head, tail) = (i == 0, i + n == loud.len());
        if n > 0 && (head || tail || n as f64 >= REST * FPS) {
            // 鳴り始めより少し早いノーツは、その音を叩くものなので残す
            out.push((if head { f64::MIN } else { ms(i) }, if tail { f64::MAX } else { ms(i + n) - 80.0 }));
        }
        i += n.max(1);
    }
    out.push((song.features.duration * 1000.0, f64::MAX)); // 曲の外まで置くことがある
    out
}

/// 無音の所にあるノーツを除き、無音へはみ出すものを縮める。last は曲の長さ (ms)。
fn clear_silence(bm: &mut Beatmap, silent: &[(f64, f64)], last: f64) {
    let mut combo = false; // 除いたノーツがコンボの頭だった
    let taiko = bm.game() == Mode::Taiko;
    for mut o in std::mem::take(&mut bm.objects) {
        let (head, end) = (o.time as f64, o.end() as f64);
        let quiet = silent.iter().map(|s| s.0).filter(|a| *a >= head).fold(f64::MAX, f64::min);
        let mut keep = !silent.iter().any(|s| s.0 < head && head < s.1);
        if keep && end > quiet {
            if taiko && o.kind == Kind::Slider {
                crate::taiko::cut_short(&mut o, bm.red_at(quiet), quiet);
            } else if matches!(o.kind, Kind::Spinner | Kind::Hold) {
                let red = bm.red_at(quiet);
                let tick = red.beat_length / 4.0;
                let to = red.time + ((quiet - red.time) / tick).floor() * tick;
                let to = to.round_ties_even() as i32;
                if o.kind == Kind::Spinner {
                    keep = to - o.time >= MIN_SPIN;
                } else if (to - o.time) as f64 <= tick / 2.0 {
                    o.kind = Kind::Circle; // 離す所がないので、ただのノーツにする
                }
                o.end_time = if o.kind == Kind::Circle { 0 } else { to };
            } else if quiet - head < end - quiet || end > last {
                // 余韻に少し掛かるスライダーは残し、ほとんどが無音なら頭だけを円にする
                o = HitObject {
                    new_combo: o.new_combo,
                    hitsound: o.edge_sounds.first().copied().unwrap_or(o.hitsound),
                    sample: o.edge_samples.first().copied().unwrap_or(o.sample),
                    ..HitObject::circle(o.time, o.x, o.y)
                };
            }
        }
        combo |= o.new_combo;
        if keep {
            o.new_combo = std::mem::take(&mut combo);
            bm.objects.push(o);
        }
    }
    if taiko {
        crate::taiko::fit_rolls(bm);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::{click_song, extract};
    use crate::generate::{Hints, splice};
    use crate::npz::{Data, Npz};
    use crate::osufile::{TimingPoint, parse};

    /// 本家 (PyTorch版) の実行記録: 各窓の前置きと出力、最後にできた譜面。
    /// 同じ出力をもらったとき、同じ前置きを作り、同じ譜面に組み立てられるかを見る。
    fn replay(file: &str, name: &str, mode: Mode) {
        let mut z = Npz::read(std::fs::File::open(file).unwrap()).unwrap();
        let mut ints = |k: &str| z.take(&format!("{name}.{k}")).unwrap().i64();
        let (prompts, outs) = (ints("prompts"), ints("outs"));
        let (prompt_len, out_len) = (ints("prompt_len"), ints("out_len"));
        let mut text = |k: &str| {
            let Data::I8(v) = z.take(&format!("{name}.{k}")).unwrap().data else { panic!() };
            String::from_utf8(v.into_iter().map(|b| b as u8).collect()).unwrap()
        };
        let (shell, want) = (parse(&text("timing")), parse(&text("want")));
        let Data::F64(info) = z.take(&format!("{name}.info")).unwrap().data else { panic!() };
        let samples = info[1] as usize;
        let order = tokens::Order {
            stars: info[0],
            year: 2022,
            hitsounds: false,
            game: game(mode, info.get(5).copied().filter(|h| *h >= 0.0), &shell),
            song_length: samples as f64 / 16.0,
        };
        let range = (info[2] >= 0.0).then_some((info[2] as i32, info[3] as i32));
        let reds: Vec<_> = shell.timing.iter().map(|p| (p.time, p.beat_length, p.meter)).collect();
        let timing = decode::timing_track(order.vocab(), &reds, order.song_length);
        let windows = decode::windows(samples, range);
        assert_eq!(windows.len(), prompt_len.len());
        let (mut a, mut b) = (0, 0);
        let events = decode::run(&order, &timing, &windows, range, |i, prompt, rules| {
            let (p, o) = (prompt_len[i] as usize, out_len[i] as usize);
            assert_eq!(prompt, &prompts[a..a + p], "{name} 窓{i}");
            let out = outs[b..b + o].to_vec();
            assert!(rules.ends(out[o - 1]) && !out[..o - 1].iter().any(|t| rules.ends(*t)), "窓{i}");
            (a, b) = (a + p, b + o);
            Ok(out)
        })
        .unwrap();
        let got = post::assemble(&shell, &events, &[]);
        let Some(keys) = mode.keys() else { return same_map(&got, &want) };
        let notes = |m: &Beatmap| {
            let mut v = m.objects.clone();
            v.iter_mut().for_each(|o| o.x = o.column(keys as i32)); // x の丸め方だけは違ってよい
            v.sort_by_key(|o| (o.time, o.x));
            v
        };
        assert!(got.objects.iter().any(|o| o.kind == Kind::Hold));
        assert_eq!(notes(&got), notes(&want), "{name}");
    }

    fn same_map(got: &Beatmap, want: &Beatmap) {
        assert_eq!(got.objects.len(), want.objects.len());
        let volume = |m: &Beatmap, t: i32| {
            m.timing.iter().rfind(|p| p.time <= t as f64 + 5.0).unwrap_or(&m.timing[0]).volume
        };
        let (mut moved, mut rounded) = (0, 0);
        for (g, w) in got.objects.iter().zip(&want.objects) {
            let head = |o: &crate::osufile::HitObject| (o.time, o.kind, o.new_combo, o.slides, o.curve);
            assert_eq!(head(g), head(w), "{}ms", w.time);
            assert_eq!((g.hitsound, &g.edge_sounds), (w.hitsound, &w.edge_sounds), "{}ms", w.time);
            assert_eq!((g.sample, &g.edge_samples), (w.sample, &w.edge_samples), "{}ms", w.time);
            assert!((g.end() - w.end()).abs() <= 2, "{}ms: {} {}", w.time, g.end(), w.end());
            assert_eq!(volume(got, w.time), volume(want, w.time), "{}ms 音量", w.time);
            if w.kind == Kind::Slider {
                // 速さを 0.05 刻みに丸める所では、弧の長さの測り方の違いで1段ずれることがある
                assert!((g.length / w.length - 1.0).abs() < 0.06, "{}ms: {} {}", w.time, g.length, w.length);
                rounded += ((g.length - w.length).abs() > 0.01) as usize;
            }
            // 画面外へ出る分だけはこちらで内側へ寄せるので、形だけを比べる
            moved += ((g.x, g.y) != (w.x, w.y)) as usize;
            assert_eq!(g.points.len(), w.points.len());
            for (p, q) in g.points.iter().zip(&w.points) {
                let off = ((p.0 - g.x) - (q.0 - w.x)).abs().max(((p.1 - g.y) - (q.1 - w.y)).abs());
                let limit = 1.5 + (g.length - w.length).abs() * 1.1;
                assert!(off as f64 <= limit, "{}ms の形: {off}", w.time);
            }
        }
        assert!(rounded * 50 <= want.objects.len(), "長さの違うスライダーが多すぎる: {rounded}");
        assert!(moved * 10 < want.objects.len(), "寄せたノーツが多すぎる: {moved}");
    }

    #[test]
    fn ask_learns_the_song() {
        assert!((next_ask(&[], 4.65) - 5.0).abs() < 1e-9);
        // 1つ分低く出る曲では、その分だけ高く頼む
        assert!((next_ask(&[(5.0, 3.65)], 4.65) - (5.0 + 1.0 / SLOPE)).abs() < 1e-9);
        assert_eq!(next_ask(&[(8.0, 5.0)], 7.0), MAX_ASK);
    }

    /// 打点が 2〜12 秒と 16〜26 秒に鳴り、26〜36 秒は小さく鳴って、40 秒まで無音の曲
    fn song_with_rests() -> Song {
        let mut y = click_song(150.0, 0.2, 40.0);
        for (i, v) in y.iter_mut().enumerate() {
            let t = i as f64 / crate::analysis::SR as f64;
            *v *= match t {
                2.0..12.0 | 16.0..26.0 => 1.0,
                26.0..36.0 => 0.1,
                _ => 0.0,
            };
        }
        Song::from_features(extract(&y), Hints::default()).unwrap()
    }

    fn held(kind: Kind, time: i32, end_time: i32) -> HitObject {
        HitObject { kind, end_time, ..HitObject::circle(time, 100, 100) }
    }

    fn cleared(song: &Song, objects: Vec<HitObject>) -> Vec<HitObject> {
        let mut bm = Beatmap { objects, timing: vec![TimingPoint::red(0.0, 400.0, 4)], ..Default::default() };
        clear_silence(&mut bm, &silences(song), song.features.duration * 1000.0);
        bm.objects
    }

    #[test]
    fn silence_has_no_notes() {
        let s = song_with_rests();
        let all: Vec<_> = (0..200).map(|k| HitObject::circle(k * 200, 100, 100)).collect();
        let times: Vec<i32> = cleared(&s, all).iter().map(|o| o.time).collect();
        let has = |a: i32, b: i32| times.iter().filter(|t| (a..b).contains(*t)).count();
        // 鳴っている所は、端の打点も小さい所も全部残る
        assert_eq!((has(2200, 11_801), has(16_200, 35_801)), (49, 99), "{times:?}");
        assert_eq!((has(0, 1800), has(12_400, 15_800), has(36_400, 40_001)), (0, 0, 0), "{times:?}");
    }

    #[test]
    fn loud_gaps_catches_unexpected_holes_only() {
        let s = song_with_rests();
        let timing = vec![TimingPoint::red(0.0, 400.0, 4)];
        let objects = vec![
            HitObject::circle(3_000, 100, 100),
            HitObject::circle(9_000, 200, 200), // 3..9秒: 音量が大きいのに6秒の空白 -> 検出
            HitObject::circle(11_000, 250, 250), // 9..11秒: 2秒だけ -> 無視
            HitObject::circle(17_000, 300, 300), // 11..17秒: 途中に無音あり -> 無視
            HitObject::circle(20_000, 300, 300),
            HitObject::circle(23_000, 300, 300),
            HitObject::circle(25_000, 300, 300),
            HitObject::circle(27_000, 300, 300),
            HitObject::circle(33_000, 300, 300), // 27..33秒: 音量が小さい所 (-20dB) -> 無視
        ];
        let bm = Beatmap { timing, objects, ..Default::default() };
        assert_eq!(loud_gaps(&bm, &s), [(3_000, 9_000)]);

        let opt = Options { mode: Mode::Std, ..Default::default() };
        let mut made = Made { beatmap: bm, stars: 4.5, target: 4.5, issues: vec![], borrowed: 0.0, ask: 4.5 };
        assert_eq!(fill_loud_gaps_with_rules(&s, &mut made, &opt), vec![(3_000, 9_000)]);
        assert!(loud_gaps(&made.beatmap, &s).is_empty());
    }

    #[test]
    fn short_stops_and_abrupt_ends_keep_their_notes() {
        let mut y = click_song(150.0, 0.2, 20.0);
        y.truncate(19 * crate::analysis::SR as usize); // 鳴ったまま終わる
        let cut = |t: f64| (t * crate::analysis::SR as f64) as usize;
        y[cut(10.0)..cut(10.6)].fill(0.0);
        let s = Song::from_features(extract(&y), Hints::default()).unwrap();
        let at = [10_200, 10_400, 18_800, 18_990, 19_100];
        let left = cleared(&s, at.map(|t| HitObject::circle(t, 0, 0)).to_vec());
        assert_eq!(left.iter().map(|o| o.time).collect::<Vec<_>>(), at[..4]);
    }

    #[test]
    fn long_objects_stop_at_silence() {
        let s = song_with_rests();
        // スピナーは無音の手前の拍で終える。短くなりすぎるものと、無音で始まるものは置かない
        let spins = [(10_000, 15_000), (35_800, 39_000), (13_000, 18_000), (20_000, 22_000)];
        let left = cleared(&s, spins.map(|(a, b)| held(Kind::Spinner, a, b)).to_vec());
        assert_eq!(left.len(), 2, "{left:?}");
        assert!((11_600..=12_400).contains(&left[0].end_time) && left[0].end_time % 100 == 0, "{left:?}");
        assert_eq!(left[1].end_time, 22_000);

        // スライダーは、余韻に掛かるだけならそのまま。ほとんど無音なら頭の音だけ残す
        let slider = |a, b| HitObject {
            edge_sounds: vec![4, 0],
            edge_samples: vec![(1, 2), (0, 0)],
            hitsound: 8,
            ..held(Kind::Slider, a, b)
        };
        let left = cleared(&s, vec![slider(11_000, 12_400), slider(35_800, 37_800), slider(39_800, 40_200)]);
        assert_eq!(left.len(), 2, "{left:?}");
        assert_eq!(left[0], slider(11_000, 12_400));
        let head = HitObject { hitsound: 4, sample: (1, 2), ..HitObject::circle(35_800, 100, 100) };
        assert_eq!(left[1], head);
    }

    #[test]
    fn drumrolls_stop_at_silence() {
        let s = song_with_rests();
        let cut = |rolls: &[(i32, i32)]| {
            let roll = |r: &(i32, i32)| HitObject { hitsound: 4, ..held(Kind::Slider, r.0, r.1) };
            let timing = vec![TimingPoint::red(0.0, 400.0, 4)];
            let objects = rolls.iter().map(roll).collect();
            let mut bm = Beatmap { mode: 1, objects, timing, ..Default::default() };
            clear_silence(&mut bm, &silences(&s), s.features.duration * 1000.0);
            // 縮めた後の長さも速さと合う
            assert_eq!(check::problems(&bm, 40_000.0), [""; 0]);
            assert!(bm.objects.iter().all(|o| o.hitsound == 4));
            bm.objects.iter().map(|o| (o.time, o.kind, o.end())).collect::<Vec<_>>()
        };
        // 無音の手前の拍で終える。無音で始まるものは置かない
        let left = cut(&[(10_000, 15_000), (13_000, 18_000), (20_000, 22_000), (35_000, 39_500)]);
        assert_eq!(left.iter().map(|o| o.0).collect::<Vec<_>>(), [10_000, 20_000, 35_000]);
        assert!(left.iter().all(|o| o.1 == Kind::Slider && o.2 % 100 == 0), "{left:?}");
        assert!((11_600..=12_400).contains(&left[0].2) && left[1].2 == 22_000, "{left:?}");
        assert!((35_600..=36_400).contains(&left[2].2), "{left:?}");
        // 短すぎるものは頭だけ残す
        assert_eq!(cut(&[(11_900, 15_000)]), [(11_900, Kind::Circle, 11_900)]);
    }

    #[test]
    fn combo_survives_the_loss_of_its_head() {
        let s = song_with_rests();
        let note = |t, new_combo| HitObject { new_combo, ..HitObject::circle(t, 0, 0) };
        let given = vec![
            note(200, true), // 無音
            note(2200, false),
            note(2600, false),
            note(13_000, true),  // 無音
            note(14_000, false), // 無音
            note(16_200, false),
            note(16_600, false),
        ];
        let left: Vec<_> = cleared(&s, given).iter().map(|o| (o.time, o.new_combo)).collect();
        assert_eq!(left, [(2200, true), (2600, false), (16_200, true), (16_600, false)]);
    }

    /// 無音の範囲を作り直すと、そこにあったノーツは消える。
    #[test]
    fn redoing_silence_empties_it() {
        let s = song_with_rests();
        let made = |objects| Made {
            beatmap: Beatmap { objects, ..timing_shell(&s, 3.0, &Options::default()) },
            stars: 3.0,
            target: 3.0,
            issues: vec![],
            borrowed: 0.0,
            ask: 3.0,
        };
        let old = made([2200, 2600, 37_000, 38_000].map(|t| HitObject::circle(t, 100, 100)).to_vec());
        let none = made(vec![]);
        assert!(check::stars(&none.beatmap).unwrap() < 1.0); // 空でも計算できる
        let new = splice(&s, &old, &none, 36_500, 39_500).unwrap();
        assert_eq!(new.beatmap.objects, old.beatmap.objects[..2]);
    }

    type Asked = Vec<(f64, Option<usize>)>;

    /// 狙い stars に対し、results の順に結果が出たときの進み方: (頼み方の列, 選ばれた回, ログ)
    fn carry_out(
        plan: Plan,
        known: &mut Known,
        stopped: bool,
        results: &[Result<f64, &'static str>],
    ) -> (Asked, Result<f64>, Vec<String>) {
        let (mut asked, logs) = (vec![], std::cell::RefCell::new(vec![]));
        let made = plan.carry_out(known, &|| stopped, &|l| logs.borrow_mut().push(l.to_string()), |t| {
            asked.push((t.ask, t.round));
            let got = results[asked.len() - 1].map_err(|e| anyhow::anyhow!(e))?;
            Ok((got, got, got))
        });
        (asked, made, logs.into_inner())
    }

    #[test]
    fn careful_tries_until_close() {
        let go = |careful, stopped, results: &[_]| {
            let plan = Plan { stars: 4.0, lift: 0.0, trial: true, careful };
            let (asked, made, logs) = carry_out(plan, &mut Known::default(), stopped, results);
            (asked, made.ok(), logs)
        };
        // ふだんは、全体を作るのは1回だけ
        let (asked, made, logs) = go(false, false, &[Ok(4.1), Ok(5.5)]);
        assert_eq!((asked.len(), made, logs.len()), (2, Some(5.5), 0));
        // 近くなったらやめる。高く出たら、次は低く頼む
        let (asked, made, logs) = go(true, false, &[Ok(4.1), Ok(5.0), Ok(3.9), Ok(4.0)]);
        assert_eq!((asked.len(), made), (3, Some(3.9)));
        assert_eq!(asked.iter().map(|a| a.1).collect::<Vec<_>>(), [None, Some(0), Some(1)]);
        assert!(asked[2].0 < asked[1].0 - 0.3, "{asked:?}");
        assert_eq!(logs.len(), 2, "{logs:?}");
        // 近づかなくても決まった回数でやめて、いちばん近いものを使う
        let (asked, made, _) = go(true, false, &[Ok(4.1), Ok(5.0), Ok(3.5), Ok(5.0), Ok(3.0), Ok(4.0)]);
        assert_eq!((asked.len(), made), (1 + CAREFUL_TRIES, Some(3.5)));
        // 途中の失敗や中止では、できているものを返す
        for stopped in [false, true] {
            let (asked, made, _) = go(true, stopped, &[Ok(4.1), Ok(5.0), Err("だめ")]);
            assert_eq!((asked.len(), made), (3, Some(5.0)));
        }
        // まだ何もできていなければ、失敗は失敗
        assert_eq!(go(true, false, &[Ok(4.1), Err("だめ")]).1, None);
        assert_eq!(go(true, false, &[Err("だめ")]).1, None);
    }

    #[test]
    fn careful_gives_up_on_the_impossible() {
        // 指示の上限でも大きく足りない
        let plan = || Plan { stars: 8.5, lift: 0.0, trial: false, careful: true };
        let (asked, made, _) = carry_out(plan(), &mut Known::default(), false, &[Ok(6.0), Ok(6.5)]);
        assert_eq!((asked, made.unwrap()), (vec![(MAX_ASK, Some(0))], 6.0));
        // 少しの差なら、運で届くことがあるので続ける
        let (asked, ..) = carry_out(plan(), &mut Known::default(), false, &[Ok(7.8), Ok(8.3)]);
        assert_eq!(asked, [(MAX_ASK, Some(0)), (MAX_ASK, Some(1))]);
    }

    #[test]
    fn short_songs_learn_from_the_whole() {
        let plan = Plan { stars: 4.0, lift: 0.0, trial: false, careful: false };
        let (asked, made, _) = carry_out(plan, &mut Known::default(), false, &[Ok(3.0), Ok(3.2), Ok(4.0)]);
        assert_eq!((asked.len(), made.unwrap()), (2, 3.2));
    }

    #[test]
    fn aims_high_when_it_can_be_eased() {
        let plan = Plan { stars: 4.0, lift: 0.5, trial: true, careful: true };
        let (mut asked, mut known) = (vec![], Known::default());
        let made = plan.carry_out(&mut known, &|| false, &|_| {}, |t| {
            asked.push(t.ask);
            // 仕上げで 0.6 下がる
            Ok((t.round, 4.5, if t.round.is_some() { 3.9 } else { 0.0 }))
        });
        // AIが区別できる 0.5 刻みで頼む
        assert_eq!((asked, made.unwrap()), (vec![5.0; 2], Some(0)));
        // 覚えるのは、AIが作ったままの★
        assert!(known.pairs.iter().all(|p| p.1 == 4.5));
    }

    #[test]
    fn known_belongs_to_one_song() {
        let s = song_with_rests();
        let mut k = Known::default();
        let std = Options::default();
        (0..40).for_each(|i| k.of(&s, &std).add(2.0 + i as f64 / 10.0, 3.0));
        k.add(MAX_ASK, 5.0); // 頭打ちのものは覚えない
        assert_eq!((k.pairs.len(), k.pairs[Known::MOST - 1].0), (Known::MOST, 5.9));
        assert_eq!(k.of(&s.clone(), &std).pairs.len(), Known::MOST);
        // 拍を変えたら使わない
        let other = s.clone().with_tempo(Hints { bpm: Some(120.0), ..Default::default() });
        assert!(k.of(&other, &std).pairs.is_empty());
        k.add(3.0, 3.0);
        // 中身が同じでも、別に読み込んだ曲では使わない
        assert!(k.of(&song_with_rests(), &std).pairs.is_empty());

        // 遊び方が違えば使わない
        k.add(3.0, 3.0);
        let mania = Options { mode: Mode::Mania(4), ..Default::default() };
        let (s, song) = (song_with_rests(), &mut k);
        song.of(&s, &mania).add(3.0, 3.0);
        assert_eq!(song.of(&s, &mania).pairs.len(), 1);
        assert!(song.of(&s, &Options { mode: Mode::Mania(7), ..Default::default() }).pairs.is_empty());

        // 覚えがあれば試作をせず、その分を見込んで頼む
        k.add(4.0, 3.0);
        let plan = Plan { stars: 4.0, lift: 0.0, trial: true, careful: false };
        let (asked, ..) = carry_out(plan, &mut k, false, &[Ok(4.0)]);
        assert_eq!(asked, [(next_ask(&[(4.0, 3.0)], 4.0), Some(0))]);
        assert_eq!(k.pairs.len(), 2);
        // 離れた★の結果しかなければ、試作から始める
        let plan = Plan { stars: 6.0, lift: 0.0, trial: true, careful: false };
        let (asked, ..) = carry_out(plan, &mut k, false, &[Ok(6.0), Ok(6.0)]);
        assert_eq!(asked[0], (next_ask(&[], 6.0), None));
    }

    #[test]
    fn eta_formats_cleanly() {
        assert_eq!(format_eta(10.0, 0, 10), "");
        assert_eq!(format_eta(10.0, 10, 10), "");
        assert_eq!(format_eta(20.0, 4, 10), "（あと約 30秒）");
        assert_eq!(format_eta(60.0, 5, 10), "（あと約 1分）");
        assert_eq!(format_eta(90.0, 5, 10), "（あと約 1分30秒）");
        assert_eq!(format_eta(125.0, 5, 10), "（あと約 2分05秒）");
    }

    #[test]
    fn progress_formats_counts_tps_and_eta() {
        assert_eq!(format_progress(1, 20, None, 0), "（1/20）");
        assert_eq!(format_progress(5, 20, Some(20.0), 2800), "（5/20、140 tok/s、あと約 1分15秒）");
        assert_eq!(format_progress(20, 20, Some(50.0), 7500), "（20/20、150 tok/s）");
    }

    #[test]
    fn replays_the_original() {
        replay("tests/data/ai_replay.npz", "clip6", Mode::Std);
        replay("tests/data/ai_replay.npz", "clip2", Mode::Std);
        replay("tests/data/mania_replay.npz", "mania4", Mode::Mania(4));
        replay("tests/data/mania_replay.npz", "mania7", Mode::Mania(7));
        replay("tests/data/taiko_replay.npz", "taiko", Mode::Taiko);
        replay("tests/data/catch_replay.npz", "catch", Mode::Catch);
        let more = ".local/golden/replay_full.npz"; // 手元にだけある長い記録
        if std::path::Path::new(more).exists() {
            replay(more, "full", Mode::Std);
            replay(more, "clip", Mode::Std);
        }
    }
}
