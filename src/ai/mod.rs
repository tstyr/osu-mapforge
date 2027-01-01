//! C: 公開AIモデル Mapperatorinator V32 (MIT) で譜面を作る。

pub mod decode;
pub mod gpu;
pub mod mel;
pub mod model;
mod post;
pub mod setup;
pub mod tokens;

use std::sync::atomic::Ordering::Relaxed;

use anyhow::{Result, bail};

use crate::analysis::FPS;
use crate::audio::Audio;
use crate::check;
use crate::generate::{Made, Options, Song, level_name, set_breaks, timing_shell};
pub use model::{Device, Model};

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
/// 指示を1上げたときに上がる★（3曲の実測）。8 より上は指示しても★が上がらない
const SLOPE: f64 = 0.93;
const MAX_ASK: f64 = 8.0;

/// 何を作るか
pub enum Job {
    /// 曲全体。AIは★をきっちり守らないので、先に一部を試作して指示を合わせる
    Whole,
    /// start..end (ms) の前後だけ。ask は曲全体を作ったときの指示 (`Made::ask`)
    Part { start: i32, end: i32, ask: f64 },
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
    let stars = stars.clamp(1.0, 9.0);
    let on = if model.on_gpu() { "" } else { "（CPU）" };
    let mut run = |ask, range, what: &str| {
        attempt(model, song, audio, stars, ask, opt, range, &|p| log(&format!("{what}{on} {p}%")))
    };
    if let Job::Part { start, end, ask } = job {
        return run(ask, Some((start, end)), "AIで作り直し中");
    }
    // 短い曲は、試作の代わりに全体を作ってみる
    let trial = (song.end - song.start > 2.5 * TRIAL).then(|| busiest(song));
    let share = if trial.is_some() { TRIAL_SHARE } else { 1.0 };
    let mut tried: Vec<(f64, f64)> = vec![];
    let mut whole: Option<Made> = None;
    let mut ask = next_ask(&[], stars);
    for _ in 0..TRIES {
        let made = run(ask, trial, "AIで難しさを合わせています")?;
        let got = made.stars / share;
        tried.push((ask, got));
        let miss = (got - stars).abs();
        if trial.is_none() && whole.as_ref().is_none_or(|w| miss < (w.stars - stars).abs()) {
            whole = Some(made);
        }
        let next = next_ask(&tried, stars);
        let settled = miss < 0.35 || (next - ask).abs() < 0.3;
        ask = next;
        if settled {
            break;
        }
    }
    match whole {
        Some(m) => Ok(m),
        None => run(ask, None, "AIで生成中"),
    }
}

/// これまでの (指示, 結果) から、次の指示を決める。同じ指示でも結果は ±0.3 ほどばらつくので、
/// 効き方の傾きは測定値に固定し、曲ごとのずれだけを平均から求める。
fn next_ask(tried: &[(f64, f64)], stars: f64) -> f64 {
    let shift = tried.iter().map(|t| t.1 - SLOPE * t.0).sum::<f64>() / tried.len().max(1) as f64;
    ((stars - shift) / SLOPE).clamp(1.0, MAX_ASK)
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

#[allow(clippy::too_many_arguments)]
fn attempt(
    model: &mut Model,
    song: &Song,
    audio: &[f32],
    stars: f64,
    ask: f64,
    opt: &Options,
    range: Option<(i32, i32)>,
    tell: &dyn Fn(usize),
) -> Result<Made> {
    let mut shell = timing_shell(song, stars, opt);
    shell.timing.retain(|p| p.uninherited);
    let order = tokens::Order {
        stars: ask,
        year: 2022,
        hitsounds: true,
        slider_multiplier: shell.slider_multiplier,
        cs: shell.cs,
        song_length: audio.len() as f64 * 1000.0 / decode::RATE as f64,
    };
    let reds: Vec<_> = shell.timing.iter().map(|p| (p.time, p.beat_length, p.meter)).collect();
    let timing = decode::timing_track(&reds, order.song_length);
    let windows = decode::windows(audio.len(), range);
    let mut rng = fastrand::Rng::with_seed(opt.seed);
    let mut told = 0;
    let events = decode::run(&order, &timing, &windows, range, |i, prompt, rules| {
        if model.stop.load(Relaxed) {
            bail!("中止しました");
        }
        let mut since = None;
        let got = model.write(&audio[windows[i].sample.min(audio.len())..], prompt, rules, |logits| {
            rules.apply(logits, since, decode::TEMPERATURE);
            let t = decode::sample(logits, decode::TOP_P, &mut rng);
            if tokens::TIME.contains(&t) {
                since = Some(t);
            }
            t
        });
        let percent = (i + 1) * 100 / windows.len();
        if percent / 5 > told {
            told = percent / 5;
            tell(percent);
        }
        got
    })?;
    let mut bm = post::assemble(&shell, &events, &song.kiai);
    bm.objects.retain(|o| o.end() as f64 <= song.features.duration * 1000.0); // 曲の外まで置くことがある
    if bm.objects.is_empty() {
        bail!("AIがノーツを1つも置きませんでした。★か曲の範囲を変えてみてください");
    }
    set_breaks(&mut bm);
    let mut issues = check::problems(&bm, song.features.duration * 1000.0);
    let got = check::stars(&bm)?;
    bm.version = format!("AI {}", level_name(got)); // 狙いどおりとは限らないので、結果で名付ける
    if range.is_none() && (got - stars).abs() > 0.7 {
        issues.push(format!("★{stars} を狙いましたが、AIでは ★{got:.2} になりました"));
    }
    Ok(Made { stars: got, target: stars, beatmap: bm, issues, borrowed: 0.0, ask })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::npz::{Data, Npz};
    use crate::osufile::{Beatmap, Kind, parse};

    /// 本家 (PyTorch版) の実行記録: 各窓の前置きと出力、最後にできた譜面。
    /// 同じ出力をもらったとき、同じ前置きを作り、同じ譜面に組み立てられるかを見る。
    fn replay(file: &str, name: &str) {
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
            slider_multiplier: shell.slider_multiplier,
            cs: shell.cs,
            song_length: samples as f64 / 16.0,
        };
        let range = (info[2] >= 0.0).then_some((info[2] as i32, info[3] as i32));
        let reds: Vec<_> = shell.timing.iter().map(|p| (p.time, p.beat_length, p.meter)).collect();
        let timing = decode::timing_track(&reds, order.song_length);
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
        same_map(&post::assemble(&shell, &events, &[]), &want);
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

    #[test]
    fn replays_the_original() {
        replay("tests/data/ai_replay.npz", "clip6");
        replay("tests/data/ai_replay.npz", "clip2");
        let more = ".local/golden/replay_full.npz"; // 手元にだけある長い記録
        if std::path::Path::new(more).exists() {
            replay(more, "full");
            replay(more, "clip");
        }
    }
}
