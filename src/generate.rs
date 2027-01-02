//! 曲 → 譜面。解析、リズム、配置、★合わせをつなぐ。

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};

use crate::analysis::{self, FPS, Features, METER, Tempo};
use crate::audio;
use crate::check;
use crate::math::*;
use crate::osufile::{Beatmap, CLAP, FINISH, Mode, TimingPoint};
use crate::placement::{Note, Placer};
use crate::rhythm::{self, CIRCLE, Grid, HEAD, HOLD, Listener, NONE, REPEAT, TAIL, is_hit};
use crate::style::Style;
use crate::{catch, mania, taiko};

/// 実譜面の★ごとの中央値
const STAR_KEYS: [f64; 10] = [1.2, 1.8, 2.25, 2.85, 3.6, 4.35, 5.0, 5.65, 6.5, 8.0];
const AR: [f64; 10] = [3.0, 3.5, 5.0, 6.0, 8.0, 8.7, 9.0, 9.2, 9.4, 9.7];
const OD: [f64; 10] = [2.0, 3.0, 4.0, 5.0, 6.2, 7.5, 8.0, 8.5, 9.0, 9.2];
const CS: [f64; 10] = [3.0, 3.0, 3.2, 3.7, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0];
const HP: [f64; 10] = [2.0, 2.3, 3.0, 4.0, 5.0, 5.4, 5.5, 6.0, 5.7, 5.0];
/// osu!mania の OD と HP。手元に実譜面がないので、ランク譜面の慣例による目安
const MANIA_OD: [f64; 10] = [6.0, 6.5, 7.0, 7.3, 7.7, 8.0, 8.0, 8.3, 8.5, 8.8];
const MANIA_HP: [f64; 10] = [6.5, 7.0, 7.3, 7.5, 7.8, 8.0, 8.0, 8.0, 8.0, 8.0];
/// スライダー px/秒
const SPEED: [f64; 10] = [157.0, 240.0, 285.0, 333.0, 408.0, 469.0, 514.0, 567.0, 662.0, 800.0];
/// 新しいコンボの間隔(拍)
const COMBO: [f64; 10] = [8.0, 8.0, 8.0, 4.0, 4.0, 4.0, 4.0, 4.0, 2.0, 2.0];

pub const PRESETS: [(&str, f64); 5] =
    [("Easy", 1.7), ("Normal", 2.3), ("Hard", 3.4), ("Insane", 4.7), ("Extra", 5.8)];

fn lookup(table: &[f64; 10], stars: f64) -> f64 {
    interp(stars, &STAR_KEYS, table)
}

pub(crate) fn lookup1(table: &[f64; 10], stars: f64) -> f64 {
    (lookup(table, stars) * 10.0).round() / 10.0
}

/// 解析済みの曲。難易度をいくつ作っても解析は1回で済む。
#[derive(Clone)]
pub struct Song {
    pub path: PathBuf,
    pub features: Arc<Features>,
    pub tempo: Tempo,
    pub div: usize,
    pub start: f64,
    pub end: f64,
    /// 秒
    pub kiai: Vec<(f64, f64)>,
    pub title: String,
    pub artist: String,
    /// osu! の英字欄に入れる名前
    pub title_ascii: String,
    pub artist_ascii: String,
}

/// 利用者が値を分かっているときの指定。None は自動。
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct Hints {
    pub bpm: Option<f64>,
    pub offset_ms: Option<f64>,
    pub div: Option<usize>,
}

impl Song {
    pub fn load(path: &Path, hints: Hints) -> Result<(Self, audio::Audio)> {
        let a = audio::decode(path)?;
        let f = analysis::extract(&a.mono(analysis::SR));
        let mut song = Self::from_features(f, hints)?;
        song.path = path.to_path_buf();
        let stem = path.file_stem().map(|s| s.to_string_lossy().into_owned());
        song.title = a.title.clone().or(stem).unwrap_or_else(|| "Untitled".into());
        song.artist = a.artist.clone().unwrap_or_else(|| "Unknown".into());
        song.title_ascii = crate::roman::romanize(&song.title);
        song.artist_ascii = crate::roman::romanize(&song.artist);
        Ok((song, a))
    }

    pub fn from_features(f: Features, hints: Hints) -> Result<Self> {
        let (start, end) = audible_range(&f)?;
        let song = Self {
            path: PathBuf::new(),
            features: Arc::new(f),
            tempo: Tempo { segments: vec![], steady: 0.0 },
            div: 4,
            start,
            end,
            kiai: vec![],
            title: "Untitled".into(),
            artist: "Unknown".into(),
            title_ascii: String::new(),
            artist_ascii: String::new(),
        };
        Ok(song.with_tempo(hints))
    }

    pub fn with_tempo(mut self, h: Hints) -> Self {
        self.tempo = analysis::estimate_tempo(&self.features, h.bpm, h.offset_ms.map(|o| o / 1000.0));
        self.div = h.div.unwrap_or_else(|| rhythm::choose_div(&self.features, &self.tempo));
        self.kiai = find_kiai(&self.features, &self.tempo);
        self
    }
}

/// これ以下の音量 (dB) は無音とみなす。
pub(crate) fn quiet_limit(f: &Features) -> f32 {
    quantile(&f.loud, 0.9) as f32 - 32.0
}

fn audible_range(f: &Features) -> Result<(f64, f64)> {
    let limit = quiet_limit(f);
    let first = f.loud.iter().position(|v| *v > limit);
    let last = f.loud.iter().rposition(|v| *v > limit);
    match (first, last) {
        (Some(a), Some(b)) if quantile(&f.loud, 0.9) > -90.0 => {
            Ok(((a as f64 / FPS - 0.05).max(0.0), (f.duration - 0.3).min(b as f64 / FPS)))
        }
        _ => bail!("音が入っていないファイルです"),
    }
}

/// サビらしい所: 4小節単位で見て、音量と打点がともに大きいまとまり。
fn find_kiai(f: &Features, tempo: &Tempo) -> Vec<(f64, f64)> {
    let beats = tempo.beats(f.duration - 0.2);
    let near = |b: &f64| (b - tempo.segments[0].time).abs();
    let Some(first) = (0..beats.len()).min_by(|&a, &b| near(&beats[a]).total_cmp(&near(&beats[b]))) else {
        return vec![];
    };
    let bars: Vec<f64> = beats.iter().skip(first % METER).step_by(METER).copied().collect();
    if bars.len() < 24 {
        return vec![];
    }
    let fr: Vec<usize> = bars.iter().map(|b| clamp_index(b * FPS, f.frames())).collect();
    let per_bar = |v: &[f32]| -> Vec<f32> { fr.windows(2).map(|w| mean(&v[w[0]..w[1]]) as f32).collect() };
    let z = |v: Vec<f32>| -> Vec<f32> {
        let (m, s) = (mean(&v) as f32, std_dev(&v) as f32 + 1e-9);
        v.iter().map(|x| (x - m) / s).collect()
    };
    let loud = z(per_bar(&f.loud));
    let hits = z(per_bar(&f.onset[2]).iter().zip(per_bar(&f.onset[3])).map(|(a, b)| (a + b) / 2.0).collect());
    let s = smooth(&loud.iter().zip(&hits).map(|(a, b)| a + 0.6 * b).collect::<Vec<_>>(), 4);
    let level: Vec<f32> = s.chunks(4).map(|c| mean(c) as f32).collect();
    let limit = quantile(&level, 0.68) as f32;
    let mut hot: Vec<bool> = level.iter().map(|v| *v > limit).collect();
    // 1ブロックだけの抜け・はみ出しをならす
    for i in 1..hot.len() - 1 {
        if hot[i - 1] == hot[i + 1] {
            hot[i] = hot[i - 1];
        }
    }
    let mut out = vec![];
    let mut i = 0;
    while i < hot.len() {
        let n = hot[i..].iter().take_while(|h| **h).count();
        if n >= 2 {
            out.push((bars[i * 4], bars[((i + n) * 4).min(s.len())]));
        }
        i += n.max(1);
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Engine {
    /// A: ルールだけ
    Rule,
    /// B: 学習したリズム + 手本の形
    Style,
    /// C: AIモデル（`ai::make_map` が作る）
    Ai,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Options {
    pub engine: Engine,
    #[serde(skip)]
    pub style: Option<Arc<Style>>,
    pub seed: u64,
    /// ノーツ量の倍率
    pub density: f64,
    /// スライダー率（osu!mania では長押しの率）。None なら手本か標準値
    pub slider: Option<f64>,
    pub mode: Mode,
    /// AI: ★が狙いから外れたら、近いものができるまで何回か作り直す
    pub careful: bool,
    /// AI（osu!）: ジャンプ主体・すっきり寄りの配置に整える（短連打や短いスライダーを抑える）
    pub clean: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            engine: Engine::Style,
            style: None,
            seed: 1,
            density: 1.0,
            slider: None,
            mode: Mode::Std,
            careful: false,
            clean: false,
        }
    }
}

#[derive(Clone, Serialize, Deserialize)]
pub struct Made {
    pub beatmap: Beatmap,
    pub stars: f64,
    pub target: f64,
    pub issues: Vec<String>,
    /// 手本の形を使えたノーツの割合
    pub borrowed: f64,
    /// AIへの★の指示（AI以外では target と同じ）
    pub ask: f64,
}

/// 無音に近い所は休みにする。
pub(crate) fn active_ticks(song: &Song, g: &Grid) -> Vec<bool> {
    let f = &song.features;
    let limit = quiet_limit(f);
    let loud = smooth(&f.loud, (FPS * 0.5) as usize);
    g.times
        .iter()
        .map(|&t| loud[clamp_index(t * FPS, loud.len())] > limit && t >= song.start - 0.03 && t <= song.end)
        .collect()
}

fn energy_curve(song: &Song, g: &Grid) -> Vec<f64> {
    let wide = smooth(&song.features.loud, (FPS * 4.0) as usize);
    let loud: Vec<f32> = g.times.iter().map(|t| wide[clamp_index(t * FPS, wide.len())]).collect();
    let top = quantile(&loud, 0.9);
    g.times
        .iter()
        .zip(&loud)
        .map(|(&t, &v)| {
            let hot = song.kiai.iter().any(|k| t >= k.0 - 0.02 && t < k.1 - 0.02);
            interp(v as f64 - top, &[-14.0, -5.0, 0.0], &[0.8, 0.95, 1.05]) + if hot { 0.08 } else { 0.0 }
        })
        .collect()
}

pub fn make_map(song: &Song, stars: f64, opt: &Options, log: &dyn Fn(&str)) -> Result<Made> {
    if opt.mode != Mode::Std && opt.engine == Engine::Style {
        bail!("手本は osu! の譜面専用です。{} はルールかAIで作ってください", opt.mode.label());
    }
    match opt.mode {
        Mode::Std => {}
        Mode::Taiko => return taiko::make_map(song, stars, opt, log),
        Mode::Catch => return catch::make_map(song, stars, opt, log),
        Mode::Mania(keys) => return mania::make_map(song, keys, stars, opt, log),
    }
    let stars = stars.clamp(1.0, 9.0);
    let f = &song.features;
    let g = Grid::new(&song.tempo, (song.start - 0.05).max(0.0), song.end, song.div);
    let act = active_ticks(song, &g);
    let seconds: f64 = g.beat.iter().zip(&act).filter(|x| *x.1).map(|x| x.0 / g.div as f64).sum();
    if seconds < 3.0 {
        bail!("譜面を置ける区間がほとんどありません");
    }
    let learned = opt.engine == Engine::Style;
    let listener = learned.then(|| Listener::new(f, &g, stars));
    let style = opt.style.as_deref().filter(|_| learned);
    let share = opt
        .slider
        .or(style.map(|s| s.slider_share(stars)))
        .unwrap_or_else(|| interp(stars, &[1.5, 3.0, 5.0, 7.0], &[0.57, 0.49, 0.42, 0.38]));
    let energy = energy_curve(song, &g);
    let base = rhythm::target_density(stars).max(0.4) * seconds * opt.density;
    let shell = timing_shell(song, stars, opt);

    let (mut density, mut spread) = (1.0f64, 1.0f64);
    let (lo, hi) = (0.6, if learned { 1.9 } else { 2.6 });
    let mut best: Option<Made> = None;
    let mut cached: Option<(f64, Vec<Note>)> = None;
    for _ in 0..9 {
        if cached.as_ref().is_none_or(|c| c.0 != density) {
            let count = ((base * density).round() as usize).max(8);
            let labels = match &listener {
                Some(m) => slider_match(m, &m.choose(count, Some(&act)), opt.seed, share, &act),
                None => trim_sliders(rhythm::by_rules(f, &g, stars, count, Some(&act)), share, opt.seed),
            };
            cached = Some((density, to_notes(&labels, &g, song, &shell, stars, &energy)));
        }
        let notes = &cached.as_ref().unwrap().1;
        let (objects, borrowed) = Placer::new(notes, stars, shell.cs, spread, opt.seed + 1, style).run()?;
        let mut bm = Beatmap { objects, ..shell.clone() };
        set_breaks(&mut bm);
        let got = check::stars(&bm)?;
        log(&format!("★{got:.2}（目標 {stars:.2}）  密度×{density:.2} 間隔×{spread:.2}"));
        let off = (got - stars).abs();
        if best.as_ref().is_none_or(|b| off < (b.stars - stars).abs()) {
            let borrowed = borrowed as f64 / notes.len().max(1) as f64;
            best =
                Some(Made { beatmap: bm, stars: got, target: stars, issues: vec![], borrowed, ask: stars });
        }
        if off < 0.06 {
            break;
        }
        // ★は間隔にも密度にもおおむねべき乗で効く。まず間隔、届かなければ密度を動かす
        let gain = stars / got.max(0.1);
        let want = spread * gain.powf(1.4);
        if (lo..=hi).contains(&want) {
            spread = want;
        } else {
            spread = want.clamp(lo, hi) * 0.7 + 0.3;
            density *= gain.powf(1.2).clamp(0.7, 1.4);
        }
    }
    let mut best = best.unwrap();
    best.issues = check::problems(&best.beatmap, f.duration * 1000.0);
    Ok(best)
}

/// ノーツ以外（設定とタイミング）を埋めた譜面。
pub(crate) fn timing_shell(song: &Song, stars: f64, opt: &Options) -> Beatmap {
    let segments = &song.tempo.segments;
    let beat = median(&segments.iter().map(|s| s.beat_length).collect::<Vec<_>>());
    let mut bm = Beatmap {
        title: song.title.clone(),
        artist: song.artist.clone(),
        version: opt.mode.level(stars),
        mode: opt.mode.id(),
        ar: lookup1(&AR, stars),
        od: lookup1(&OD, stars),
        cs: lookup1(&CS, stars),
        hp: lookup1(&HP, stars),
        slider_multiplier: ((lookup(&SPEED, stars) * beat / 100.0).clamp(0.6, 3.4) * 100.0).round() / 100.0,
        timing: red_lines(&song.tempo),
        ..Default::default()
    };
    match opt.mode {
        Mode::Std => {}
        Mode::Taiko => taiko::settings(&mut bm, stars),
        Mode::Catch => catch::settings(&mut bm, stars),
        Mode::Mania(keys) => {
            (bm.cs, bm.slider_multiplier) = (keys as f64, 1.4);
            (bm.od, bm.hp) = (lookup1(&MANIA_OD, stars), lookup1(&MANIA_HP, stars));
            bm.ar = 5.0; // mania では使われない
        }
    }
    add_kiai(&mut bm, &song.kiai);
    let first = segments[0].time;
    let peak = song.kiai.first().map_or(first + (song.end - first) * 0.4, |k| k.0);
    bm.preview_time = (peak * 1000.0).round() as i32;
    bm
}

/// テンポ区間 → 赤線。最初の1本は曲頭に近い小節の頭へ動かす。
pub fn red_lines(tempo: &Tempo) -> Vec<TimingPoint> {
    let line = |(i, s): (usize, &analysis::Segment)| {
        let bar = s.beat_length * METER as f64;
        let t = if i == 0 { s.time - (s.time / bar).floor() * bar } else { s.time };
        // ノーツと同じ丸め方をする。端数を残すと、赤線と同時のノーツが赤線の手前になってしまう
        TimingPoint::red((t * 1000.0).round_ties_even(), s.beat_length * 1000.0, METER as i32)
    };
    tempo.segments.iter().enumerate().map(line).collect()
}

/// サビの印（kiai）を緑線で付ける。
fn add_kiai(bm: &mut Beatmap, kiai: &[(f64, f64)]) {
    for (a, b) in kiai {
        for (t, on) in [(a, true), (b, false)] {
            let mut p = TimingPoint::red((t * 1000.0).round(), -100.0, METER as i32);
            (p.uninherited, p.kiai, p.volume) = (false, on, if on { 70 } else { 60 });
            bm.timing.push(p);
        }
    }
    bm.timing.sort_by(|a, b| a.time.total_cmp(&b.time).then(b.uninherited.cmp(&a.uninherited)));
}

/// スライダー率が狙いに近づくように偏りを探す。
fn slider_match(m: &Listener, hits: &[bool], seed: u64, share: f64, act: &[bool]) -> Vec<u8> {
    let (mut lo, mut hi) = (-4.0f32, 4.0f32);
    let mut best: Option<(f64, Vec<u8>)> = None;
    for _ in 0..5 {
        let mid = (lo + hi) / 2.0;
        let lab = m.label(hits, seed, mid, act);
        let count = |f: &dyn Fn(u8) -> bool| lab.iter().filter(|l| f(**l)).count() as f64;
        let got = count(&|l| l == HEAD) / count(&is_hit).max(1.0);
        if best.as_ref().is_none_or(|b| (got - share).abs() < b.0) {
            best = Some(((got - share).abs(), lab));
        }
        if got < share { lo = mid } else { hi = mid }
    }
    best.unwrap().1
}

/// ルール版はスライダーが多すぎるので、狙いの率まで円に戻す。
pub(crate) fn trim_sliders(mut lab: Vec<u8>, share: f64, seed: u64) -> Vec<u8> {
    let mut heads: Vec<usize> = (0..lab.len()).filter(|&i| lab[i] == HEAD).collect();
    let keep = (share * lab.iter().filter(|l| is_hit(**l)).count() as f64) as usize;
    fastrand::Rng::with_seed(seed).shuffle(&mut heads);
    for &h in heads.iter().skip(keep) {
        lab[h] = CIRCLE;
        for l in &mut lab[h + 1..] {
            let was = std::mem::replace(l, NONE);
            if was == TAIL {
                break;
            }
            debug_assert!(matches!(was, HOLD | REPEAT));
        }
    }
    lab
}

pub(crate) fn to_notes(
    lab: &[u8],
    g: &Grid,
    song: &Song,
    shell: &Beatmap,
    stars: f64,
    energy: &[f64],
) -> Vec<Note> {
    let mut out: Vec<Note> = vec![];
    let bars = (lookup(&COMBO, stars) / METER as f64).round_ties_even();
    let every = if bars > 0.0 { bars } else { 0.5 }; // 小節数。0.5 は2拍ごと
    let combo_ticks = ((every * (METER * g.div) as f64) as usize).max(1);
    let (mut prev_end, mut last_combo) = (None::<f64>, None);
    let mut i = 0;
    while i < lab.len() {
        if !is_hit(lab[i]) {
            i += 1;
            continue;
        }
        let (beat, t) = (g.beat[i], g.times[i]);
        let mut n = Note {
            time: t * 1000.0,
            slider: false,
            gap: prev_end.map_or(4.0, |p| (t - p) / beat),
            beat: beat * 1000.0,
            duration: 0.0,
            slides: 1,
            px: 0.0,
            new_combo: false,
            energy: energy[i],
            sounds: vec![],
        };
        let mut j = i;
        if lab[i] == HEAD {
            j += lab[i..].iter().position(|l| *l == TAIL).expect("閉じていないスライダー");
            let ticks = j - i;
            let mut slides = 1 + lab[i..j].iter().filter(|l| **l == REPEAT).count();
            if ticks % slides != 0 {
                slides = 1;
            }
            n.duration = ticks as f64 / g.div as f64;
            n.px = n.duration / slides as f64 * shell.slider_multiplier * 100.0 * shell.sv_at(n.time);
            while n.px > 330.0 {
                // 画面を横切りすぎるので折り返す
                slides *= 2;
                n.px /= 2.0;
            }
            (n.slider, n.slides) = (true, slides as i32);
            if n.px < 14.0 {
                // 見えないほど短いものは円に
                (n.slider, n.slides, n.duration, n.px) = (false, 1, 0.0, 0.0);
                j = i;
            }
        }
        let combo = (i + g.pos[0]) / combo_ticks;
        n.new_combo = prev_end.is_none_or(|p| t - p > beat * 3.0) || last_combo != Some(combo);
        last_combo = Some(combo);
        // 効果音: 2・4拍目に手拍子、サビ頭にシンバル
        for k in 0..=if n.slider { n.slides as usize } else { 0 } {
            let at = (i + ((j - i) as f64 * k as f64 / n.slides as f64).round_ties_even() as usize)
                .min(g.len() - 1);
            let mut h = 0;
            if g.pos[at].is_multiple_of(g.div) && (g.pos[at] / g.div) % 2 == 1 && stars > 1.9 {
                h |= CLAP;
            }
            if song.kiai.iter().any(|q| (q.0 - g.times[at]).abs() < 0.02) {
                h |= FINISH;
            }
            n.sounds.push(h);
        }
        out.push(n);
        prev_end = Some(g.times[j]);
        i = j + 1;
    }
    out
}

pub fn set_breaks(bm: &mut Beatmap) {
    const LEAD: i32 = 1000; // 再開の前に、次のノーツが見える時間を残す
    bm.breaks.clear();
    let mut end = i32::MAX; // ここまでは何かを押している。mania では長押しが次のノーツより後まで続く
    for o in &bm.objects {
        if o.time > end.saturating_add(200 + LEAD + 2500) {
            bm.breaks.push((end + 200, o.time - LEAD));
        }
        end = if end == i32::MAX { o.end() } else { end.max(o.end()) };
    }
}

/// start..end だけ new に差し替え、残りは old のまま使う。
pub fn splice(song: &Song, old: &Made, new: &Made, start_ms: i32, end_ms: i32) -> Result<Made> {
    let keep = old.beatmap.objects.iter().filter(|o| o.end() < start_ms || o.time > end_ms);
    let fresh = new.beatmap.objects.iter().filter(|o| o.time >= start_ms && o.end() <= end_ms);
    let mut all: Vec<_> = keep.chain(fresh).cloned().collect();
    all.sort_by_key(|o| o.time);
    let mut bm = Beatmap { objects: vec![], ..old.beatmap.clone() };
    // mania では同じ鍵どうしだけが重なれない
    let (keys, gap) = (bm.keys(), if bm.keys().is_some() { 38 } else { 10 });
    let mut free = vec![i32::MIN; keys.unwrap_or(1) as usize];
    for o in all {
        let free = &mut free[keys.map_or(0, |k| o.column(k)) as usize];
        if o.time >= *free {
            *free = o.end() + gap;
            bm.objects.push(o);
        }
    }
    bm.timing = splice_timing(&old.beatmap.timing, &new.beatmap.timing, start_ms as f64, end_ms as f64);
    if bm.game() == Mode::Catch {
        catch::settle(&mut bm, old.stars, start_ms, end_ms)?;
        catch::join(&mut bm, old.stars, start_ms, end_ms);
    }
    set_breaks(&mut bm);
    let issues = check::problems(&bm, song.features.duration * 1000.0);
    Ok(Made { stars: check::stars(&bm)?, beatmap: bm, issues, ..old.clone() })
}

/// 速さ・音量・サビの指定も start..end だけ new に替える。赤線は両方とも同じであること。
/// 指定は次の指定まで続くものなので、境目にはその時点の状態を書き足す。
fn splice_timing(old: &[TimingPoint], new: &[TimingPoint], start: f64, end: f64) -> Vec<TimingPoint> {
    let after = end + 1.0; // ノーツの時刻は整数なので、範囲の次のノーツは早くてもここ
    let state = |from: &[TimingPoint], t: f64| {
        let p = from.iter().rfind(|p| p.time <= t)?;
        Some(TimingPoint { time: t, beat_length: -100.0 / p.sv(), uninherited: false, ..p.clone() })
    };
    let mut out: Vec<TimingPoint> = old.iter().filter(|p| p.time < start).cloned().collect();
    let mut join = |t: f64, from: &[TimingPoint], rest: &mut dyn Iterator<Item = &TimingPoint>| {
        let rest: Vec<_> = rest.cloned().collect();
        let look = |p: &TimingPoint| (p.sv(), p.volume, p.kiai, p.sample_set);
        // すでに同じ状態なら書き足さない
        out.extend(rest.iter().filter(|p| p.uninherited && p.time <= t).cloned());
        let edge = state(from, t).filter(|p| out.last().is_none_or(|l| look(l) != look(p)));
        out.extend(edge);
        out.extend(rest.into_iter().filter(|p| p.time > t));
    };
    join(start, new, &mut new.iter().filter(|p| (start..=end).contains(&p.time)));
    join(after, old, &mut old.iter().filter(|p| p.time > end));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::{SR, click_song, extract};

    fn song() -> Song {
        Song::from_features(extract(&click_song(150.0, 0.2, 60.0)), Hints::default()).unwrap()
    }

    fn sample_style() -> Arc<Style> {
        // 自分で作った譜面を手本にする
        let s = song();
        let maps: Vec<_> = [2.5, 3.5, 4.5]
            .iter()
            .map(|&x| {
                let opt = Options { engine: Engine::Rule, ..Default::default() };
                let m = make_map(&s, x, &opt, &|_| {}).unwrap();
                (m.stars, m.beatmap)
            })
            .collect();
        Arc::new(Style::build(&maps).unwrap())
    }

    /// 1拍の4分の1だけずれた所にしか音がない曲。やさしい譜面では使わない所だけれど、空や落ちるのは困る。
    #[test]
    fn sounds_only_between_beats() {
        let mut y = vec![0.0f32; (18.0 * SR as f64) as usize];
        for k in 0..20 {
            let at = ((0.9375 + 0.75 * k as f64 - 0.1275) * SR as f64) as usize;
            for i in 0..(0.255 * SR as f64) as usize {
                y[at + i] = 0.5 * (i as f32 / SR as f32 * 440.0 * std::f32::consts::TAU).sin();
            }
        }
        let hints = Hints { bpm: Some(80.0), offset_ms: Some(0.0), div: Some(4) };
        let s = Song::from_features(extract(&y), hints).unwrap();
        for mode in [Mode::Std, Mode::Taiko, Mode::Catch, Mode::Mania(4), Mode::Mania(7)] {
            for stars in [1.0, 1.7, 2.5, 4.0] {
                let opt = Options { engine: Engine::Rule, mode, ..Default::default() };
                let m = make_map(&s, stars, &opt, &|_| {}).unwrap();
                assert!(!m.beatmap.objects.is_empty(), "{mode} {stars}");
            }
        }
    }

    #[test]
    fn both_engines_make_clean_maps() {
        let (s, style) = (song(), sample_style());
        for (engine, style) in [(Engine::Rule, None), (Engine::Style, None), (Engine::Style, Some(style))] {
            let opt = Options { engine, style: style.clone(), ..Default::default() };
            for stars in [2.0, 3.5, 5.0] {
                let m = make_map(&s, stars, &opt, &|_| {}).unwrap();
                assert!(m.issues.is_empty(), "{engine:?} {stars}: {:?}", m.issues);
                assert!((m.stars - stars).abs() < 0.5, "{engine:?} {stars}: {}", m.stars);
                assert_eq!(m.borrowed > 0.3, style.is_some(), "{}", m.borrowed);
                let again = make_map(&s, stars, &opt, &|_| {}).unwrap();
                assert_eq!(again.beatmap.dumps(), m.beatmap.dumps());
            }
        }
    }

    #[test]
    fn splice_changes_only_the_range() {
        let s = song();
        let make = |seed| make_map(&s, 3.5, &Options { seed, ..Default::default() }, &|_| {}).unwrap();
        let (a, b) = (make(1), make(2));
        let c = splice(&s, &a, &b, 20_000, 30_000).unwrap();
        assert!(c.issues.is_empty(), "{:?}", c.issues);
        let outside = |m: &Made| -> Vec<_> {
            m.beatmap.objects.iter().filter(|o| o.end() < 19_000 || o.time > 31_000).cloned().collect()
        };
        assert_eq!(outside(&a), outside(&c));
        assert_ne!(a.beatmap.objects, c.beatmap.objects);
    }

    /// AIの譜面はスライダーごとに速さが違う。差し替えても、それぞれ元の速さのままでないといけない。
    #[test]
    fn splice_keeps_the_speed_of_each_side() {
        let s = song();
        let base =
            make_map(&s, 3.5, &Options { engine: Engine::Rule, ..Default::default() }, &|_| {}).unwrap();
        let with_speed = |speed: f64, volume: i32| {
            let mut m = base.clone();
            m.beatmap.timing.retain(|p| p.uninherited);
            let first = m.beatmap.timing[0].clone();
            let green = TimingPoint { beat_length: -100.0 / speed, uninherited: false, volume, ..first };
            m.beatmap.timing.push(green);
            for o in m.beatmap.objects.iter_mut().filter(|o| o.kind == crate::osufile::Kind::Slider) {
                o.length *= speed;
            }
            m
        };
        let (a, b) = (with_speed(0.5, 40), with_speed(0.8, 90));
        let c = splice(&s, &a, &b, 20_000, 30_000).unwrap();
        let slow = |m: &Made| m.issues.iter().filter(|i| i.contains("速度")).count();
        assert_eq!(slow(&c), 0, "{:?}", c.issues);
        let sliders = |inside: bool| {
            let m = &c.beatmap;
            let all = m.objects.iter().filter(|o| o.kind == crate::osufile::Kind::Slider);
            all.filter(|o| (20_000..=30_000).contains(&o.time) == inside)
                .map(|o| m.sv_at(o.time as f64))
                .collect()
        };
        let (inner, outer): (Vec<f64>, Vec<f64>) = (sliders(true), sliders(false));
        assert!(inner.len() > 3 && outer.len() > 3);
        assert!(inner.iter().all(|v| (v - 0.8).abs() < 1e-9), "{inner:?}");
        assert!(outer.iter().all(|v| (v - 0.5).abs() < 1e-9), "{outer:?}");
        let volume = |t: f64| c.beatmap.timing.iter().rfind(|p| p.time <= t).unwrap().volume;
        assert_eq!([19_999.0, 20_000.0, 30_000.0, 30_001.0].map(volume), [40, 90, 90, 40]);
    }

    #[test]
    fn style_survives_saving() {
        let style = sample_style();
        let p = std::env::temp_dir().join(format!("mapforge-{}.style.npz", std::process::id()));
        style.save(&p).unwrap();
        let back = Style::load(&p).unwrap();
        std::fs::remove_file(&p).unwrap();
        assert_eq!((back.len(), back.maps()), (style.len(), 3));
        let s = song();
        let make = |style: Arc<Style>| {
            make_map(&s, 3.0, &Options { style: Some(style), ..Default::default() }, &|_| {}).unwrap()
        };
        assert_eq!(make(style).beatmap.dumps(), make(Arc::new(back)).beatmap.dumps());
    }

    #[test]
    fn silence_is_refused() {
        assert!(Song::from_features(extract(&vec![0.0; 22050 * 10]), Hints::default()).is_err());
    }
}
