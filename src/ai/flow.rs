//! AIが作った osu! の譜面を、打ちやすい形に整える。
//!
//! AIは★を上げるとき、ジャンプを広げるより 1/4 拍の短い連打を増やしがちで、人の譜面の3倍以上も並べる。
//! 少しやさしめに作らせ、弱い音の連打を人の譜面並みまで減らしてから、ジャンプを広げて狙いの★に届かせる。

use anyhow::Result;

use crate::analysis::{FPS, Features};
use crate::check;
use crate::math::interp;
use crate::osufile::{Beatmap, HEIGHT, HitObject, Kind, WIDTH, control_path, curve_path, fit_inside};

/// ★ごとの、1分あたりの短い連打の数。人の譜面 1136 枚の、多いほうから4分の1の所
const STARS: [f64; 5] = [2.5, 3.4, 4.6, 5.9, 7.0];
const BURSTS: [f64; 5] = [6.0, 13.0, 23.5, 36.0, 60.0];
/// 1/2 拍のジャンプの大きさ（ノーツの直径が 1）。人の譜面の中央
const JUMPS: [f64; 5] = [1.0, 1.2, 1.85, 2.2, 2.4];
/// 連打（1/4 拍間隔）の1歩の間隔の上限（ノーツの直径が 1）。★5台で広いジグザグ連打になりすぎないようにする
const STREAM_STEP: [f64; 5] = [0.22, 0.28, 0.35, 0.44, 0.58];
/// これより長い連打は流れとして作られたものなので、残す
const SHORT: usize = 4;
/// ジャンプの幅の倍率の範囲（広げすぎると全部ジャンプになって遊びにくくなる）
const NARROW: f64 = 0.80;
const WIDE: f64 = 1.25;
/// 仕上がりのジャンプの大きさの範囲。`JUMPS` の何倍か
const SMALL: f64 = 0.9;
const LARGE: f64 = 1.15;
/// これよりすでに離れている所（直径が1）は広げない。大きいジャンプが画面端まで飛ぶのを防ぐ
const BIG_FROM: f64 = 1.8;
const BIG_STOP: f64 = 2.6;
/// 1つのまとまりを余分に動かしてよい距離の上限（直径が1）
const MAX_PUSH: f64 = 0.45;
/// 「ジャンプ主体・すっきり」向けの設定。好みの5曲（44譜面）の中央値付近に合わせる
const CLEAN_BURSTS: [f64; 5] = [3.0, 6.0, 9.0, 13.0, 20.0];
const CLEAN_JUMPS: [f64; 5] = [1.0, 1.35, 2.15, 2.65, 3.0];
const CLEAN_STREAM_STEP: [f64; 5] = [0.18, 0.22, 0.28, 0.34, 0.42];
const CLEAN_SHORT: usize = 9;
const CLEAN_WIDE: f64 = 1.45;
const CLEAN_BIG_FROM: f64 = 2.2;
const CLEAN_BIG_STOP: f64 = 3.2;
const CLEAN_MAX_PUSH: f64 = 0.65;
/// すっきり設定で、直後が詰まった 1/4 拍以下のスライダーを円に直す長さの上限（拍）
const KICK_SLIDER_BEATS: f64 = 0.28;
/// スライダーの終わりから 1/4 拍前後で次に来るノーツが離れすぎているときの上限（直径が1）
const MAX_FAST_TAIL: f64 = 1.15;
/// これ以下（拍）の極端に短いスライダーは、すぐ離す必要があり遊びにくいので円にする
const MIN_SLIDER_BEATS: f64 = 0.18;
/// スライダーの最大速さ（px/秒）。これを超える速すぎるスライダーは形ごと縮めて緑線SVを下げる
pub const MAX_SLIDER_PX_S: f64 = 1150.0;
const MAX_SLIDER_W: f64 = 472.0;
const MAX_SLIDER_H: f64 = 344.0;
/// スライダー終了直後に 3 連打以上が来るのを避ける間隔（拍）
const SLIDER_TO_BURST_BEATS: f64 = 0.55;

pub fn slider_px_per_sec(o: &HitObject) -> f64 {
    let dur = (o.end() - o.time).max(1) as f64;
    o.length * o.slides.max(1) as f64 * 1000.0 / dur
}

/// 極端に遅い・長すぎる暴走スライダーか（低BPM曲の通常の遅いスライダーは除外）
pub fn is_slow_or_long_slider(bm: &Beatmap, o: &HitObject) -> bool {
    if o.kind != Kind::Slider {
        return false;
    }
    let dur = (o.end() - o.time).max(1);
    let px_s = slider_px_per_sec(o);
    let base_px_s = bm.slider_multiplier * 100.0 * 1000.0 / bm.red_at(o.time as f64).beat_length;
    dur > 3200 || (dur >= 1200 && (px_s < 230.0 || px_s < 0.48 * base_px_s))
}

/// 現実的でない高回数リピートのバズスライダーか
pub fn is_buzz_slider(o: &HitObject) -> bool {
    if o.kind != Kind::Slider || o.slides < 5 {
        return false;
    }
    let dur = (o.end() - o.time).max(1) as f64;
    dur / (o.slides as f64) < 110.0 || o.slides >= 8
}

#[derive(Clone, Copy)]
struct Profile {
    bursts: &'static [f64; 5],
    jumps: &'static [f64; 5],
    stream_step: &'static [f64; 5],
    short: usize,
    wide: f64,
    big_from: f64,
    big_stop: f64,
    max_push: f64,
    clean: bool,
}

impl Profile {
    const STANDARD: Self = Self {
        bursts: &BURSTS,
        jumps: &JUMPS,
        stream_step: &STREAM_STEP,
        short: SHORT,
        wide: WIDE,
        big_from: BIG_FROM,
        big_stop: BIG_STOP,
        max_push: MAX_PUSH,
        clean: false,
    };

    const CLEAN: Self = Self {
        bursts: &CLEAN_BURSTS,
        jumps: &CLEAN_JUMPS,
        stream_step: &CLEAN_STREAM_STEP,
        short: CLEAN_SHORT,
        wide: CLEAN_WIDE,
        big_from: CLEAN_BIG_FROM,
        big_stop: CLEAN_BIG_STOP,
        max_push: CLEAN_MAX_PUSH,
        clean: true,
    };

    fn of(clean: bool) -> Self {
        if clean { Self::CLEAN } else { Self::STANDARD }
    }
}
/// 短いスライダー同士が近いタイミングで重なるとき（頭どうしがこれ未満、直径が1）は、
/// 片方を円にして読みやすくする。
const SLIDER_OVERLAP: f64 = 0.5;
/// スライダーがこれ以上途切れずに続いたら、途中の短いものを円にして息継ぎを作る
const MAX_SLIDER_RUN: usize = 4;
/// 1/4 拍前後の隙間でスライダーがこれ以上立て続けに来たら、途中を円にする
const MAX_TIGHT_SLIDERS: usize = 2;
/// 動きの真ん中は、前後これだけの平均 (ms)
const AROUND: f64 = 1500.0;

type P = (f64, f64);

fn far(a: P, b: P) -> f64 {
    (a.0 - b.0).hypot(a.1 - b.1)
}

fn head(o: &HitObject) -> P {
    (o.x as f64, o.y as f64)
}

/// 離す所
fn tail(o: &HitObject) -> P {
    if o.kind == Kind::Slider && o.slides % 2 == 1 {
        return curve_path(o, 8.0).last().copied().unwrap_or(head(o));
    }
    head(o)
}

fn radius(bm: &Beatmap) -> f64 {
    54.4 - 4.48 * bm.cs
}

/// 次のノーツが 1/4 拍後に続くかどうか
fn runs_on(bm: &Beatmap, i: usize) -> bool {
    let o = &bm.objects;
    let Some(next) = o.get(i + 1) else { return false };
    let beats = (next.time - o[i].time) as f64 / bm.red_at(next.time as f64).beat_length;
    o[i].kind == Kind::Circle && next.kind != Kind::Spinner && (0.2..0.3).contains(&beats)
}

/// 連打の (最初, 最後) の番号
fn bursts(bm: &Beatmap) -> Vec<(usize, usize)> {
    let mut out = vec![];
    let mut i = 0;
    while i < bm.objects.len() {
        let n = (i..bm.objects.len()).take_while(|k| runs_on(bm, *k)).count();
        if n > 0 {
            out.push((i, i + n));
        }
        i += n.max(1);
    }
    out
}

/// 短い連打を、弱い音から 1/2 拍に直す。
fn thin(bm: &Beatmap, stars: f64, p: Profile, f: &Features) -> Beatmap {
    let per_minute = interp(stars, &STARS, p.bursts);
    let all = bursts(bm);
    let o = &bm.objects;
    let (Some(first), Some(last)) = (o.first(), o.last()) else { return bm.clone() };
    let minutes = (last.end() - first.time) as f64 / 60_000.0;
    let most = (per_minute * minutes).round() as usize;
    let sound = f.mix();
    let power = |ms: i32| {
        let at = (ms as f64 / 1000.0 * FPS).round() as usize;
        let near = at.saturating_sub(1).min(sound.len())..(at + 2).min(sound.len());
        sound[near].iter().fold(0f32, |m, v| m.max(*v)) as f64
    };
    // 1/2 拍の位置にない円
    let between = |i: usize| {
        let red = bm.red_at(o[i].time as f64);
        let half = (o[i].time as f64 - red.time) / red.beat_length * 2.0;
        o[i].kind == Kind::Circle && (half - half.round()).abs() > 0.3
    };
    // (弱さの順を決める値, 何番目の連打か)
    let mut weak = vec![];
    for (k, &(a, b)) in all.iter().enumerate() {
        let gone: Vec<usize> = (a..=b).filter(|i| between(*i)).collect();
        if b - a + 1 > p.short || gone.is_empty() || between(b) && o[b].kind != Kind::Circle {
            continue;
        }
        let beat = bm.red_at(o[a].time as f64).beat_length;
        let near = |g: f64| g / beat < if p.clean { 2.0 } else { 1.1 };
        let before = k > 0 && near((o[a].time - o[all[k - 1].1].time) as f64);
        let after = all.get(k + 1).is_some_and(|n| near((o[n.0].time - o[b].time) as f64));
        // 立て続けの連打や非サビの連打を優先して間引き、サビとのメリハリを保つ
        let weight = if p.clean { 1.0 } else { 0.5 };
        let crowd = 1.0 + weight * (before as u8 + after as u8) as f64;
        let in_kiai = bm.timing.iter().rfind(|t| t.time <= o[a].time as f64 + 1.0).is_some_and(|t| t.kiai);
        let kiai_keep = if in_kiai { 1.35 } else { 1.0 };
        weak.push((gone.iter().map(|i| power(o[*i].time)).fold(0.0, f64::max) * kiai_keep / crowd, k));
    }
    weak.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let mut gone = vec![false; o.len()];
    for &(_, k) in weak.iter().take(all.len().saturating_sub(most)) {
        (all[k].0..=all[k].1).filter(|i| between(*i)).for_each(|i| gone[i] = true);
    }

    let size = 2.0 * radius(bm);
    let jump = interp(stars, &STARS, p.jumps) * size;
    let mut out: Vec<HitObject> = vec![];
    let mut combo = false;
    for (i, was) in o.iter().enumerate() {
        combo |= was.new_combo;
        if gone[i] {
            continue;
        }
        let mut new = was.clone();
        new.new_combo = std::mem::take(&mut combo);
        // 間のノーツが抜けて、同じ所に2つ残ったら、先のほうをジャンプになる所へ動かす
        let n = (i + 1..o.len()).find(|k| !gone[*k]).filter(|n| *n > i + 1);
        if let Some(next) = n.map(|n| &o[n]).filter(|n| n.kind != Kind::Spinner)
            && new.kind == Kind::Circle
            && far(head(&new), head(next)) < 0.8 * size
        {
            (new.x, new.y) = aside(&out, head(next), jump, size);
        }
        out.push(new);
    }
    Beatmap { objects: out, ..bm.clone() }
}

/// next から jump だけ離れ、前のノーツからも同じくらい離れた所。
fn aside(before: &[HitObject], next: P, jump: f64, size: f64) -> (i32, i32) {
    let from = before.last().filter(|o| o.kind != Kind::Spinner).map(tail);
    let mut best = (f64::MAX, next);
    for k in 0..36 {
        let a = k as f64 * std::f64::consts::TAU / 36.0;
        let p = (next.0 + jump * a.cos(), next.1 + jump * a.sin());
        let inside = (p.0.clamp(20.0, WIDTH - 20.0), p.1.clamp(20.0, HEIGHT - 20.0));
        let mut cost = 3.0 * far(p, inside);
        cost += from.map_or(0.0, |f| (far(f, inside) - jump).abs());
        // 直前のノーツに半端に重ねない
        for o in before.iter().rev().take(3) {
            cost += (0.95 * size - far(head(o), inside)).max(0.0);
        }
        if cost < best.0 - 1e-9 {
            best = (cost, inside);
        }
    }
    (best.1.0.round() as i32, best.1.1.round() as i32)
}

/// 1/2 拍のジャンプの大きさの中央（ノーツの直径が 1）。数が少なくて決められなければ None
pub fn jump(bm: &Beatmap) -> Option<f64> {
    let mut all: Vec<f64> = bm
        .objects
        .windows(2)
        .filter(|w| w.iter().all(|o| o.kind != Kind::Spinner))
        .filter(|w| {
            let beats = (w[1].time - w[0].end()) as f64 / bm.red_at(w[1].time as f64).beat_length;
            (0.45..0.55).contains(&beats)
        })
        .map(|w| far(tail(&w[0]), head(&w[1])) / (2.0 * radius(bm)))
        .collect();
    all.sort_by(f64::total_cmp);
    (all.len() >= 8).then(|| all[all.len() / 2])
}

/// 次のノーツを、わざと同じ所に重ねてあるかどうか
fn stacked(bm: &Beatmap, i: usize) -> bool {
    let (o, Some(next)) = (&bm.objects[i], bm.objects.get(i + 1)) else { return false };
    let beats = (next.time - o.end()) as f64 / bm.red_at(next.time as f64).beat_length;
    o.kind != Kind::Spinner && next.kind != Kind::Spinner && beats < 1.1 && far(tail(o), head(next)) < 6.0
}

/// スライダーの終わりからすぐ次が来る（1/4 拍前後）かどうか。
/// 譜面を広げるときに引き離さないようにするための判定。
fn tight_after_slider(bm: &Beatmap, i: usize) -> bool {
    let o = &bm.objects;
    let Some(next) = o.get(i + 1) else { return false };
    let beat = bm.red_at(next.time as f64).beat_length;
    let gap = (next.time - o[i].end()) as f64 / beat;
    o[i].kind == Kind::Slider && next.kind != Kind::Spinner && (0.0..0.35).contains(&gap)
}

/// スライダー終わりからすぐ次に来るノーツが画面端へ大きく飛ぶのを抑える。
/// ★計算にはほとんど響かないのに、実際に遊ぶと ★+1 以上に難しく感じる原因になる。
/// 後ろに続く 1/4 拍のつながりも一緒に動かすことで、途中の間隔を引き裂かないようにする。
fn cap_fast_tail_jumps(bm: &mut Beatmap) {
    let size = 2.0 * radius(bm);
    for i in 0..bm.objects.len().saturating_sub(1) {
        if !tight_after_slider(bm, i) {
            continue;
        }
        let dt = (bm.objects[i + 1].time - bm.objects[i].end()) as f64;
        // 遅い曲では少しだけ広めを許し、1/8 拍前後ではさらに狭める
        let cap = (MAX_FAST_TAIL * (dt / 100.0).clamp(0.45, 1.35)) * size;
        let from = tail(&bm.objects[i]);
        let to = head(&bm.objects[i + 1]);
        let d = far(from, to);
        if d <= cap || d < 1e-6 {
            continue;
        }
        let target = (from.0 + (to.0 - from.0) * (cap / d), from.1 + (to.1 - from.1) * (cap / d));
        let (dx, dy) = ((target.0 - to.0).round() as i32, (target.1 - to.1).round() as i32);
        let mut end = i + 1;
        while end + 1 < bm.objects.len()
            && (runs_on(bm, end) || stacked(bm, end) || tight_after_slider(bm, end))
        {
            end += 1;
        }
        // つながったまとまり全体を、形を保ったまま画面内に収まる範囲で寄せる
        let (mut lo, mut hi) = ((f64::MAX, f64::MAX), (f64::MIN, f64::MIN));
        for p in bm.objects[i + 1..=end].iter().flat_map(|o| match o.kind {
            Kind::Slider => curve_path(o, 8.0),
            _ => vec![head(o)],
        }) {
            (lo, hi) = ((lo.0.min(p.0), lo.1.min(p.1)), (hi.0.max(p.0), hi.1.max(p.1)));
        }
        let dx = dx.clamp((-lo.0).min(0.0).ceil() as i32, (WIDTH - hi.0).max(0.0).floor() as i32);
        let dy = dy.clamp((-lo.1).min(0.0).ceil() as i32, (HEIGHT - hi.1).max(0.0).floor() as i32);
        for o in &mut bm.objects[i + 1..=end] {
            (o.x, o.y) = (o.x + dx, o.y + dy);
            o.points.iter_mut().for_each(|p| *p = (p.0 + dx, p.1 + dy));
        }
    }
}

/// 連打（1/4 拍・3連以上）の中で、左右に大きく折り返すジグザグ・不揃いな歩幅・半端な重なりをなめらかにする。
/// ★6.2 以上では元の広い連打を保ちつつ、急折れや半端な重なりだけを整える。
fn smooth_streams(bm: &mut Beatmap, stars: f64, p: Profile) {
    let high_std = !p.clean && stars >= 6.2;
    let size = 2.0 * radius(bm);
    let max_step = interp(stars, &STARS, p.stream_step) * size;
    let min_step = 0.20 * size;
    let all = bursts(bm);
    for (a, b) in all {
        if b - a + 1 < 3 {
            continue;
        }
        // 1. 急な折り返しを前後の中点へ寄せて、ジグザグを流れる曲線にする
        let min_cos = if high_std { 0.35 } else { 0.78 };
        for _ in 0..2 {
            let snap: Vec<P> = bm.objects[a..=b].iter().map(head).collect();
            for k in 1..snap.len() - 1 {
                let idx = a + k;
                if bm.objects[idx].kind != Kind::Circle {
                    continue;
                }
                let (prev, cur, next) = (snap[k - 1], snap[k], snap[k + 1]);
                let v1 = (cur.0 - prev.0, cur.1 - prev.1);
                let v2 = (next.0 - cur.0, next.1 - cur.1);
                let (n1, n2) = (v1.0.hypot(v1.1), v2.0.hypot(v2.1));
                if n1.max(n2) <= 0.25 * size || n1 < 1e-6 || n2 < 1e-6 {
                    continue;
                }
                let cos = (v1.0 * v2.0 + v1.1 * v2.1) / (n1 * n2);
                if cos < min_cos {
                    let mid = ((prev.0 + next.0) * 0.5, (prev.1 + next.1) * 0.5);
                    let x = (cur.0 * 0.35 + mid.0 * 0.65).round().clamp(20.0, WIDTH - 20.0) as i32;
                    let y = (cur.1 * 0.35 + mid.1 * 0.65).round().clamp(20.0, HEIGHT - 20.0) as i32;
                    (bm.objects[idx].x, bm.objects[idx].y) = (x, y);
                }
            }
        }
        // 2. 非スタック連打の歩幅のバラつきと、4px〜0.16d の半端な重なりを整える
        let mut non_stack: Vec<f64> = (a + 1..=b)
            .map(|idx| far(head(&bm.objects[idx - 1]), head(&bm.objects[idx])))
            .filter(|&d| d > 4.0)
            .collect();
        non_stack.sort_by(f64::total_cmp);
        let med_step = (!non_stack.is_empty()).then(|| {
            non_stack[non_stack.len() / 2].clamp(min_step, if high_std { 0.85 * size } else { max_step })
        });
        for idx in (a + 1)..=b {
            if bm.objects[idx].kind != Kind::Circle {
                continue;
            }
            let prev = head(&bm.objects[idx - 1]);
            let cur = head(&bm.objects[idx]);
            let d = far(prev, cur);
            if d <= 4.0 {
                continue;
            }
            let want = if d < 0.16 * size {
                min_step
            } else if !high_std && d > max_step {
                max_step
            } else if !high_std && let Some(m) = med_step {
                (d * 0.55 + m * 0.45).min(max_step)
            } else {
                d
            };
            if (want - d).abs() > 1.0 && d > 1e-6 {
                let k = want / d;
                let x = (prev.0 + (cur.0 - prev.0) * k).round().clamp(20.0, WIDTH - 20.0) as i32;
                let y = (prev.1 + (cur.1 - prev.1) * k).round().clamp(20.0, HEIGHT - 20.0) as i32;
                (bm.objects[idx].x, bm.objects[idx].y) = (x, y);
            }
        }
    }
}

/// 画面の端（外枠 16px 未満）に張り付いたノーツやスライダーを少し内側へ戻し、窮屈な端押しを減らす。
fn pull_off_walls(bm: &mut Beatmap) {
    const RIM: f64 = 16.0;
    for g in groups(bm) {
        let (mut lo, mut hi) = ((f64::MAX, f64::MAX), (f64::MIN, f64::MIN));
        for p in bm.objects[g.notes.clone()].iter().flat_map(|o| match o.kind {
            Kind::Slider => curve_path(o, 8.0),
            _ => vec![head(o)],
        }) {
            (lo, hi) = ((lo.0.min(p.0), lo.1.min(p.1)), (hi.0.max(p.0), hi.1.max(p.1)));
        }
        let span_x = hi.0 - lo.0;
        let span_y = hi.1 - lo.1;
        let dx = if lo.0 < RIM && hi.0 + (RIM - lo.0) <= WIDTH - RIM && span_x <= WIDTH - 2.0 * RIM {
            (RIM - lo.0).round() as i32
        } else if hi.0 > WIDTH - RIM && lo.0 - (hi.0 - (WIDTH - RIM)) >= RIM && span_x <= WIDTH - 2.0 * RIM {
            ((WIDTH - RIM) - hi.0).round() as i32
        } else {
            0
        };
        let dy = if lo.1 < RIM && hi.1 + (RIM - lo.1) <= HEIGHT - RIM && span_y <= HEIGHT - 2.0 * RIM {
            (RIM - lo.1).round() as i32
        } else if hi.1 > HEIGHT - RIM && lo.1 - (hi.1 - (HEIGHT - RIM)) >= RIM && span_y <= HEIGHT - 2.0 * RIM
        {
            ((HEIGHT - RIM) - hi.1).round() as i32
        } else {
            0
        };
        if dx != 0 || dy != 0 {
            for o in &mut bm.objects[g.notes] {
                (o.x, o.y) = (o.x + dx, o.y + dy);
                o.points.iter_mut().for_each(|p| *p = (p.0 + dx, p.1 + dy));
            }
        }
    }
}

/// スライダーを円に変える。コンボの頭や叩く音は残す。
fn to_circle(o: &HitObject) -> HitObject {
    HitObject {
        new_combo: o.new_combo,
        hitsound: o.edge_sounds.first().copied().unwrap_or(o.hitsound),
        sample: o.edge_samples.first().copied().unwrap_or(o.sample),
        volume: o.volume,
        ..HitObject::circle(o.time, o.x, o.y)
    }
}

/// 直後が詰まっている（1/4 拍以下の隙間）短いスライダーを円に直し、1/2 拍のすっきりした流れにする。
fn calm_kicksliders(bm: &mut Beatmap) {
    for i in 0..bm.objects.len().saturating_sub(1) {
        if !tight_after_slider(bm, i) {
            continue;
        }
        let beat = bm.red_at(bm.objects[i].time as f64).beat_length;
        if (bm.objects[i].end() - bm.objects[i].time) as f64 <= KICK_SLIDER_BEATS * beat {
            bm.objects[i] = to_circle(&bm.objects[i]);
        }
    }
}

fn set_sv_at(bm: &mut Beatmap, time: f64, sv: f64) {
    let beat_length = -100.0 / sv.clamp(0.1, 10.0);
    if let Some(p) = bm.timing.iter_mut().find(|p| !p.uninherited && (p.time - time).abs() <= 1.0) {
        p.beat_length = beat_length;
        return;
    }
    let inherit = bm.timing.iter().take_while(|p| p.time <= time + 1.0).last().cloned();
    let (meter, sample_set, volume, kiai) =
        inherit.map_or((4, 2, 60, false), |p| (p.meter, p.sample_set, p.volume, p.kiai));
    let tp = crate::osufile::TimingPoint {
        time,
        beat_length,
        meter,
        sample_set,
        volume,
        uninherited: false,
        kiai,
    };
    let idx = bm.timing.partition_point(|p| p.time < time || (p.time <= time + 1.0 && p.uninherited));
    bm.timing.insert(idx, tp);
}

fn slider_to_circles(bm: &Beatmap, o: &HitObject, next_time: Option<i32>) -> Vec<HitObject> {
    let dur = o.end() - o.time;
    if dur < 600 {
        let mut c = to_circle(o);
        crate::osufile::fit_inside(&mut c);
        return vec![c];
    }
    let beat = bm.red_at(o.time as f64).beat_length;
    let step = (beat / 2.0).max(120.0);
    let path = curve_path(o, 8.0);
    let limit = next_time.map_or(o.end(), |t| o.end().min(t - (step * 0.6) as i32));
    let mut out = Vec::new();
    let mut k = 0usize;
    loop {
        let t = o.time + (k as f64 * step).round() as i32;
        if k > 0 && t > limit {
            break;
        }
        let u = ((t - o.time) as f64 / dur.max(1) as f64).clamp(0.0, 1.0);
        let pos = if path.len() >= 2 && o.slides == 1 {
            let f = u * (path.len() - 1) as f64;
            let idx = (f.floor() as usize).min(path.len() - 2);
            let frac = f - idx as f64;
            (
                path[idx].0 + (path[idx + 1].0 - path[idx].0) * frac,
                path[idx].1 + (path[idx + 1].1 - path[idx].1) * frac,
            )
        } else if path.len() >= 2 {
            if k % 2 == 0 { path[0] } else { *path.last().unwrap() }
        } else {
            head(o)
        };
        let mut c = HitObject {
            new_combo: k == 0 && o.new_combo,
            hitsound: if k == 0 { o.edge_sounds.first().copied().unwrap_or(o.hitsound) } else { 0 },
            sample: if k == 0 { o.edge_samples.first().copied().unwrap_or(o.sample) } else { o.sample },
            volume: o.volume,
            ..HitObject::circle(
                t,
                pos.0.round().clamp(24.0, WIDTH - 24.0) as i32,
                pos.1.round().clamp(24.0, HEIGHT - 24.0) as i32,
            )
        };
        crate::osufile::fit_inside(&mut c);
        out.push(c);
        k += 1;
        if o.slides == 1 && dur < 900 && k >= 2 {
            break;
        }
    }
    out
}

/// 暴走した極端に遅い・長い・高リピートスライダーを拍刻みの円列に直し、
/// 速すぎる／画面に収まらないスライダーは緑線 SV と形を同じ比率で縮めて遊びやすくする。
/// (円化件数, 縮小件数) を返す。
pub fn calm_extreme_sliders(bm: &mut Beatmap) -> (usize, usize) {
    if bm.game() != crate::osufile::Mode::Std || !bm.has_red() {
        return (0, 0);
    }
    let first_red = bm.timing.iter().find(|p| p.uninherited).map_or(0.0, |p| p.time);
    let orig_objs = std::mem::take(&mut bm.objects);
    let sv_pairs: Vec<(f64, f64)> =
        orig_objs.iter().map(|o| (bm.sv_at(o.time as f64), bm.sv_at(o.end() as f64))).collect();
    let mut out = Vec::with_capacity(orig_objs.len());
    let (mut slowed, mut scaled) = (0usize, 0usize);

    for i in 0..orig_objs.len() {
        let mut o = orig_objs[i].clone();
        if o.kind != Kind::Slider {
            out.push(o);
            continue;
        }
        let next_t = orig_objs.get(i + 1).map(|n| n.time);
        if is_slow_or_long_slider(bm, &o) || is_buzz_slider(&o) {
            out.extend(slider_to_circles(bm, &o, next_t));
            slowed += 1;
            continue;
        }
        let px_s = slider_px_per_sec(&o);
        let pts = curve_path(&o, 8.0);
        let (mut lo_x, mut hi_x, mut lo_y, mut hi_y) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
        for &(px, py) in &pts {
            lo_x = lo_x.min(px);
            hi_x = hi_x.max(px);
            lo_y = lo_y.min(py);
            hi_y = hi_y.max(py);
        }
        let (w, h) = ((hi_x - lo_x).max(0.0), (hi_y - lo_y).max(0.0));
        let mut factor = 1.0f64;
        if px_s > MAX_SLIDER_PX_S {
            factor = factor.min(MAX_SLIDER_PX_S / px_s);
        }
        if w > MAX_SLIDER_W {
            factor = factor.min(MAX_SLIDER_W / w);
        }
        if h > MAX_SLIDER_H {
            factor = factor.min(MAX_SLIDER_H / h);
        }
        if factor >= 0.99 {
            out.push(o);
            continue;
        }
        let (orig_sv, restore_sv) = sv_pairs[i];
        let o_time = o.time as f64;
        let o_end = o.end_time as f64;
        if o_time + 1.0 < first_red || orig_sv * factor < 0.1 {
            out.extend(slider_to_circles(bm, &o, next_t));
            slowed += 1;
            continue;
        }
        let new_sv = (orig_sv * factor).clamp(0.1, 10.0);
        let k = new_sv / orig_sv;
        let (hx, hy) = (o.x as f64, o.y as f64);
        o.length *= k;
        for p in &mut o.points {
            p.0 = (hx + (p.0 as f64 - hx) * k).round() as i32;
            p.1 = (hy + (p.1 as f64 - hy) * k).round() as i32;
        }
        if o.points.iter().all(|p| *p == (o.x, o.y)) {
            out.extend(slider_to_circles(bm, &o, next_t));
            slowed += 1;
            continue;
        }
        crate::osufile::fit_inside(&mut o);
        let has_tp_at_end = bm.timing.iter().any(|p| p.time > o_time + 1.0 && p.time <= o_end + 2.0);
        set_sv_at(bm, o_time, new_sv);
        if !has_tp_at_end {
            set_sv_at(bm, o_end + 1.0, restore_sv);
        }
        o.end_time = (o.time as f64 + bm.slider_duration(&o)).round() as i32;
        out.push(o);
        scaled += 1;
    }
    bm.objects = out;
    (slowed, scaled)
}

/// 短いスライダー（約1.25拍以下）は単発の円に、長いスライダーは拍刻みの円列に置き換えて長い空白を作らない。
fn replace_slider_indices(bm: &mut Beatmap, idxs: &[usize]) {
    if idxs.is_empty() {
        return;
    }
    let mut replace = vec![false; bm.objects.len()];
    for &i in idxs {
        if i < replace.len() {
            replace[i] = true;
        }
    }
    let orig = std::mem::take(&mut bm.objects);
    let mut out = Vec::with_capacity(orig.len());
    for (i, o) in orig.iter().enumerate() {
        if !replace[i] || o.kind != Kind::Slider {
            out.push(o.clone());
            continue;
        }
        let beat = bm.red_at(o.time as f64).beat_length;
        if (o.end() - o.time) as f64 <= 1.25 * beat {
            out.push(to_circle(o));
        } else {
            let next_t = orig.get(i + 1).map(|n| n.time);
            out.extend(slider_to_circles(bm, o, next_t));
        }
    }
    bm.objects = out;
}

/// 同じ所に重なりがちなスライダーや、延々と途切れず続くスライダーの一部を円にして読みやすくする。
/// ところどころの 2〜4 連続のスライダーはそのまま残す。
fn calm_sliders(bm: &mut Beatmap) {
    let size = 2.0 * radius(bm);
    // 0. 1/8 拍などの極端に短いスライダーは、すぐ離す必要があり遊びにくいので円にする
    let short: Vec<usize> = (0..bm.objects.len())
        .filter(|&i| {
            bm.objects[i].kind == Kind::Slider
                && (bm.objects[i].end() - bm.objects[i].time) as f64
                    <= MIN_SLIDER_BEATS * bm.red_at(bm.objects[i].time as f64).beat_length
        })
        .collect();
    replace_slider_indices(bm, &short);
    // 1. 近い時間で頭どうしがほぼ重なるスライダーは、後ろのほうを円にする
    let mut overlap = Vec::new();
    for i in 0..bm.objects.len().saturating_sub(1) {
        if bm.objects[i].kind != Kind::Slider || bm.objects[i + 1].kind != Kind::Slider {
            continue;
        }
        let beat = bm.red_at(bm.objects[i + 1].time as f64).beat_length;
        let gap = (bm.objects[i + 1].time - bm.objects[i].end()) as f64 / beat;
        if gap <= 0.6 && far(head(&bm.objects[i]), head(&bm.objects[i + 1])) < SLIDER_OVERLAP * size {
            overlap.push(i + 1);
        }
    }
    replace_slider_indices(bm, &overlap);
    // 2. 隙間の狭いスライダー (<= 0.35 拍) が 3 個以上続くときは、間の短いものを円にする
    let mut tight_picks = Vec::new();
    let mut i = 0;
    while i < bm.objects.len() {
        if bm.objects[i].kind != Kind::Slider {
            i += 1;
            continue;
        }
        let mut end = i;
        while end + 1 < bm.objects.len()
            && bm.objects[end + 1].kind == Kind::Slider
            && tight_after_slider(bm, end)
        {
            end += 1;
        }
        if end - i + 1 > MAX_TIGHT_SLIDERS {
            let mut k = i + MAX_TIGHT_SLIDERS;
            while k <= end {
                let dur = |idx: usize| bm.objects[idx].end() - bm.objects[idx].time;
                // できるだけ短いスライダーを円に替える
                let pick = (k.saturating_sub(1)..=k).min_by_key(|&idx| dur(idx)).unwrap_or(k);
                tight_picks.push(pick);
                k = pick + MAX_TIGHT_SLIDERS + 1;
            }
        }
        i = end + 1;
    }
    replace_slider_indices(bm, &tight_picks);
    // 3. スライダーが 5 個以上ずっと続くときは、途中の短いものを円にして区切りを作る
    let mut run_picks = Vec::new();
    let mut i = 0;
    while i < bm.objects.len() {
        if bm.objects[i].kind != Kind::Slider {
            i += 1;
            continue;
        }
        let mut end = i;
        while end + 1 < bm.objects.len() && bm.objects[end + 1].kind == Kind::Slider {
            let beat = bm.red_at(bm.objects[end + 1].time as f64).beat_length;
            if (bm.objects[end + 1].time - bm.objects[end].end()) as f64 / beat > 1.2 {
                break;
            }
            end += 1;
        }
        if end - i + 1 > MAX_SLIDER_RUN {
            let mut start = i;
            while end - start + 1 > MAX_SLIDER_RUN {
                let lo = start + 2;
                let hi = (start + MAX_SLIDER_RUN).min(end);
                let dur = |idx: usize| bm.objects[idx].end() - bm.objects[idx].time;
                let pick = (lo..=hi).min_by_key(|&idx| dur(idx)).unwrap_or(hi);
                run_picks.push(pick);
                start = pick + 1;
            }
        }
        i = end + 1;
    }
    replace_slider_indices(bm, &run_picks);
    // 4. スライダー終了直後に 3 連打以上が来るものは、スライダーを円に直して入りやすくする
    calm_slider_into_burst(bm);
    // 5. スライダー終点から 1/8 拍前後（<= 0.18拍）で大きく飛ぶものは、スライダーを円に直して無理をなくす
    calm_tight_tail_sliders(bm);
}

fn polyline_len(pts: &[P]) -> f64 {
    pts.windows(2).map(|w| far(w[0], w[1])).sum()
}

/// スライダーの形が極端に歪んでいる（急折れ・自己交差・極端な蛇行やとぐろ）かどうか。
pub fn is_weird_slider(o: &HitObject) -> bool {
    if o.kind != Kind::Slider || o.points.is_empty() {
        return false;
    }
    if o.curve == 'L' && o.points.len() >= 2 {
        let mut raw = Vec::with_capacity(o.points.len() + 1);
        raw.push(head(o));
        raw.extend(o.points.iter().map(|&(x, y)| (x as f64, y as f64)));
        for w in raw.windows(3) {
            let (v1, v2) = ((w[1].0 - w[0].0, w[1].1 - w[0].1), (w[2].0 - w[1].0, w[2].1 - w[1].1));
            let (n1, n2) = (v1.0.hypot(v1.1), v2.0.hypot(v2.1));
            if n1 >= 8.0 && n2 >= 8.0 && (v1.0 * v2.0 + v1.1 * v2.1) / (n1 * n2) < 0.17 {
                return true;
            }
        }
    }
    let pts = curve_path(o, 12.0);
    if pts.len() < 3 {
        return false;
    }
    let chord = far(pts[0], *pts.last().unwrap());
    if o.length >= 65.0 && chord < o.length * 0.36 {
        return true;
    }
    let mut dirs = Vec::with_capacity(pts.len() - 1);
    let mut arc = vec![0.0; pts.len()];
    for (k, w) in pts.windows(2).enumerate() {
        let d = far(w[0], w[1]);
        arc[k + 1] = arc[k] + d;
        if d >= 1.0 {
            dirs.push(((w[1].0 - w[0].0) / d, (w[1].1 - w[0].1) / d));
        }
    }
    if dirs.len() < 2 {
        return false;
    }
    let (mut total_deg, mut max_step_deg, mut net_deg, mut sign_flips, mut prev_sign) =
        (0.0f64, 0.0f64, 0.0f64, 0usize, 0i8);
    for w in dirs.windows(2) {
        let dot = (w[0].0 * w[1].0 + w[0].1 * w[1].1).clamp(-1.0, 1.0);
        let cross = w[0].0 * w[1].1 - w[0].1 * w[1].0;
        let ang = cross.atan2(dot).to_degrees();
        let abs_ang = ang.abs();
        total_deg += abs_ang;
        net_deg += ang;
        max_step_deg = max_step_deg.max(abs_ang);
        if abs_ang >= 8.0 {
            let s = if ang > 0.0 { 1 } else { -1 };
            if prev_sign != 0 && s != prev_sign {
                sign_flips += 1;
            }
            prev_sign = s;
        }
    }
    let mut max_win_deg = max_step_deg;
    for k in 0..dirs.len().saturating_sub(2) {
        let dot = (dirs[k].0 * dirs[k + 2].0 + dirs[k].1 * dirs[k + 2].1).clamp(-1.0, 1.0);
        let cross = dirs[k].0 * dirs[k + 2].1 - dirs[k].1 * dirs[k + 2].0;
        max_win_deg = max_win_deg.max(cross.atan2(dot).to_degrees().abs());
    }
    if max_step_deg > 72.0 || max_win_deg > 105.0 {
        return true;
    }
    if total_deg > 300.0 || (sign_flips >= 2 && total_deg > 210.0 && total_deg - net_deg.abs() > 80.0) {
        return true;
    }
    for i in 0..pts.len() {
        for j in (i + 3)..pts.len() {
            if arc[j] - arc[i] >= 45.0 && far(pts[i], pts[j]) < 18.0 {
                return true;
            }
        }
    }
    false
}

/// 歪な形をした osu! スライダーの位置を返す。
pub fn weird_slider_indices(bm: &Beatmap) -> Vec<usize> {
    if bm.game() != crate::osufile::Mode::Std {
        return vec![];
    }
    bm.objects.iter().enumerate().filter(|(_, o)| is_weird_slider(o)).map(|(i, _)| i).collect()
}

fn reshape_weird_slider(o: &HitObject, next_head: Option<P>) -> Option<HitObject> {
    let in_box = |p: P| (8.0..=WIDTH - 8.0).contains(&p.0) && (8.0..=HEIGHT - 8.0).contains(&p.1);
    let inside_curve = |cand: &HitObject| {
        curve_path(cand, 12.0)
            .into_iter()
            .all(|p| (2.0..=WIDTH - 2.0).contains(&p.0) && (2.0..=HEIGHT - 2.0).contains(&p.1))
    };
    let try_bezier = |p0: P, p1: P, side: f64| -> Option<HitObject> {
        let d = far(p0, p1);
        let seg = o.length;
        if d < 1.0 || !in_box(p0) {
            return None;
        }
        if seg <= d + 2.0 {
            let ex = (p0.0 + (p1.0 - p0.0) * (seg / d)).round();
            let ey = (p0.1 + (p1.1 - p0.1) * (seg / d)).round();
            if !in_box((ex, ey)) {
                return None;
            }
            let cand = HitObject {
                x: p0.0.round() as i32,
                y: p0.1.round() as i32,
                curve: 'L',
                points: vec![(ex as i32, ey as i32)],
                ..o.clone()
            };
            return (!is_weird_slider(&cand) && inside_curve(&cand)).then_some(cand);
        }
        if d < (0.42 * seg).max(16.0) {
            return None;
        }
        let n = (-(p1.1 - p0.1) / d * side, (p1.0 - p0.0) / d * side);
        let mid = ((p0.0 + p1.0) * 0.5, (p0.1 + p1.1) * 0.5);
        let (mut lo, mut hi) = (0.0, 1.5 * seg);
        for _ in 0..22 {
            let m = 0.5 * (lo + hi);
            let c = (mid.0 + m * n.0, mid.1 + m * n.1);
            let len = polyline_len(&control_path('B', &[p0, c, p1]));
            if len < seg {
                lo = m;
            } else {
                hi = m;
            }
        }
        let h = 0.5 * (lo + hi);
        let ctrl = ((mid.0 + h * n.0).round(), (mid.1 + h * n.1).round());
        let p0r = (p0.0.round(), p0.1.round());
        let p1r = (p1.0.round(), p1.1.round());
        if !in_box(ctrl) || !in_box(p1r) {
            return None;
        }
        let cand = HitObject {
            x: p0r.0 as i32,
            y: p0r.1 as i32,
            curve: 'B',
            points: vec![(ctrl.0 as i32, ctrl.1 as i32), (p1r.0 as i32, p1r.1 as i32)],
            ..o.clone()
        };
        (!is_weird_slider(&cand) && inside_curve(&cand)).then_some(cand)
    };

    let p0 = (o.x as f64, o.y as f64);
    let p0_in = (p0.0.clamp(16.0, WIDTH - 16.0), p0.1.clamp(16.0, HEIGHT - 16.0));
    let vis_p1 = curve_path(o, 8.0).last().copied().unwrap_or(p0);
    let center = (WIDTH * 0.5, HEIGHT * 0.5);
    let prefer_side = |a: P, b: P| -> [f64; 2] {
        let d = far(a, b).max(1.0);
        let mid = ((a.0 + b.0) * 0.5, (a.1 + b.1) * 0.5);
        let n = (-(b.1 - a.1) / d, (b.0 - a.0) / d);
        if let Some(nh) = next_head.filter(|&p| o.slides % 2 == 1 && far(b, p) >= 12.0) {
            // 次のノーツ方向へ向かってカーブが抜ける側を優先しつつ、極端に壁寄りなら内側を選ぶ
            let dir_to_next = (nh.0 - b.0, nh.1 - b.1);
            let side_to_next = dir_to_next.0 * n.0 + dir_to_next.1 * n.1;
            let mid_in = (center.0 - mid.0) * n.0 + (center.1 - mid.1) * n.1;
            if side_to_next * mid_in >= 0.0 {
                return if side_to_next >= 0.0 { [1.0, -1.0] } else { [-1.0, 1.0] };
            }
        }
        if (center.0 - mid.0) * n.0 + (center.1 - mid.1) * n.1 >= 0.0 { [1.0, -1.0] } else { [-1.0, 1.0] }
    };

    // 1. 元の始点・終点をなるべく保ったまま滑らかな 3 点ベジェ／直線へ整形
    for s in prefer_side(p0_in, vis_p1) {
        if let Some(c) = try_bezier(p0_in, vis_p1, s) {
            return Some(c);
        }
    }

    // 2. 折り返しすぎて終点が近すぎる・壁に当たる場合は、自然な向きに滑らかなカーブを作り直す
    let mut base_dirs = Vec::new();
    if let Some(nh) = next_head.filter(|&p| o.slides % 2 == 1 && far(p0_in, p) >= 12.0) {
        let d = far(p0_in, nh);
        base_dirs.push(((nh.0 - p0_in.0) / d, (nh.1 - p0_in.1) / d));
    }
    if far(p0_in, vis_p1) >= 12.0 {
        let d = far(p0_in, vis_p1);
        base_dirs.push(((vis_p1.0 - p0_in.0) / d, (vis_p1.1 - p0_in.1) / d));
    }
    let to_mid = far(p0_in, center).max(1.0);
    base_dirs.push(((center.0 - p0_in.0) / to_mid, (center.1 - p0_in.1) / to_mid));

    for ratio in [0.80, 0.96, 0.65] {
        let dist_t = (o.length * ratio).clamp(16.0, o.length);
        for &(bx, by) in &base_dirs {
            for deg in [0.0f64, 40.0, -40.0, 85.0, -85.0, 130.0, -130.0, 180.0] {
                let (sn, cs) = deg.to_radians().sin_cos();
                let dir = (bx * cs - by * sn, bx * sn + by * cs);
                let p1 = (p0_in.0 + dir.0 * dist_t, p0_in.1 + dir.1 * dist_t);
                for s in prefer_side(p0_in, p1) {
                    if let Some(c) = try_bezier(p0_in, p1, s) {
                        return Some(c);
                    }
                }
            }
        }
    }
    None
}

/// 歪な形のスライダーを滑らかなベジェ／直線、または円列に直し、補正件数を返す。
pub fn calm_weird_sliders(bm: &mut Beatmap) -> usize {
    if bm.game() != crate::osufile::Mode::Std || !bm.has_red() {
        return 0;
    }
    let idxs = weird_slider_indices(bm);
    if idxs.is_empty() {
        return 0;
    }
    let mut is_weird = vec![false; bm.objects.len()];
    for &i in &idxs {
        is_weird[i] = true;
    }
    let orig = std::mem::take(&mut bm.objects);
    let mut out = Vec::with_capacity(orig.len());
    for (i, o) in orig.iter().enumerate() {
        if !is_weird[i] {
            out.push(o.clone());
            continue;
        }
        let next = orig.get(i + 1);
        let next_head = next.map(head);
        if let Some(clean) = reshape_weird_slider(o, next_head) {
            out.push(clean);
        } else {
            out.extend(slider_to_circles(bm, o, next.map(|n| n.time)));
        }
    }
    bm.objects = out;
    idxs.len()
}

fn fast_move_cap(bm: &Beatmap, prev: &HitObject, cur: &HitObject, stars: f64) -> Option<f64> {
    if prev.kind == Kind::Spinner || cur.kind == Kind::Spinner || !bm.has_red() {
        return None;
    }
    let dt = (cur.time - prev.end()).max(1) as f64;
    let beats = dt / bm.red_at(cur.time as f64).beat_length;
    if beats > 0.35 {
        return None;
    }
    let size = 2.0 * radius(bm);
    let max_d = interp(stars, &[2.5, 4.0, 5.5, 6.5, 7.5], &[0.45, 0.65, 0.90, 1.10, 1.30])
        * (dt / 100.0).clamp(0.45, 1.25);
    Some(max_d * size)
}

/// ★に対して急すぎる 1/3〜1/4 拍以下の高速度移動の後のノーツ位置を返す。
pub fn sudden_fast_move_indices(bm: &Beatmap, stars: f64) -> Vec<usize> {
    if bm.game() != crate::osufile::Mode::Std {
        return vec![];
    }
    let mut out = Vec::new();
    for i in 1..bm.objects.len() {
        let Some(cap) = fast_move_cap(bm, &bm.objects[i - 1], &bm.objects[i], stars) else {
            continue;
        };
        if far(tail(&bm.objects[i - 1]), head(&bm.objects[i])) > cap * 1.08 {
            out.push(i);
        }
    }
    out
}

/// 急に押しにくい高速移動を、後ろの連なりの間隔をなるべく保ちつつ上限以内へ寄せる。
pub fn calm_sudden_fast_moves(bm: &mut Beatmap, stars: f64) -> usize {
    if bm.game() != crate::osufile::Mode::Std {
        return 0;
    }
    let mut fixed = 0usize;
    for i in 1..bm.objects.len() {
        let Some(cap) = fast_move_cap(bm, &bm.objects[i - 1], &bm.objects[i], stars) else {
            continue;
        };
        let from = tail(&bm.objects[i - 1]);
        let to = head(&bm.objects[i]);
        let d = far(from, to);
        if d <= cap * 1.04 || d < 1e-6 {
            continue;
        }
        let target = (from.0 + (to.0 - from.0) * (cap / d), from.1 + (to.1 - from.1) * (cap / d));
        let (dx, dy) = ((target.0 - to.0).round() as i32, (target.1 - to.1).round() as i32);

        let mut end = i;
        while end + 1 < bm.objects.len() && end - i < 16 {
            let next = &bm.objects[end + 1];
            if next.kind == Kind::Spinner {
                break;
            }
            let beats =
                (next.time - bm.objects[end].end()).max(1) as f64 / bm.red_at(next.time as f64).beat_length;
            if beats > 0.35 {
                break;
            }
            end += 1;
        }
        let (mut lo, mut hi) = ((f64::MAX, f64::MAX), (f64::MIN, f64::MIN));
        for p in bm.objects[i..=end].iter().flat_map(|o| match o.kind {
            Kind::Slider => curve_path(o, 8.0),
            _ => vec![head(o)],
        }) {
            (lo, hi) = ((lo.0.min(p.0), lo.1.min(p.1)), (hi.0.max(p.0), hi.1.max(p.1)));
        }
        let cdx = dx.clamp((-lo.0).min(0.0).ceil() as i32, (WIDTH - hi.0).max(0.0).floor() as i32);
        let cdy = dy.clamp((-lo.1).min(0.0).ceil() as i32, (HEIGHT - hi.1).max(0.0).floor() as i32);
        let moved_to = (to.0 + cdx as f64, to.1 + cdy as f64);
        if far(from, moved_to) <= cap * 1.06 {
            for o in &mut bm.objects[i..=end] {
                (o.x, o.y) = (o.x + cdx, o.y + cdy);
                o.points.iter_mut().for_each(|p| *p = (p.0 + cdx, p.1 + cdy));
            }
        } else {
            let nx = target.0.round().clamp(16.0, WIDTH - 16.0) as i32;
            let ny = target.1.round().clamp(16.0, HEIGHT - 16.0) as i32;
            let (sdx, sdy) = (nx - bm.objects[i].x, ny - bm.objects[i].y);
            bm.objects[i].x = nx;
            bm.objects[i].y = ny;
            bm.objects[i].points.iter_mut().for_each(|p| *p = (p.0 + sdx, p.1 + sdy));
            fit_inside(&mut bm.objects[i]);
            if bm.objects[i].kind == Kind::Slider && far(from, head(&bm.objects[i])) > cap * 1.06 {
                let o = &mut bm.objects[i];
                let (dx2, dy2) = (nx - o.x, ny - o.y);
                o.x = nx;
                o.y = ny;
                for pt in &mut o.points {
                    let (rx, ry) = (pt.0 + dx2, pt.1 + dy2);
                    pt.0 = if rx < 0 || rx > WIDTH as i32 { 2 * nx - rx } else { rx };
                    pt.1 = if ry < 0 || ry > HEIGHT as i32 { 2 * ny - ry } else { ry };
                }
                fit_inside(o);
            }
        }
        fixed += 1;
    }
    fixed
}

/// スライダー終点から 1/8 拍前後（<= 0.18拍）で次ノーツが遠く（> 0.75 * size）へ飛ぶ位置を返す。
pub fn tight_tail_teleport_indices(bm: &Beatmap) -> Vec<usize> {
    if bm.game() != crate::osufile::Mode::Std || !bm.has_red() {
        return vec![];
    }
    let size = 2.0 * radius(bm);
    let mut out = Vec::new();
    for i in 0..bm.objects.len().saturating_sub(1) {
        let (o, next) = (&bm.objects[i], &bm.objects[i + 1]);
        if o.kind != Kind::Slider || next.kind == Kind::Spinner {
            continue;
        }
        let beat = bm.red_at(next.time as f64).beat_length;
        let gap = (next.time - o.end()) as f64 / beat;
        if gap <= 0.18 && far(tail(o), head(next)) > 0.75 * size {
            out.push(i);
        }
    }
    out
}

/// 1/8 拍直後に遠くへ飛ぶスライダーを円に直し、変換件数を返す。
pub fn calm_tight_tail_sliders(bm: &mut Beatmap) -> usize {
    let idxs = tight_tail_teleport_indices(bm);
    let n = idxs.len();
    replace_slider_indices(bm, &idxs);
    n
}

/// スライダー終了直後（<= 0.55拍）に 3 連打以上が来るノーツ位置を返す。
pub fn slider_into_burst_indices(bm: &Beatmap) -> Vec<usize> {
    if bm.game() != crate::osufile::Mode::Std || !bm.has_red() {
        return vec![];
    }
    let mut out = Vec::new();
    for i in 0..bm.objects.len().saturating_sub(3) {
        if bm.objects[i].kind != Kind::Slider {
            continue;
        }
        let beat = bm.red_at(bm.objects[i + 1].time as f64).beat_length;
        let gap = (bm.objects[i + 1].time - bm.objects[i].end()) as f64 / beat;
        if gap <= SLIDER_TO_BURST_BEATS && runs_on(bm, i + 1) && runs_on(bm, i + 2) {
            out.push(i);
        }
    }
    out
}

/// スライダー終了直後の 3 連打入口を円に直し、変換件数を返す。
pub fn calm_slider_into_burst(bm: &mut Beatmap) -> usize {
    let idxs = slider_into_burst_indices(bm);
    let n = idxs.len();
    replace_slider_indices(bm, &idxs);
    n
}

/// 一緒に動かすノーツのまとまり。連打と、重ねてあるノーツは形を変えない。
struct Group {
    notes: std::ops::Range<usize>,
    time: f64,
    at: P,
    /// 動かしてよい範囲
    low: P,
    high: P,
}

fn groups(bm: &Beatmap) -> Vec<Group> {
    let o = &bm.objects;
    let mut out = vec![];
    let mut i = 0;
    while i < o.len() {
        let n = (i..o.len())
            .take_while(|k| runs_on(bm, *k) || stacked(bm, *k) || tight_after_slider(bm, *k))
            .count()
            + 1;
        let notes = i..i + n;
        i += n;
        if o[notes.start].kind == Kind::Spinner {
            continue;
        }
        let at = o[notes.clone()].iter().map(head).fold((0.0, 0.0), |m, p| (m.0 + p.0, m.1 + p.1));
        let (mut lo, mut hi) = ((f64::MAX, f64::MAX), (f64::MIN, f64::MIN));
        for p in o[notes.clone()].iter().flat_map(|o| match o.kind {
            Kind::Slider => curve_path(o, 8.0),
            _ => vec![head(o)],
        }) {
            (lo, hi) = ((lo.0.min(p.0), lo.1.min(p.1)), (hi.0.max(p.0), hi.1.max(p.1)));
        }
        const EDGE_PAD: f64 = 18.0;
        out.push(Group {
            time: o[notes.start].time as f64,
            at: (at.0 / n as f64, at.1 / n as f64),
            // 端へ広げるときも 18px 以上の余白を残し、すでにはみ出しているものはそれ以上出さない
            low: ((EDGE_PAD - lo.0).min(0.0).ceil(), (EDGE_PAD - lo.1).min(0.0).ceil()),
            high: ((WIDTH - EDGE_PAD - hi.0).max(0.0).floor(), (HEIGHT - EDGE_PAD - hi.1).max(0.0).floor()),
            notes,
        });
    }
    out
}

/// まとまりどうしの間を share 倍にする。大きな流れと、すでに大きいジャンプは保ち、
/// 小さすぎる所を中心にバランスよく整え、サビ (kiai) は人気良譜面の中央値 (1.23倍) になるようメリハリをつける。
fn spread(bm: &Beatmap, groups: &[Group], share: f64, p: Profile) -> Beatmap {
    const WANT_KIAI_RATIO: f64 = 1.26;
    let size = 2.0 * radius(bm);
    let is_kiai = |t: f64| bm.timing.iter().rfind(|tp| tp.time <= t + 1.0).is_some_and(|tp| tp.kiai);
    let median = |mut v: Vec<f64>| -> Option<f64> {
        v.sort_by(f64::total_cmp);
        (v.len() >= 6).then(|| v[v.len() / 2])
    };
    let (mut kj, mut cj) = (Vec::new(), Vec::new());
    for w in bm.objects.windows(2) {
        if w.iter().any(|o| o.kind == Kind::Spinner) {
            continue;
        }
        let beats = (w[1].time - w[0].end()) as f64 / bm.red_at(w[1].time as f64).beat_length;
        if !(0.43..=0.57).contains(&beats) {
            continue;
        }
        let d = far(tail(&w[0]), head(&w[1])) / size.max(1.0);
        if is_kiai(w[1].time as f64) { kj.push(d) } else { cj.push(d) }
    }
    let (contrast, kiai_mult, calm_mult) = match (median(kj), median(cj)) {
        (Some(k), Some(c)) if c > 0.1 && k > 0.1 => {
            let boost = (WANT_KIAI_RATIO / (k / c)).clamp(0.95, 1.65);
            (true, boost.sqrt().clamp(0.98, 1.26), (1.0 / boost.sqrt()).clamp(0.76, 1.02))
        }
        _ => {
            let has_k = groups.iter().any(|g| is_kiai(g.time));
            let has_c = groups.iter().any(|g| !is_kiai(g.time));
            if has_k && has_c { (true, 1.15, 0.85) } else { (false, 1.0, 1.0) }
        }
    };
    let mut objects = bm.objects.clone();
    for g in groups {
        let g_share = if contrast {
            let mult = if is_kiai(g.time) { kiai_mult } else { calm_mult };
            (share * mult).clamp(NARROW, p.wide + 0.25)
        } else {
            share
        };
        let near = groups.partition_point(|x| x.time <= g.time - AROUND)
            ..groups.partition_point(|x| x.time < g.time + AROUND);
        let (mut sum, mut all) = ((0.0, 0.0), 0.0);
        for x in &groups[near] {
            let w = 1.0 - (x.time - g.time).abs() / AROUND;
            (sum, all) = ((sum.0 + w * x.at.0, sum.1 + w * x.at.1), all + w);
        }
        let mid = (sum.0 / all, sum.1 / all);
        let off = (g.at.0 - mid.0, g.at.1 - mid.1);
        let far_d = off.0.hypot(off.1) / size.max(1.0);
        // 広げるときだけ、すでに大きい所は抑える。狭めるときは全体に同じだけ効かせる。
        let amount = if g_share > 1.0 {
            let keep = ((p.big_stop - far_d) / (p.big_stop - p.big_from)).clamp(0.0, 1.0);
            1.0 + (g_share - 1.0) * keep
        } else {
            g_share
        };
        let push = (amount - 1.0) * far_d;
        let scale = if push.abs() > p.max_push { p.max_push / push.abs() } else { 1.0 };
        let by = |d: f64, lo: f64, hi: f64| ((amount - 1.0) * d * scale).round().clamp(lo, hi) as i32;
        let (dx, dy) = (by(off.0, g.low.0, g.high.0), by(off.1, g.low.1, g.high.1));
        for o in &mut objects[g.notes.clone()] {
            (o.x, o.y) = (o.x + dx, o.y + dy);
            o.points.iter_mut().for_each(|p| *p = (p.0 + dx, p.1 + dy));
        }
    }
    Beatmap { objects, ..bm.clone() }
}

/// 幅の倍率をどこからどこまで試すか
fn limits(bm: &Beatmap, stars: f64, p: Profile) -> (f64, f64) {
    let Some(now) = jump(bm) else { return (0.9, 1.15) };
    let human = interp(stars, &STARS, p.jumps) / now.max(0.01);
    let low = (SMALL * human).clamp(NARROW, 1.0);
    (low, (LARGE * human).clamp(1.0, p.wide))
}

/// 打ちやすく整え、★を狙いに近づける。整えた譜面とその★を返す。
pub fn smooth(bm: &Beatmap, stars: f64, f: &Features, clean: bool) -> Result<(Beatmap, f64)> {
    let p = Profile::of(clean);
    // 元の★が目標より低いとき、目標に合わせて連打やジャンプを過大に残さない
    let ref_stars = check::stars(bm)?.min(stars);
    let mut base = bm.clone();
    if p.clean {
        calm_kicksliders(&mut base);
    }
    let mut bm = thin(&base, ref_stars, p, f);
    calm_extreme_sliders(&mut bm);
    calm_weird_sliders(&mut bm);
    calm_sliders(&mut bm);
    cap_fast_tail_jumps(&mut bm);
    smooth_streams(&mut bm, ref_stars, p);
    pull_off_walls(&mut bm);
    calm_sudden_fast_moves(&mut bm, ref_stars);
    let groups = groups(&bm);
    let (mut low, mut high) = limits(&bm, ref_stars, p);
    // 元のジャンプが同じ★の人の譜面より大きすぎるときは、狙いに届かなくても少し抑える
    if let Some(now) = jump(&bm) {
        let human = interp(ref_stars, &STARS, p.jumps);
        if now > 1.15 * human {
            let pull = (1.05 * human / now).clamp(NARROW, 1.0);
            let mut calmed = spread(&bm, &groups, pull, p);
            calm_sudden_fast_moves(&mut calmed, ref_stars);
            let got = check::stars(&calmed)?;
            return Ok((calmed, got));
        }
    }
    let mut best: Option<(Beatmap, f64)> = None;
    // 端まで動かしても届かないことがあるので、先に両端を確かめる
    for share in [low, high].into_iter().map(Some).chain([None; 6]) {
        let (share, end) = share.map_or(((low + high) / 2.0, false), |s| (s, true));
        let now = spread(&bm, &groups, share, p);
        let got = check::stars(&now)?;
        let miss = (got - stars).abs();
        if best.as_ref().is_none_or(|b| miss < (b.1 - stars).abs()) {
            best = Some((now, got));
        }
        if miss < 0.03 || end && (got > stars) == (share == low) {
            break; // 合ったか、この先は離れるだけ
        }
        if !end {
            if got > stars { high = share } else { low = share }
        }
    }
    let (mut bm, mut got) = best.expect("1回は作る");
    if calm_sudden_fast_moves(&mut bm, ref_stars) > 0 {
        got = check::stars(&bm)?;
    }
    Ok((bm, got))
}

/// 一部だけ作り直したものを、まわりの譜面に合わせて整える。jump はまわりのジャンプの大きさ。
/// 短い範囲の★は当てにならないので、★ではなく幅をそろえる。
pub fn match_to(bm: &Beatmap, stars: f64, around: Option<f64>, f: &Features, clean: bool) -> Beatmap {
    let p = Profile::of(clean);
    let mut base = bm.clone();
    if p.clean {
        calm_kicksliders(&mut base);
    }
    let mut bm = thin(&base, stars, p, f);
    calm_extreme_sliders(&mut bm);
    calm_weird_sliders(&mut bm);
    calm_sliders(&mut bm);
    cap_fast_tail_jumps(&mut bm);
    smooth_streams(&mut bm, stars, p);
    pull_off_walls(&mut bm);
    calm_sudden_fast_moves(&mut bm, stars);
    match (around, jump(&bm)) {
        (Some(a), Some(b)) => spread(&bm, &groups(&bm), (a / b.max(0.01)).clamp(1.0, p.wide), p),
        _ => bm,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::{click_song, extract};
    use crate::osufile::TimingPoint;

    const BEAT: f64 = 400.0;

    fn sound() -> Features {
        extract(&click_song(60_000.0 / BEAT, 0.0, 60.0))
    }

    /// 1/2 拍のジャンプに、毎拍の3連打を混ぜたもの。AIが作りがちな、小さなジャンプと多すぎる連打
    fn busy(jump: f64) -> Beatmap {
        let timing = vec![TimingPoint::red(0.0, BEAT, 4)];
        let mut bm =
            Beatmap { timing, cs: 4.0, ar: 9.0, od: 8.0, slider_multiplier: 1.6, ..Default::default() };
        let size = 2.0 * radius(&bm);
        for k in 0..240 {
            let side = if k % 2 == 0 { -0.5 } else { 0.5 } * jump * size;
            let (x, y) = ((256.0 + side) as i32, 150 + (k / 8 % 4) * 30);
            let t = 2000.0 + k as f64 * BEAT / 2.0;
            bm.objects.push(HitObject { new_combo: k % 8 == 0, ..HitObject::circle(t as i32, x, y) });
            if k % 2 == 0 {
                bm.objects.push(HitObject::circle((t + BEAT / 4.0) as i32, x, y));
            }
        }
        bm
    }

    #[test]
    fn fewer_bursts_and_wider_jumps() {
        let (old, f) = (busy(1.2), sound());
        let stars = 4.6;
        let (new, got) = smooth(&old, stars, &f, false).unwrap();
        assert_eq!(got, check::stars(&new).unwrap());
        let minutes = (old.objects.last().unwrap().time - old.objects[0].time) as f64 / 60_000.0;
        assert!(bursts(&old).len() as f64 / minutes > 70.0);
        assert!(bursts(&new).len() as f64 / minutes < 24.0, "{}", bursts(&new).len());
        assert!(jump(&new).unwrap() > 1.15 * jump(&old).unwrap(), "{:?} {:?}", jump(&old), jump(&new));
        // 1/2 拍のノーツは1つも減らず、時刻も変わらない
        let times = |b: &Beatmap| -> Vec<i32> {
            b.objects.iter().map(|o| o.time).filter(|t| t % (BEAT / 2.0) as i32 == 0).collect()
        };
        assert_eq!(times(&new), times(&old));
        assert!(check::problems(&new, 60_000.0).is_empty());
    }

    #[test]
    fn stacks_and_bursts_keep_their_shape() {
        let mut old = busy(1.5);
        // 連打を1つおきに減らして、あいだに広げる 1/2 拍ジャンプを作る
        old.objects.retain(|o| (o.time - 2000) % (BEAT as i32 * 2) != 100);
        // 1/2 拍後に同じ所へ重ねる
        let k = old.objects.iter().rposition(|o| o.time % BEAT as i32 == 200).unwrap();
        (old.objects[k].x, old.objects[k].y) = (old.objects[k - 1].x, old.objects[k - 1].y);
        let new = spread(&old, &groups(&old), 1.5, Profile::STANDARD);
        for i in 1..old.objects.len() {
            let gap = |b: &Beatmap| far(head(&b.objects[i - 1]), head(&b.objects[i]));
            if gap(&old) < 6.0 {
                assert_eq!(gap(&new), gap(&old), "{i}");
            }
        }
        assert!(jump(&new).unwrap() > 1.3 * jump(&old).unwrap(), "{:?} {:?}", jump(&old), jump(&new));
    }

    #[test]
    fn calms_overlapping_and_chained_sliders() {
        let timing = vec![TimingPoint::red(0.0, 375.0, 4)];
        let mut bm =
            Beatmap { timing, cs: 4.0, ar: 9.0, od: 8.0, slider_multiplier: 1.6, ..Default::default() };
        let slider = |t: i32, x: i32, y: i32, len: i32| HitObject {
            kind: Kind::Slider,
            curve: 'L',
            points: vec![(x + 40, y)],
            slides: 1,
            length: 40.0,
            end_time: t + len,
            ..HitObject::circle(t, x, y)
        };
        // 重なる 2 連続スライダー + 8 連続スライダー
        bm.objects.push(slider(100, 100, 100, 187));
        bm.objects.push(slider(381, 103, 100, 187));
        for k in 0..8 {
            bm.objects.push(slider(2000 + k * 281, 60 + k * 45, 220, 187));
        }
        // 普通の 3 連続スライダーはそのまま残す
        for k in 0..3 {
            bm.objects.push(slider(6000 + k * 375, 100 + k * 100, 300, 187));
        }
        calm_sliders(&mut bm);
        // 重なるスライダーは後ろが円になる
        assert_eq!(bm.objects[0].kind, Kind::Slider);
        assert_eq!(bm.objects[1].kind, Kind::Circle);
        // 8 連続スライダーは途中に円が入って最大 4 連続以内に収まる
        let (mut cur, mut best) = (0, 0);
        for o in &bm.objects[2..10] {
            if o.kind == Kind::Slider {
                cur += 1;
                best = best.max(cur);
            } else {
                cur = 0;
            }
        }
        assert!(best <= MAX_SLIDER_RUN, "max run={best}");
        // 3 連続スライダーはすべてそのまま
        assert!(bm.objects[10..13].iter().all(|o| o.kind == Kind::Slider));
    }

    #[test]
    fn smooths_zigzag_spaced_streams() {
        let timing = vec![TimingPoint::red(0.0, 375.0, 4)];
        let mut bm =
            Beatmap { timing, cs: 4.0, ar: 9.4, od: 8.9, slider_multiplier: 1.6, ..Default::default() };
        // サラダボウル [Extra] 1:18.85-1:19.60 の実例: 左右に振る 9 連のジグザグ連打
        let pts = [
            (78852, 258, 123),
            (78945, 226, 155),
            (79039, 258, 171),
            (79133, 290, 187),
            (79227, 258, 203),
            (79320, 226, 219),
            (79414, 258, 235),
            (79508, 290, 251),
            (79602, 258, 267),
        ];
        for (t, x, y) in pts {
            bm.objects.push(HitObject::circle(t, x, y));
        }
        let size = 2.0 * radius(&bm);
        let max_step = |b: &Beatmap| {
            b.objects.windows(2).map(|w| far(head(&w[0]), head(&w[1])) / size).fold(0.0, f64::max)
        };
        let swing = |b: &Beatmap| b.objects.iter().map(|o| (o.x - 258).abs()).max().unwrap();
        let before_step = max_step(&bm);
        assert!(before_step > 0.55 && swing(&bm) == 32);
        smooth_streams(&mut bm, 5.5, Profile::STANDARD);
        assert!(max_step(&bm) <= 0.42, "{}", max_step(&bm));
        assert!(swing(&bm) < 16, "zigzag should soften: {}", swing(&bm));
        // 時刻は一切変えない
        assert_eq!(
            bm.objects.iter().map(|o| o.time).collect::<Vec<_>>(),
            pts.iter().map(|p| p.0).collect::<Vec<_>>()
        );
    }

    #[test]
    fn caps_fast_slider_tail_jumps() {
        let timing = vec![TimingPoint::red(0.0, 375.0, 4)];
        let mut bm =
            Beatmap { timing, cs: 4.0, ar: 9.0, od: 8.0, slider_multiplier: 1.6, ..Default::default() };
        // 頭 (258, 67), 終わり (258, 3), 長さ 60 -> 94ms 後に (257, 384) へ飛ぶ極端な配置
        let slider = HitObject {
            kind: Kind::Slider,
            curve: 'B',
            points: vec![(258, 3)],
            slides: 1,
            length: 60.0,
            end_time: 73508,
            ..HitObject::circle(73414, 258, 67)
        };
        bm.objects.push(slider);
        bm.objects.push(HitObject::circle(73602, 257, 384));
        let size = 2.0 * radius(&bm);
        assert!(far(tail(&bm.objects[0]), head(&bm.objects[1])) / size > 4.0);
        cap_fast_tail_jumps(&mut bm);
        let after = far(tail(&bm.objects[0]), head(&bm.objects[1])) / size;
        assert!(after <= MAX_FAST_TAIL + 0.05, "{after}");
        assert_eq!(bm.objects[0].time, 73414);
        assert_eq!(bm.objects[1].time, 73602);
    }

    #[test]
    fn calms_ultra_short_sliders() {
        let timing = vec![TimingPoint::red(0.0, 400.0, 4)];
        let mut bm =
            Beatmap { timing, cs: 4.0, ar: 9.3, od: 8.8, slider_multiplier: 2.5, ..Default::default() };
        let slider = |t: i32, x: i32, y: i32, len: i32| HitObject {
            kind: Kind::Slider,
            curve: 'L',
            points: vec![(x + 40, y)],
            slides: 1,
            length: 40.0,
            end_time: t + len,
            ..HitObject::circle(t, x, y)
        };
        bm.objects.push(slider(1000, 150, 150, 50)); // 0.125拍 -> 円
        bm.objects.push(slider(1200, 200, 150, 200)); // 0.5拍 -> スライダーのまま
        calm_sliders(&mut bm);
        assert_eq!(bm.objects[0].kind, Kind::Circle);
        assert_eq!(bm.objects[1].kind, Kind::Slider);
    }

    #[test]
    fn fast_tail_cap_keeps_following_chain_intact() {
        let timing = vec![TimingPoint::red(0.0, 400.0, 4)];
        let mut bm =
            Beatmap { timing, cs: 4.0, ar: 9.3, od: 8.8, slider_multiplier: 2.5, ..Default::default() };
        // スライダーの終わりから 100ms 後に離れた 1/4 拍連打が続くとき、連打の内部間隔を引き裂かない
        let slider = HitObject {
            kind: Kind::Slider,
            curve: 'L',
            points: vec![(40, 200)],
            slides: 1,
            length: 60.0,
            end_time: 1100,
            ..HitObject::circle(1000, 100, 200)
        };
        bm.objects.push(slider);
        bm.objects.push(HitObject::circle(1200, 300, 200));
        bm.objects.push(HitObject::circle(1300, 325, 200));
        bm.objects.push(HitObject::circle(1400, 350, 200));
        let size = 2.0 * radius(&bm);
        let d_bc_before = far(head(&bm.objects[1]), head(&bm.objects[2]));
        let d_cd_before = far(head(&bm.objects[2]), head(&bm.objects[3]));
        cap_fast_tail_jumps(&mut bm);
        let after = far(tail(&bm.objects[0]), head(&bm.objects[1])) / size;
        assert!(after <= MAX_FAST_TAIL + 0.05, "{after}");
        assert!((far(head(&bm.objects[1]), head(&bm.objects[2])) - d_bc_before).abs() < 1.5);
        assert!((far(head(&bm.objects[2]), head(&bm.objects[3])) - d_cd_before).abs() < 1.5);
    }

    #[test]
    fn clean_profile_calms_kicksliders_and_trims_more_bursts() {
        let timing = vec![TimingPoint::red(0.0, 400.0, 4)];
        let mut bm =
            Beatmap { timing, cs: 4.0, ar: 9.2, od: 8.5, slider_multiplier: 1.8, ..Default::default() };
        let slider = |t: i32, x: i32, y: i32, len: i32| HitObject {
            kind: Kind::Slider,
            curve: 'L',
            points: vec![(x + 40, y)],
            slides: 1,
            length: 40.0,
            end_time: t + len,
            ..HitObject::circle(t, x, y)
        };
        // 詰まった 0.25 拍スライダー -> 円に変わる
        bm.objects.push(slider(1000, 120, 180, 100));
        bm.objects.push(HitObject::circle(1200, 220, 180));
        // 後ろに余裕のある 0.25 拍スライダー -> スライダーのまま残る
        bm.objects.push(slider(1600, 120, 240, 100));
        bm.objects.push(HitObject::circle(2000, 220, 240));
        calm_kicksliders(&mut bm);
        assert_eq!(bm.objects[0].kind, Kind::Circle);
        assert_eq!(bm.objects[2].kind, Kind::Slider);

        let (old, f) = (busy(1.2), sound());
        let (std_map, _) = smooth(&old, 4.6, &f, false).unwrap();
        let (clean_map, _) = smooth(&old, 4.6, &f, true).unwrap();
        assert!(bursts(&clean_map).len() < bursts(&std_map).len());
        assert!(jump(&clean_map).unwrap() >= jump(&std_map).unwrap());
    }

    #[test]
    fn part_takes_the_size_around_it() {
        let (old, f) = (busy(1.2), sound());
        let size = |around| jump(&match_to(&old, 4.6, around, &f, false)).unwrap();
        // 広げ幅の上限 (WIDE) を超えて引き伸ばさない
        assert!((size(Some(1.8)) - size(None) * WIDE).abs() < 0.1, "{} {}", size(None), size(Some(1.8)));
        // まわりのほうが小さくても縮めない
        assert!((size(Some(0.5)) - size(None)).abs() < 1e-9);
    }

    #[test]
    fn calms_extreme_sliders_and_slider_to_burst() {
        let timing = vec![
            TimingPoint::red(0.0, 357.14, 4),
            TimingPoint {
                time: 1000.0,
                beat_length: -100.0 / 3.5, // 3.5x SV -> ~2156 px/s
                meter: 4,
                sample_set: 2,
                volume: 60,
                uninherited: false,
                kiai: false,
            },
        ];
        let mut bm =
            Beatmap { timing, cs: 4.0, ar: 9.6, od: 9.1, slider_multiplier: 2.2, ..Default::default() };
        // 超高速＋画面外のスライダー
        bm.objects.push(HitObject {
            kind: Kind::Slider,
            curve: 'L',
            points: vec![(540, 200)],
            slides: 1,
            length: 590.0,
            end_time: 1274,
            ..HitObject::circle(1000, -50, 200)
        });
        // 8秒超えの超スローロングスライダー
        bm.objects.push(HitObject {
            kind: Kind::Slider,
            curve: 'L',
            points: vec![(400, 150)],
            slides: 1,
            length: 620.0,
            end_time: 10_480,
            ..HitObject::circle(2000, 100, 150)
        });
        // スライダー直後に3連打
        bm.objects.push(HitObject {
            kind: Kind::Slider,
            curve: 'L',
            points: vec![(250, 200)],
            slides: 1,
            length: 100.0,
            end_time: 12_178,
            ..HitObject::circle(12_000, 150, 200)
        });
        for k in 0..3 {
            bm.objects.push(HitObject::circle(12_267 + k * 89, 260 + k * 20, 200));
        }

        let (slowed, scaled) = calm_extreme_sliders(&mut bm);
        assert_eq!((slowed, scaled), (1, 1));
        assert_eq!(bm.objects[0].kind, Kind::Slider);
        let dur0 = (bm.objects[0].end_time - bm.objects[0].time) as f64;
        assert!(bm.objects[0].length * 1000.0 / dur0 <= MAX_SLIDER_PX_S + 20.0);
        assert!(
            (bm.objects[0].time as f64 + bm.slider_duration(&bm.objects[0]) - bm.objects[0].end_time as f64)
                .abs()
                <= 3.0
        );
        assert!(bm.objects[0].x >= 0);
        // 8秒超えスロースライダーは複数個の円に置き換わって空白を残さない
        assert!(bm.objects.len() >= 10);
        let tail_idx = bm.objects.len() - 4;
        assert!(bm.objects[1..tail_idx].iter().all(|o| o.kind == Kind::Circle));

        calm_sliders(&mut bm);
        assert_eq!(bm.objects[tail_idx].kind, Kind::Circle);

        // 1/8 拍直後に遠くへ飛ぶ 3/8 拍スライダーも円になる
        let mut tight = Beatmap {
            timing: vec![TimingPoint::red(0.0, 357.14, 4)],
            cs: 4.0,
            ar: 9.6,
            od: 9.1,
            slider_multiplier: 2.2,
            ..Default::default()
        };
        tight.objects.push(HitObject {
            kind: Kind::Slider,
            curve: 'L',
            points: vec![(334, 150)],
            slides: 1,
            length: 154.0,
            end_time: 134,
            ..HitObject::circle(0, 364, 0)
        });
        tight.objects.push(HitObject::circle(178, 306, 236));
        assert_eq!(calm_tight_tail_sliders(&mut tight), 1);
        assert_eq!(tight.objects[0].kind, Kind::Circle);
    }

    #[test]
    fn smooths_weird_sliders_and_sudden_fast_moves() {
        let timing = vec![TimingPoint::red(0.0, 357.14, 4)];
        let mut bm =
            Beatmap { timing, cs: 4.0, ar: 9.6, od: 9.1, slider_multiplier: 2.2, ..Default::default() };
        // 自己交差＋ぐるぐる巻きスライダー
        bm.objects.push(HitObject {
            kind: Kind::Slider,
            curve: 'B',
            points: vec![(320, 120), (140, 260), (340, 260), (180, 100), (260, 160)],
            slides: 1,
            length: 420.0,
            end_time: 268,
            ..HitObject::circle(0, 200, 160)
        });
        // 1/4拍 (89ms) で 3.2 直径以上飛ぶ急な配置
        bm.objects.push(HitObject::circle(357, 460, 340));
        bm.objects.push(HitObject::circle(446, 50, 60));

        assert!(!weird_slider_indices(&bm).is_empty());
        assert_eq!(sudden_fast_move_indices(&bm, 6.4), vec![2]);

        assert!(calm_weird_sliders(&mut bm) >= 1);
        assert!(weird_slider_indices(&bm).is_empty());
        assert!(calm_sudden_fast_moves(&mut bm, 6.4) >= 1);
        assert!(sudden_fast_move_indices(&bm, 6.4).is_empty());

        // 長い（2.4秒）スライダー直後に 3 連打が来ても、単発円にして2秒以上の空白を作らない
        let mut long_gap = Beatmap {
            timing: vec![TimingPoint::red(0.0, 357.14, 4)],
            cs: 4.0,
            ar: 9.6,
            od: 9.1,
            slider_multiplier: 1.8,
            ..Default::default()
        };
        long_gap.objects.push(HitObject {
            kind: Kind::Slider,
            curve: 'L',
            points: vec![(350, 200)],
            slides: 1,
            length: 250.0,
            end_time: 2_400,
            ..HitObject::circle(0, 100, 200)
        });
        for k in 0..3 {
            long_gap.objects.push(HitObject::circle(2_444 + k * 89, 250 + k * 15, 200));
        }
        assert_eq!(calm_slider_into_burst(&mut long_gap), 1);
        let max_gap = long_gap.objects.windows(2).map(|w| w[1].time - w[0].end()).max().unwrap_or(0);
        assert!(max_gap <= 500, "long slider collapse left gap={max_gap}ms");
    }

    #[test]
    fn gives_kiai_contrast_and_keeps_wall_margin() {
        let mut wall = busy(1.2);
        wall.objects[0].x = 2;
        wall.objects[1].x = 2;
        pull_off_walls(&mut wall);
        assert!(wall.objects[0].x >= 14);

        let mut bm = busy(1.6);
        bm.objects.retain(|o| (o.time - 2000) % (BEAT / 2.0) as i32 == 0);
        let mid_t = bm.objects[bm.objects.len() / 2].time as f64;
        bm.timing.push(TimingPoint {
            time: mid_t,
            beat_length: -100.0,
            meter: 4,
            sample_set: 2,
            volume: 80,
            uninherited: false,
            kiai: true,
        });
        let g = groups(&bm);
        let out = spread(&bm, &g, 1.0, Profile::STANDARD);
        let med_jump = |want_kiai: bool| -> f64 {
            let mut ds: Vec<f64> = out
                .objects
                .windows(2)
                .filter(|w| {
                    let k = out.timing.iter().rfind(|tp| tp.time <= w[1].time as f64 + 1.0).unwrap().kiai;
                    k == want_kiai && (w[1].time - w[0].end()) >= 150
                })
                .map(|w| far(head(&w[0]), head(&w[1])))
                .collect();
            ds.sort_by(f64::total_cmp);
            ds[ds.len() / 2]
        };
        assert!(med_jump(true) > med_jump(false) * 1.15, "{} vs {}", med_jump(true), med_jump(false));
    }
}
