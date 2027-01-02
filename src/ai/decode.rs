//! 曲を窓に分け、前の窓の結果を見せながら順に譜面を書かせる。

use std::ops::Range;

use anyhow::Result;

use super::tokens::*;
use crate::math::steps;

pub const RATE: u32 = 16000;
/// 窓の長さ（サンプル / ms）
pub const WINDOW: usize = 2047 * 128;
const WIDTH: i32 = 16376;
/// 窓は長さの 1/10 ずつ進む
const STRIDE: usize = WINDOW / 10;
/// 前半は前の窓の続きを見せる部分、後ろ 4 割は次の窓に任せる部分
const LOOKBACK: i64 = 818;
const LOOKAHEAD: i64 = 655;
const LOOKAHEAD_FROM: f64 = 0.6 * WIDTH as f64;
pub const TOP_P: f32 = 0.9;
pub const TEMPERATURE: f32 = 0.9;
/// 1つの窓で扱える単語の数（前置きを含む）
pub const MAX_TOKENS: usize = 2560;

/// 窓の始まり（ms とサンプル位置）
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Window {
    pub time: i32,
    pub sample: usize,
}

/// 曲全体、または start..end を作るのに必要な窓。
pub fn windows(samples: usize, range: Option<(i32, i32)>) -> Vec<Window> {
    let n = samples.saturating_sub(WINDOW).div_ceil(STRIDE) + 1;
    let ms = STRIDE as f64 * 1000.0 / RATE as f64;
    let mut v: Vec<Window> =
        (0..n).map(|i| Window { time: (i as f64 * ms) as i32, sample: i * STRIDE }).collect();
    if let Some((start, end)) = range {
        let last = *v.last().unwrap();
        v.retain(|w| w.time as f64 > start as f64 - LOOKAHEAD_FROM);
        if v.is_empty() {
            v.push(last);
        }
        let first = v[0];
        v.retain(|w| w.time * 2 < end * 2 - WIDTH);
        if v.is_empty() {
            v.push(first);
        }
    }
    v
}

/// 次の単語の選び方と、窓の終わりの決まり
#[derive(Clone, Copy, Debug)]
pub struct Rules {
    pub first: bool,
    pub last: bool,
}

impl Rules {
    fn past(&self) -> Range<i64> {
        TIME.start..TIME.start + if self.first { 0 } else { LOOKBACK }
    }

    pub fn ends(&self, token: i64) -> bool {
        let ahead = TIME.end - if self.last { 0 } else { LOOKAHEAD }..TIME.end;
        token == EOS || token == MAP_EOS || self.past().contains(&token) || ahead.contains(&token)
    }

    /// logits を書き換えて、選んではいけない単語を消す。since はこの窓で最後に出た時刻の単語。
    pub fn apply(&self, logits: &mut [f32], since: Option<i64>, temperature: f32) {
        if let Some(t) = since {
            logits[TIME.start as usize..t as usize].fill(f32::NEG_INFINITY);
        }
        logits.iter_mut().filter(|v| v.is_finite()).for_each(|v| *v /= temperature);
        if self.first {
            return;
        }
        // 前の窓で作り終えた時刻は選ばせない。その分の確率は、残りの時刻へ回す
        let (past, rest) = logits[TIME.start as usize..TIME.end as usize].split_at_mut(LOOKBACK as usize);
        let (gone, allowed) = (log_sum(past), log_sum(rest));
        past.fill(f32::NEG_INFINITY);
        let all = log_add(gone, allowed);
        if allowed.is_finite() {
            let delta = all - allowed;
            rest.iter_mut().filter(|v| v.is_finite()).for_each(|v| *v += delta);
        } else {
            logits[EOS as usize] = log_add(logits[EOS as usize], all);
        }
    }
}

fn log_sum(x: &[f32]) -> f32 {
    let top = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if top.is_finite() {
        top + x.iter().filter(|v| v.is_finite()).map(|v| (v - top).exp()).sum::<f32>().ln()
    } else {
        top
    }
}

fn log_add(a: f32, b: f32) -> f32 {
    log_sum(&[a, b])
}

/// 上位 top_p の中から確率どおりに選ぶ。
pub fn sample(logits: &[f32], top_p: f32, rng: &mut fastrand::Rng) -> i64 {
    let all = log_sum(logits);
    let floor = (1.0 - top_p) / logits.len() as f32; // これ未満は、全部合わせても切り捨てられる側
    let mut p: Vec<(f32, usize)> =
        logits.iter().enumerate().map(|(i, v)| ((v - all).exp(), i)).filter(|p| p.0 >= floor).collect();
    p.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    let mut sum = 0.0;
    let keep = p.iter().position(|x| {
        sum += x.0;
        sum >= top_p
    });
    p.truncate(keep.map_or(p.len(), |k| k + 1));
    let mut r = rng.f32() * p.iter().map(|x| x.0).sum::<f32>();
    p.iter()
        .find(|x| {
            r -= x.0;
            r < 0.0
        })
        .or(p.first())
        .map_or(EOS, |x| x.1 as i64)
}

/// 赤線 → 拍の列（モデルに見せる文脈）。reds は (ms, 1拍ms, 何拍子)。
pub fn timing_track(v: &Vocab, reds: &[(f64, f64, i32)], song_length: f64) -> Track {
    let mut t = Track::default();
    for (i, &(start, beat, meter)) in reds.iter().enumerate() {
        let end = reds.get(i + 1).map_or(song_length, |n| n.0 - 10.0);
        for (k, time) in steps(start, end + 1.0, beat).into_iter().enumerate() {
            let time = time as i32;
            if time as f64 > end {
                break;
            }
            let kind = match k {
                0 => Kind::TimingPoint,
                _ if k % meter as usize == 0 => Kind::Measure,
                _ => Kind::Beat,
            };
            t.push(Event::time(time), time);
            t.push(v.mark(kind), time);
        }
    }
    t
}

/// 窓を順に処理する。write は (窓の番号, 前置き, 決まり) から、続きの単語の列を返す。
pub fn run(
    order: &Order,
    timing: &Track,
    windows: &[Window],
    range: Option<(i32, i32)>,
    mut write: impl FnMut(usize, &[i64], Rules) -> Result<Vec<i64>>,
) -> Result<Vec<Event>> {
    let mut map = Track::default();
    for (i, w) in windows.iter().enumerate() {
        let rules = Rules { first: i == 0, last: i + 1 == windows.len() };
        let prompt = order.prompt(timing, &map, w.time, WIDTH, MAX_TOKENS);
        let mut got = write(i, &prompt, rules)?;
        while got.last().is_some_and(|t| *t == EOS || *t == MAP_EOS) {
            got.pop();
        }
        if got.last().is_some_and(|t| TIME.contains(t) && rules.ends(*t)) {
            got.pop();
        }
        map.events.extend(got.iter().filter_map(|t| order.vocab().decode(*t, w.time)));
        map.fill_times((w.time + WIDTH) as f64);
        if !rules.last {
            map.cut_after(w.time as f64 + LOOKAHEAD_FROM);
        }
    }
    // 時刻を全体で付け直してから、範囲の外を落とす
    map.times.clear();
    map.fill_times(order.song_length);
    if let Some((start, end)) = range {
        map.cut_before(start - 10);
        map.cut_after(end as f64 + 10.0);
    }
    Ok(map.events)
}

/// 複数の難易度（同じ曲・同じ窓）を同時に進める。
/// write は (窓の番号, 各難易度の前置き, 決まり) から、各難易度の続きの単語の列を返す。
pub fn run_batch(
    orders: &[Order],
    timing: &Track,
    windows: &[Window],
    mut write: impl FnMut(usize, &[Vec<i64>], Rules) -> Result<Vec<Vec<i64>>>,
) -> Result<Vec<Vec<Event>>> {
    let n = orders.len();
    let mut maps = vec![Track::default(); n];
    for (i, w) in windows.iter().enumerate() {
        let rules = Rules { first: i == 0, last: i + 1 == windows.len() };
        let prompts: Vec<Vec<i64>> =
            (0..n).map(|b| orders[b].prompt(timing, &maps[b], w.time, WIDTH, MAX_TOKENS)).collect();
        let gots = write(i, &prompts, rules)?;
        for (b, mut got) in gots.into_iter().enumerate() {
            while got.last().is_some_and(|t| *t == EOS || *t == MAP_EOS) {
                got.pop();
            }
            if got.last().is_some_and(|t| TIME.contains(t) && rules.ends(*t)) {
                got.pop();
            }
            maps[b].events.extend(got.iter().filter_map(|t| orders[b].vocab().decode(*t, w.time)));
            maps[b].fill_times((w.time + WIDTH) as f64);
            if !rules.last {
                maps[b].cut_after(w.time as f64 + LOOKAHEAD_FROM);
            }
        }
    }
    for (b, map) in maps.iter_mut().enumerate() {
        map.times.clear();
        map.fill_times(orders[b].song_length);
    }
    Ok(maps.into_iter().map(|m| m.events).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_cover_the_song() {
        let w = windows(RATE as usize * 60, None);
        assert_eq!(w.len(), 28);
        assert_eq!((w[0].time, w[1].time, w[1].sample), (0, 1637, STRIDE));
        assert!(w[27].sample + WINDOW >= RATE as usize * 60);
        let part = windows(RATE as usize * 60, Some((15_000, 40_000)));
        assert_eq!((part[0].time, part.len()), (6550, 16));
        assert_eq!(windows(100, None).len(), 1);
        assert_eq!(windows(100, Some((0, 50))).len(), 1);
    }

    #[test]
    fn past_times_are_never_chosen() {
        let mut rng = fastrand::Rng::with_seed(1);
        let rules = Rules { first: false, last: false };
        for _ in 0..200 {
            let mut l: Vec<f32> = (0..4069).map(|_| rng.f32() * 9.0).collect();
            l[TIME.start as usize + 3] = 30.0;
            rules.apply(&mut l, Some(TIME.start + 900), TEMPERATURE);
            let t = sample(&l, TOP_P, &mut rng);
            assert!(!(TIME.start..TIME.start + 900).contains(&t));
        }
        // 時刻が1つも残らなければ終わる
        let mut l = vec![f32::NEG_INFINITY; 4069];
        l[TIME.start as usize + 3] = 5.0;
        rules.apply(&mut l, None, 1.0);
        assert_eq!(sample(&l, TOP_P, &mut rng), EOS);
    }

    #[test]
    fn top_p_drops_the_tail() {
        let mut rng = fastrand::Rng::with_seed(1);
        let l: Vec<f32> = [0.6f32, 0.35, 0.05].iter().map(|p| p.ln()).collect();
        let mut seen = [0; 3];
        (0..1000).for_each(|_| seen[sample(&l, 0.9, &mut rng) as usize] += 1);
        assert!(seen[2] == 0 && (550..720).contains(&seen[0]), "{seen:?}");
    }
}
