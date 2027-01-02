//! osu!mania の譜面をルールで作る。どの目盛りを叩くかは standard と同じ選び方をし、
//! ここでは同時に押す数、長押し、鍵の割り当てを決める。

use anyhow::{Result, bail};

use crate::analysis::{FPS, Features};
use crate::check;
use crate::generate::{Made, Options, Song, active_ticks, set_breaks, timing_shell, trim_sliders};
use crate::math::*;
use crate::osufile::{Beatmap, CLAP, FINISH, HitObject, Kind, TimingPoint, column_x};
use crate::rhythm::{self, Grid, HEAD, TAIL, is_hit};

/// 同じ鍵で、離してから次に押すまでにあける長さ (秒)
const RELEASE: f64 = 0.06;
/// 長押しの割合の標準
const HOLDS: f64 = 0.15;

/// 1秒あたりのノーツ数の出発点。★に合わせて後で直す。
fn first_density(stars: f64, keys: i32) -> f64 {
    interp(stars, &[1.0, 2.0, 3.0, 4.0, 5.0, 7.0], &[2.0, 4.5, 8.0, 12.0, 17.0, 28.0])
        * (keys as f64 / 4.0).sqrt()
}

pub fn make_map(song: &Song, keys: u8, stars: f64, opt: &Options, log: &dyn Fn(&str)) -> Result<Made> {
    let stars = stars.clamp(1.0, 9.0);
    let keys = keys as i32;
    let f = &song.features;
    let g = Grid::new(&song.tempo, (song.start - 0.05).max(0.0), song.end, song.div);
    let act = active_ticks(song, &g);
    let seconds: f64 = g.beat.iter().zip(&act).filter(|x| *x.1).map(|x| x.0 / g.div as f64).sum();
    if seconds < 3.0 {
        bail!("譜面を置ける区間がほとんどありません");
    }
    let power = rhythm::strength(f, &g);
    let shell = timing_shell(song, stars, opt);
    let base = first_density(stars, keys) * seconds * opt.density;
    let share = opt.slider.unwrap_or(HOLDS);
    let open = act.iter().filter(|a| **a).count();
    let tick = median(&g.beat) / g.div as f64;
    // 詰め方、同時押し、連打をどの★の流儀で許すか。遅い曲で★が届かないときは、上の★の流儀を借りる
    let mut manner = stars;
    let (mut few, mut many) = (0.0f64, f64::INFINITY);
    let (mut density, mut placed) = (1.0, 0);
    let mut best: Option<Made> = None;
    let mut plain: Option<Made> = None; // 流儀を借りる前のいちばん良いもの
    for _ in 0..24 {
        // やさしいうちは、目盛りいっぱいには詰めない
        let gap = interp(manner, &[1.2, 2.0, 2.7], &[0.4, 0.22, 0.0]);
        let gap = ((gap / tick - 1e-6).ceil() as usize).max(1);
        let want = ((base * density).round() as usize).max(8);
        // ★が上がるほど同時押しも増やす。目盛りが足りない分も同時押しで補う
        let together =
            interp(manner, &[1.5, 3.0, 5.0, 7.0], &[1.1, 1.35, 1.6, 1.9]) * (keys as f64 / 4.0).powf(0.4);
        let rows = ((want as f64 / together) as usize).clamp(6, (open * 9 / 10 / gap).max(6));
        let labels = rhythm::by_rules_apart(f, &g, manner, rows, Some(&act), gap);
        let labels = trim_sliders(labels, share.min(HOLDS), opt.seed);
        let sizes = chord_sizes(&labels, &g, &power, want, keys);
        let mut objects = arrange(&labels, &sizes, &g, song, keys, manner, opt.seed);
        add_holds(&mut objects, &g, &power, keys, share);
        let mut bm = Beatmap { objects, ..shell.clone() };
        set_breaks(&mut bm);
        even_scroll(&mut bm);
        let got = check::stars(&bm)?;
        log(&format!("★{got:.2}（目標 {stars:.2}）  密度×{density:.2}  {} ノーツ", bm.objects.len()));
        let off = (got - stars).abs();
        let count = bm.objects.len();
        if best.as_ref().is_none_or(|b| off < (b.stars - stars).abs()) {
            bm.version = opt.mode.level(stars);
            best = Some(Made {
                beatmap: bm,
                stars: got,
                target: stars,
                issues: vec![],
                borrowed: 0.0,
                ask: stars,
            });
        }
        let full = count == placed && got < stars; // もう増やせない
        placed = count;
        if off < 0.06 || (full && manner > stars + 2.9) {
            break;
        }
        if full {
            plain = plain.or_else(|| best.clone());
            manner += 0.5;
            (few, many, placed) = (0.0, f64::INFINITY, 0);
            continue;
        }
        if got < stars {
            few = few.max(density)
        } else {
            many = many.min(density)
        }
        let guess = density * (stars / got.max(0.1)).powf(1.3).clamp(0.5, 1.8);
        density = if guess > few && guess < many { guess } else { (few + many.min(few * 2.0 + 0.5)) / 2.0 };
    }
    let mut best = best.unwrap();
    // 借りても★がほとんど上がらないなら、押しにくくなるだけなので借りない
    if let Some(p) = plain.filter(|p| best.stars < stars - 0.3 && best.stars - p.stars < 0.2) {
        best = p;
    }
    best.issues = check::problems(&best.beatmap, f.duration * 1000.0);
    if best.stars < stars - 0.3 {
        best.issues.push(format!("この曲では、★{:.1} より難しくできませんでした", best.stars));
    }
    Ok(best)
}

/// 間引くのは、多くてもノーツのこの割合まで
const MOST_EASED: f64 = 0.25;

fn sound_power(sound: &[f32], ms: i32) -> f32 {
    let at = (ms as f64 / 1000.0 * FPS).round() as usize;
    sound[at.saturating_sub(1).min(sound.len())..(at + 2).min(sound.len())]
        .iter()
        .fold(0f32, |m, v| m.max(*v))
}

/// ★が狙いに届くように、高すぎるときは同時押しを間引き、足りなければ同時押しや 1/4 拍の流れで補う。
pub fn match_stars(bm: &Beatmap, stars: f64, f: &Features) -> Result<Option<(Beatmap, f64)>> {
    let before = check::stars(bm)?;
    if before > stars {
        return ease(bm, stars, f);
    }
    if before < stars - 0.15 {
        return sharpen(bm, stars, before, f);
    }
    Ok(None)
}

fn sharpen(bm: &Beatmap, stars: f64, before: f64, f: &Features) -> Result<Option<(Beatmap, f64)>> {
    let Some(keys) = bm.keys() else { return Ok(None) };
    if bm.objects.is_empty() || !bm.has_red() {
        return Ok(None);
    }
    let k_usize = keys as usize;
    let sound = f.mix();
    let min_gap = 60i32;
    let jack_gap = if stars >= 6.2 { 75 } else { 125 };
    let max_chord = ((keys as f64 * if stars >= 7.0 { 0.85 } else { 0.75 }).round() as usize)
        .clamp(2, k_usize.saturating_sub(1).max(2));

    let mut per_col: Vec<Vec<(i32, i32)>> = vec![vec![]; k_usize];
    for o in &bm.objects {
        per_col[o.column(keys) as usize].push((o.time, o.end().max(o.time)));
    }
    for v in &mut per_col {
        v.sort_unstable();
    }

    let is_free = |per_col: &[Vec<(i32, i32)>], c: usize, t: i32, need_gap: i32| -> Option<i32> {
        let col = &per_col[c];
        let idx = col.partition_point(|&(s, _)| s <= t);
        if idx > 0 {
            let (ps, pe) = col[idx - 1];
            if t < pe + need_gap || ps == t {
                return None;
            }
        }
        if let Some(&(ns, _)) = col.get(idx)
            && ns < t + need_gap
        {
            return None;
        }
        let prev_g = idx.checked_sub(1).map_or(10_000, |k| t - col[k].1);
        let next_g = col.get(idx).map_or(10_000, |&(ns, _)| ns - t);
        Some(prev_g.min(next_g))
    };

    // 1. 既存の時刻に同時押しを足す候補（強い音・隙間の広い鍵を優先）
    let mut rows: Vec<(i32, usize)> = Vec::new();
    let mut i = 0;
    while i < bm.objects.len() {
        let t = bm.objects[i].time;
        let n = bm.objects[i..].iter().take_while(|o| o.time == t).count();
        rows.push((t, n));
        i += n;
    }
    let mut raw_chords: Vec<(f64, i32, usize, i32)> = Vec::new();
    for &(t, n) in &rows {
        if n >= max_chord {
            continue;
        }
        let p = sound_power(&sound, t) as f64;
        for c in 0..k_usize {
            if let Some(gap) = is_free(&per_col, c, t, jack_gap) {
                let score = p * 10.0 + (gap.min(500) as f64) * 0.01 - n as f64 * 0.8;
                raw_chords.push((score, t, c, n as i32));
            }
        }
    }
    raw_chords.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));

    let mut work_col = per_col.clone();
    let mut row_count: std::collections::HashMap<i32, usize> = rows.iter().copied().collect();
    let mut chord_cands: Vec<(i32, usize)> = Vec::new();
    for &(_, t, c, _) in &raw_chords {
        let cur = row_count.get(&t).copied().unwrap_or(0);
        if cur >= max_chord {
            continue;
        }
        if is_free(&work_col, c, t, jack_gap).is_some() {
            let pos = work_col[c].partition_point(|&(s, _)| s <= t);
            work_col[c].insert(pos, (t, t));
            row_count.insert(t, cur + 1);
            chord_cands.push((t, c));
        }
    }

    // 2. 同時押しだけでは届かない場合に、鳴っている区間の 1/2・1 拍の隙間を 1/4・1/2 拍の流れで補う候補
    let mut powers: Vec<f32> = rows.iter().map(|&(t, _)| sound_power(&sound, t)).collect();
    powers.sort_by(f32::total_cmp);
    let mid_pow = powers.get(powers.len() / 3).copied().unwrap_or(0.0);
    let stream_width = if stars >= 6.8 { 2 } else { 1 };
    let mut raw_streams: Vec<(f32, i32, usize)> = Vec::new();
    for w in rows.windows(2) {
        let (t0, t1) = (w[0].0, w[1].0);
        let beat = bm.red_at(t0 as f64).beat_length;
        let dt = (t1 - t0) as f64;
        if !(0.42 * beat..=1.1 * beat).contains(&dt) {
            continue;
        }
        let mid = (t0 + t1) / 2;
        let p = sound_power(&sound, mid);
        if p < mid_pow {
            continue;
        }
        let mut choices: Vec<(i32, usize)> =
            (0..k_usize).filter_map(|c| is_free(&work_col, c, mid, min_gap).map(|g| (g, c))).collect();
        choices.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        for &(_, c) in choices.iter().take(stream_width) {
            let pos = work_col[c].partition_point(|&(s, _)| s <= mid);
            work_col[c].insert(pos, (mid, mid));
            raw_streams.push((p, mid, c));
        }
    }
    raw_streams.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));

    let mut all_cands: Vec<(i32, usize)> = chord_cands;
    all_cands.extend(raw_streams.into_iter().map(|(_, t, c)| (t, c)));
    if all_cands.is_empty() {
        return Ok(None);
    }

    let with_extra = |n: usize| -> Result<(Beatmap, f64)> {
        let mut objects = bm.objects.clone();
        for &(t, c) in &all_cands[..n] {
            objects.push(HitObject::circle(t, column_x(c as i32, keys), 192));
        }
        objects.sort_by_key(|o| (o.time, o.x));
        let cand = Beatmap { objects, ..bm.clone() };
        let got = check::stars(&cand)?;
        Ok((cand, got))
    };

    let top = with_extra(all_cands.len())?;
    if top.1 <= before + 0.05 {
        return Ok(None);
    }
    if top.1 <= stars {
        return Ok(Some(top));
    }

    let (mut lo, mut hi) = (0usize, all_cands.len());
    let mut best = (bm.clone(), before);
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        let now = with_extra(mid)?;
        if (now.1 - stars).abs() < (best.1 - stars).abs() {
            best = now.clone();
        }
        if now.1 < stars {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok((best.1 > before + 0.05).then_some(best))
}

/// ★が狙いより高いとき、同時押しを弱い音から減らして近づける。どの時刻にも1つは残すので、リズムは変わらない。
/// 減らした譜面とその★を返す。減らす必要がないか、減らせないなら None。
pub fn ease(bm: &Beatmap, stars: f64, f: &Features) -> Result<Option<(Beatmap, f64)>> {
    let Some(keys) = bm.keys() else { return Ok(None) };
    let before = check::stars(bm)?;
    if before <= stars {
        return Ok(None);
    }
    let sound = f.mix();
    let power = |ms: i32| sound_power(&sound, ms);
    let o = &bm.objects;
    // 同じ鍵を前に押してからの間。短いものほど、除くと押しやすくなる
    let mut last = vec![i32::MIN / 2; keys as usize];
    let gaps: Vec<i32> = o
        .iter()
        .map(|o| o.time - std::mem::replace(&mut last[o.column(keys) as usize], o.end().max(o.time)))
        .collect();
    let mut weak = vec![];
    let mut i = 0;
    while i < o.len() {
        let n = o[i..].iter().take_while(|x| x.time == o[i].time).count();
        let mut taps: Vec<usize> = (i..i + n).filter(|k| o[*k].kind == Kind::Circle).collect();
        taps.sort_by_key(|k| (gaps[*k], *k));
        let p = power(o[i].time) as f64;
        // 多く重なっているものほど先に減らす
        weak.extend(taps.iter().take(n - 1).enumerate().map(|(k, j)| (p / (n - k) as f64, *j, i)));
        i += n;
    }
    weak.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let without = |count: usize| -> Result<(Beatmap, f64)> {
        let mut objects = o.clone();
        let mut gone = vec![false; o.len()];
        weak[..count].iter().for_each(|w| gone[w.1] = true);
        for w in &weak[..count] {
            // 除いたノーツの音は、一緒に押すノーツに移す
            let to = (w.2..).find(|k| !gone[*k]).unwrap();
            objects[to].hitsound |= o[w.1].hitsound;
            objects[to].new_combo |= o[w.1].new_combo;
        }
        let mut gone = gone.iter();
        objects.retain(|_| !gone.next().unwrap());
        let bm = Beatmap { objects, ..bm.clone() };
        let got = check::stars(&bm)?;
        Ok((bm, got))
    };
    let (mut few, mut many) = (0, weak.len().min((o.len() as f64 * MOST_EASED) as usize));
    if many == 0 {
        return Ok(None);
    }
    let mut best = without(many)?;
    if best.1 < stars {
        while many - few > 1 {
            let mid = (few + many) / 2;
            let now = without(mid)?;
            if now.1 > stars {
                few = mid
            } else {
                many = mid
            }
            if (now.1 - stars).abs() < (best.1 - stars).abs() {
                best = now;
            }
        }
    }
    // 1つ減らしただけで行き過ぎるなら、減らさない
    Ok(Some(best).filter(|b| (b.1 - stars).abs() < before - stars))
}

/// 割合が `share` になるまで、次に同じ鍵を押すまで間がある音を長押しにする。ほかの鍵は叩き続けてよい。
fn add_holds(objects: &mut [HitObject], g: &Grid, power: &[f32], keys: i32, share: f64) {
    let ticks: Vec<i32> = g.times.iter().map(|t| (t * 1000.0).round_ties_even() as i32).collect();
    let mut next = vec![i32::MAX; keys as usize];
    let mut able = vec![];
    for (i, o) in objects.iter().enumerate().rev() {
        let k = ticks.partition_point(|t| *t < o.time).min(ticks.len() - 1);
        let beat = g.beat[k] * 1000.0;
        let c = o.column(keys) as usize;
        // 離してから押し直すまでに、4分の1拍はあける。長くても1拍まで
        let room = (next[c] as f64 - (beat / 4.0).max(RELEASE * 1000.0)).min(o.time as f64 + beat) + 2.0;
        let end = ticks[ticks.partition_point(|t| *t as f64 <= room) - 1];
        next[c] = o.time;
        let beats = (end - o.time) as f64 / beat;
        if o.kind != Kind::Hold && end - o.time >= 100 && beats > 0.24 {
            able.push((power[k] as f64 * beats.sqrt(), i, end));
        }
    }
    let held = objects.iter().filter(|o| o.kind == Kind::Hold).count();
    let want = (objects.len() as f64 * share).round() as usize;
    able.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    for &(_, i, end) in able.iter().take(want.saturating_sub(held)) {
        (objects[i].kind, objects[i].end_time) = (Kind::Hold, end);
    }
}

/// 叩く目盛りごとに、同時に押す数。強い音ほど多くする。
fn chord_sizes(labels: &[u8], g: &Grid, power: &[f32], want: usize, keys: i32) -> Vec<u8> {
    let rows: Vec<usize> = (0..labels.len()).filter(|&i| is_hit(labels[i])).collect();
    let most = (keys as f64 * 0.6).ceil() as u8;
    let top = quantile(&rows.iter().map(|&i| power[i]).collect::<Vec<_>>(), 0.9) as f32;
    let roomy = rows.len() * keys as usize / 2;
    let short = want > roomy * 9 / 10;
    let mut order: Vec<(f32, usize)> = vec![];
    for (r, &i) in rows.iter().enumerate() {
        // 前後が詰まっている所では、押し直しが要らない数までにする（それで足りなければ1つ増やす）
        let near = |j: Option<&usize>| j.is_some_and(|&j| (g.times[j] - g.times[i]).abs() < 0.13);
        let tight = near(r.checked_sub(1).and_then(|k| rows.get(k))) || near(rows.get(r + 1));
        let limit = if tight { (keys / 2) as u8 + short as u8 } else { most };
        order.extend((1..limit).map(|n| (power[i] / top.max(1e-6) - 0.45 * n as f32, i)));
    }
    order.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let mut out = vec![0; labels.len()];
    rows.iter().for_each(|&i| out[i] = 1);
    order.iter().take(want.saturating_sub(rows.len())).for_each(|o| out[o.1] += 1);
    out
}

/// 1小節ごとに変える、鍵の動き方
#[derive(Clone, Copy)]
enum Motion {
    /// 隣へ順に進む (+1 / -1)
    Stairs(i32),
    /// 左右の手で交互に
    Trill,
    Free,
}

/// 鍵を割り当てる。
fn arrange(
    labels: &[u8],
    sizes: &[u8],
    g: &Grid,
    song: &Song,
    keys: i32,
    stars: f64,
    seed: u64,
) -> Vec<HitObject> {
    let n = keys as usize;
    let ms = |t: f64| (t * 1000.0).round_ties_even() as i32;
    // 同じ鍵の連打は、難しいほど速くても許す
    let jack = interp(stars, &[1.5, 3.0, 5.0, 7.0], &[0.45, 0.3, 0.2, 0.15]);
    let mut out = vec![];
    let mut free = vec![f64::MIN; n]; // 最後に離した時刻
    let mut used = vec![0usize; n]; // これまでに使った回数
    let mut last: Vec<usize> = vec![];
    let (mut at, mut motion) = (0i32, Motion::Free);
    let mut rng = fastrand::Rng::with_seed(seed);
    let mut bar = usize::MAX;
    let bar_ticks = crate::analysis::METER * g.div;
    for i in (0..labels.len()).filter(|&i| is_hit(labels[i])) {
        let (t, beat) = (g.times[i], g.beat[i]);
        let now = (i + g.pos[0]) / bar_ticks;
        if now != bar {
            bar = now;
            // 4小節のうち1・3小節目を同じ動きにして、繰り返しを感じられるようにする
            let part = (bar / 8 * 4 + [0, 1, 0, 2][bar % 4]) as u64;
            rng = fastrand::Rng::with_seed(seed.wrapping_mul(31).wrapping_add(part));
            motion = match rng.u8(..10) {
                0..=2 => Motion::Stairs(1),
                3..=5 => Motion::Stairs(-1),
                6..=7 => Motion::Trill,
                _ => Motion::Free,
            };
        }
        let left = |c: usize| (c as f64 + 0.5) < n as f64 / 2.0;
        let aim = match motion {
            Motion::Stairs(d) => Some((at + d).rem_euclid(keys) as usize),
            _ => None,
        };
        let mean_used = used.iter().sum::<usize>() as f64 / n as f64;
        let mut score: Vec<(f64, usize)> = (0..n)
            .filter(|&c| t - free[c] >= RELEASE)
            .map(|c| {
                let mut s = rng.f64() * 0.6 - (used[c] as f64 - mean_used) * 0.06;
                if t - free[c] < jack {
                    s -= 4.0 * (1.0 - (t - free[c]) / jack) + 1.0;
                }
                if aim == Some(c) {
                    s += 1.5;
                }
                // 片手に偏らないよう、直前と反対の手を少し優先する
                let one_hand = !last.is_empty() && last.iter().all(|l| left(*l) == left(last[0]));
                if one_hand && left(c) != left(last[0]) {
                    s += if matches!(motion, Motion::Trill) { 1.2 } else { 0.3 };
                }
                (s, c)
            })
            .collect();
        let mut chosen: Vec<usize> = vec![];
        for _ in 0..sizes[i] {
            // 1つ選ぶたびに、もう押す手とは反対の手を選びやすくする
            let side = chosen.iter().map(|c| if left(*c) { 1 } else { -1 }).sum::<i32>();
            let tilt = |c: usize| if left(c) { -side as f64 } else { side as f64 } * 0.8;
            let Some(k) = (0..score.len()).max_by(|a, b| {
                (score[*a].0 + tilt(score[*a].1)).total_cmp(&(score[*b].0 + tilt(score[*b].1)))
            }) else {
                break;
            };
            // 2つ目からは、無理な連打になる鍵まで使って数をそろえなくてよい
            if !chosen.is_empty() && score[k].0 < -2.0 {
                break;
            }
            chosen.push(score.swap_remove(k).1);
        }
        let Some(&first) = chosen.first() else { continue };
        at = first as i32;
        let end = (labels[i] == HEAD)
            .then(|| i + labels[i..].iter().position(|l| *l == TAIL).expect("閉じていない長押し"))
            .map(|j| g.times[j])
            .filter(|e| e - t >= (beat / 4.0).max(0.1) - 1e-6);
        for (k, &c) in chosen.iter().enumerate() {
            let mut o = HitObject::circle(ms(t), column_x(c as i32, keys), 192);
            free[c] = t;
            if let (0, Some(e)) = (k, end) {
                (o.kind, o.end_time) = (Kind::Hold, ms(e));
                free[c] = e;
            }
            if k == 0 {
                if g.pos[i].is_multiple_of(g.div) && (g.pos[i] / g.div) % 2 == 1 && stars > 1.9 {
                    o.hitsound |= CLAP;
                }
                if song.kiai.iter().any(|q| (q.0 - t).abs() < 0.02) {
                    o.hitsound |= FINISH;
                }
            }
            used[c] += 1;
            out.push(o);
        }
        last = chosen;
    }
    out.sort_by_key(|o| (o.time, o.x));
    out
}

/// mania では、赤線の拍が変わるとノーツの流れる速さも変わる。いちばん長い区間の速さにそろえる。
pub fn even_scroll(bm: &mut Beatmap) {
    let last = bm.objects.last().map_or(0.0, |o| o.time as f64);
    let reds: Vec<(f64, f64)> =
        bm.timing.iter().filter(|p| p.uninherited).map(|p| (p.time, p.beat_length)).collect();
    let length = |k: usize| reds.get(k + 1).map_or(last, |r| r.0) - reds[k].0;
    let Some(main) = (0..reds.len()).max_by(|a, b| length(*a).total_cmp(&length(*b))) else { return };
    let main = reds[main].1;
    let mut beat = main;
    let mut out: Vec<TimingPoint> = vec![];
    for mut p in std::mem::take(&mut bm.timing) {
        if p.uninherited {
            beat = p.beat_length;
            let green = TimingPoint { uninherited: false, beat_length: -100.0 * main / beat, ..p.clone() };
            out.push(p);
            if (main / beat - 1.0).abs() > 0.002 {
                out.push(green);
            }
        } else {
            p.beat_length = -100.0 * main / beat;
            // 同じ時刻に足したものは置き換える
            out.pop_if(|l| !l.uninherited && l.time == p.time);
            out.push(p);
        }
    }
    bm.timing = out;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::{click_song, extract};
    use crate::generate::{Engine, Hints};
    use crate::osufile::Mode;

    #[test]
    fn makes_clean_maps() {
        let s = Song::from_features(extract(&click_song(150.0, 0.2, 60.0)), Hints::default()).unwrap();
        for keys in [4, 7] {
            for stars in [1.5, 3.0, 4.5] {
                let opt = Options { engine: Engine::Rule, mode: Mode::Mania(keys), ..Default::default() };
                let m = make_map(&s, keys, stars, &opt, &|_| {}).unwrap();
                assert!(m.issues.is_empty(), "{keys}K {stars}: {:?}", m.issues);
                assert!((m.stars - stars).abs() < 0.3, "{keys}K {stars}: {}", m.stars);
                let b = &m.beatmap;
                assert_eq!(b.keys(), Some(keys as i32));
                let mut count = vec![0; keys as usize];
                b.objects.iter().for_each(|o| count[o.column(keys as i32) as usize] += 1);
                let (lo, hi) = (count.iter().min().unwrap(), count.iter().max().unwrap());
                assert!(hi < &(lo * 2), "{keys}K {stars} の偏り: {count:?}");
                let held = b.objects.iter().filter(|o| o.kind == Kind::Hold).count();
                let held = held as f64 / b.objects.len() as f64;
                assert!((held - HOLDS).abs() < 0.03, "{keys}K {stars} の長押し: {held}");
                assert_eq!(make_map(&s, keys, stars, &opt, &|_| {}).unwrap().beatmap.dumps(), b.dumps());
            }
        }
    }

    #[test]
    fn eases_by_thinning_chords() {
        let s = Song::from_features(extract(&click_song(150.0, 0.2, 60.0)), Hints::default()).unwrap();
        let opt = Options { engine: Engine::Rule, mode: Mode::Mania(7), ..Default::default() };
        let m = make_map(&s, 7, 4.5, &opt, &|_| {}).unwrap();
        let (b, got) = ease(&m.beatmap, 4.1, &s.features).unwrap().unwrap();
        assert!((got - 4.1).abs() < 0.1, "{got}");
        assert_eq!(check::stars(&b).unwrap(), got);
        let times = |b: &Beatmap| {
            let mut v: Vec<_> = b.objects.iter().map(|o| o.time).collect();
            v.dedup();
            v
        };
        assert_eq!(times(&b), times(&m.beatmap), "リズムは変わらない");
        let old = &m.beatmap.objects;
        assert!(b.objects.len() < old.len());
        assert!(
            b.objects.iter().all(|o| old.iter().any(|x| (x.time, x.x, x.end()) == (o.time, o.x, o.end())))
        );
        // 狙いより低いものには触らない。遠すぎる狙いでも、減らしすぎない
        assert!(ease(&m.beatmap, 5.0, &s.features).unwrap().is_none());
        // 減らしてかえって遠くなるなら、減らさない
        for off in [0.001, 0.003, 0.01] {
            let eased = ease(&m.beatmap, m.stars - off, &s.features).unwrap();
            assert!(eased.is_none_or(|(_, got)| (got - m.stars + off).abs() < off));
        }
        let (b, _) = ease(&m.beatmap, 1.0, &s.features).unwrap().unwrap();
        assert!(b.objects.len() as f64 >= old.len() as f64 * (1.0 - MOST_EASED));

        // 低い目標に届いていないときは同時押し・1/4拍補間で引き上げられる
        let low = ease(&m.beatmap, 2.5, &s.features).unwrap().unwrap();
        let high = match_stars(&low.0, 5.2, &s.features).unwrap().unwrap();
        assert!(high.1 > low.1 + 1.0, "{} -> {}", low.1, high.1);
        assert!(check::problems(&high.0, s.features.duration * 1000.0).is_empty());
    }

    #[test]
    fn scroll_stays_even() {
        let red = |t, b| TimingPoint::red(t, b, 4);
        let kiai = TimingPoint { uninherited: false, kiai: true, ..red(6000.0, -100.0) };
        let mut m = Beatmap {
            timing: vec![red(0.0, 400.0), red(5000.0, 200.0), kiai, red(8000.0, 400.0)],
            objects: vec![HitObject::circle(30_000, 64, 192)],
            ..Default::default()
        };
        even_scroll(&mut m);
        // 流れる速さ = 緑線の倍率 / 1拍の長さ
        for t in [100.0, 5000.0, 6500.0, 9000.0] {
            let speed = m.sv_at(t) / m.red_at(t).beat_length;
            assert!((speed * 400.0 - 1.0).abs() < 1e-9, "{t}: {speed}");
        }
        assert!(m.timing.iter().any(|p| p.kiai));
    }
}
