//! どの瞬間に何を置くか。1拍を4 (または3) 等分した目盛りに、ラベルを1つずつ割り当てる。

use std::sync::OnceLock;

use ndarray::{Array1, Array2, Array3, Axis, s};

use crate::analysis::{FPS, Features, METER, Tempo};
use crate::math::*;
use crate::npz::Npz;

pub const NONE: u8 = 0;
pub const CIRCLE: u8 = 1;
pub const HEAD: u8 = 2;
pub const HOLD: u8 = 3;
pub const REPEAT: u8 = 4;
pub const TAIL: u8 = 5;
const N_LABELS: usize = 6;
/// 直前のラベルをいくつ見るか
const HISTORY: usize = 16;

pub struct Grid {
    /// 秒
    pub times: Vec<f64>,
    /// 小節内の位置 (0 .. 4*div-1)
    pub pos: Vec<usize>,
    /// その場の1拍の長さ(秒)
    pub beat: Vec<f64>,
    pub div: usize,
}

impl Grid {
    pub fn new(tempo: &Tempo, start: f64, end: f64, div: usize) -> Self {
        let mut g = Self { times: vec![], pos: vec![], beat: vec![], div };
        for (i, s) in tempo.segments.iter().enumerate() {
            let step = s.beat_length / div as f64;
            let a = if i == 0 { start } else { s.time - 1e-6 };
            let b = tempo.segments.get(i + 1).map_or(end, |n| n.time - step * 0.5);
            let first = ((a - s.time) / step - 1e-6).ceil() as i64;
            let last = ((b - s.time) / step + 1e-6).floor() as i64;
            for k in first..=last {
                g.times.push(s.time + k as f64 * step);
                g.pos.push(k.rem_euclid((METER * div) as i64) as usize);
                g.beat.push(s.beat_length);
            }
        }
        g
    }

    pub fn len(&self) -> usize {
        self.times.len()
    }

    pub fn is_empty(&self) -> bool {
        self.times.is_empty()
    }

    /// 拍を4等分したときの位置 (0..4)。3等分の目盛りは近い所に寄せる
    fn quarter(&self, i: usize) -> usize {
        ((self.pos[i] % self.div) as f64 * 4.0 / self.div as f64).round_ties_even() as usize
    }
}

/// 跳ねるリズム(3連)の曲かどうか。1/3 の位置が 1/4・1/2 よりはっきり強いときだけ 3。
pub fn choose_div(f: &Features, tempo: &Tempo) -> usize {
    let env = local_max(&f.mix().iter().map(|v| v.min(8.0)).collect::<Vec<_>>(), 5);
    let beats = tempo.beats(f.duration - 1.0);
    let level = |q: f64| {
        let v: Vec<f32> = beats
            .windows(2)
            .map(|w| env[clamp_index(((w[0] + (w[1] - w[0]) * q) * FPS).round_ties_even(), env.len())])
            .collect();
        mean(&v)
    };
    if level(2.0 / 3.0) > 1.12 * level(0.5).max(level(0.75)) { 3 } else { 4 }
}

// ---- 入力の特徴 ---------------------------------------------------------------

/// 目盛りごとに: 帯域ごとの打点4つ, 周辺平均との差, 音量, 音量の変化。
fn tick_features(f: &Features, g: &Grid) -> Vec<[f32; 7]> {
    let n = f.frames();
    let at: Vec<usize> = g.times.iter().map(|t| clamp_index((t * FPS).round_ties_even(), n)).collect();
    let mut out = vec![[0.0f32; 7]; at.len()];
    for (b, band) in f.onset.iter().enumerate() {
        let env = local_max(band, 7);
        let v: Vec<f32> = at.iter().map(|&i| env[i].clamp(0.0, 25.0).sqrt()).collect();
        let top = quantile(&v, 0.9) as f32 + 1e-6;
        out.iter_mut().zip(&v).for_each(|(o, v)| o[b] = v / top);
    }
    let mix: Vec<f32> = out.iter().map(|o| o[..4].iter().sum::<f32>() / 4.0).collect();
    let top = quantile(&f.loud, 0.95) as f32;
    let last = mix.len() as isize - 1;
    for (i, o) in out.iter_mut().enumerate() {
        let near: f32 = (-16..=16).map(|k| mix[(i as isize + k).clamp(0, last) as usize]).sum();
        o[4] = mix[i] - near / 33.0;
        o[5] = ((f.loud[at[i]] - top) / 20.0).clamp(-3.0, 1.0);
        let (a, b) = (at[i].saturating_sub(6), (at[i] + 20).min(n - 1));
        o[6] = ((f.loud[b] - f.loud[a]) / 10.0).clamp(-2.0, 2.0);
    }
    out
}

/// 直前ラベル以外の、あらかじめ計算できる入力 (目盛り, 32)。
pub fn static_inputs(f: &Features, g: &Grid, stars: f64) -> Array2<f32> {
    let level = (stars / 5.0) as f32;
    let mut x = Array2::zeros((g.len(), 32));
    for (i, t) in tick_features(f, g).iter().enumerate() {
        let mut r = x.row_mut(i);
        for (k, v) in t.iter().enumerate() {
            r[k] = *v;
        }
        let pos = (g.pos[i] as f64 * 4.0 / g.div as f64).round_ties_even() as usize % 16;
        r[7 + pos] = 1.0;
        let tick_ms = (g.beat[i] / g.div as f64 * 1000.0) as f32;
        r[23] = level;
        r[24] = tick_ms / 100.0;
        r[25] = 100.0 / tick_ms;
        r[26] = (g.div == 3) as u8 as f32;
        if pos % 4 == 0 {
            r[27 + pos / 4] = level;
        }
        r[31] = level * t[4];
    }
    x
}

// ---- 学習モデル ---------------------------------------------------------------

struct Model {
    inp: (Array2<f32>, Array1<f32>),
    conv: Vec<(Array3<f32>, Array1<f32>)>,
    audio: (Array2<f32>, Array1<f32>),
    mix: (Array2<f32>, Array1<f32>),
    out: (Array2<f32>, Array1<f32>),
}

fn model() -> &'static Model {
    static M: OnceLock<Model> = OnceLock::new();
    M.get_or_init(|| {
        let raw: &[u8] = include_bytes!("../data/rhythm.npz");
        let mut z = Npz::read(std::io::Cursor::new(raw)).expect("リズムモデル");
        let mut get = |name: String| {
            let a = z.take(&name).expect("リズムモデルの中身");
            (a.shape.clone(), a.f32())
        };
        let mut layer = |name: &str| {
            let (s, w) = get(format!("{name}.weight"));
            let w = Array2::from_shape_vec((s[0], s[1..].iter().product()), w).unwrap();
            (w, Array1::from(get(format!("{name}.bias")).1))
        };
        let conv = (0..4)
            .map(|i| {
                let (w, b) = layer(&format!("conv.{i}"));
                let (o, k) = w.dim();
                (w.into_shape_with_order((o, k / 5, 5)).unwrap(), b)
            })
            .collect();
        Model { inp: layer("inp"), conv, audio: layer("audio"), mix: layer("mix"), out: layer("out") }
    })
}

fn encode(m: &Model, x: &Array2<f32>) -> Array2<f32> {
    let mut h = x.dot(&m.inp.0.t()) + &m.inp.1;
    h.mapv_inplace(|v| v.max(0.0));
    let (n, ch) = h.dim();
    for ((w, b), dil) in m.conv.iter().zip([1, 2, 4, 8]) {
        let mut p = Array2::zeros((n + 4 * dil, ch));
        p.slice_mut(s![2 * dil..2 * dil + n, ..]).assign(&h);
        let mut y = Array2::<f32>::zeros((n, ch)) + b;
        for k in 0..5 {
            y += &p.slice(s![k * dil..k * dil + n, ..]).dot(&w.index_axis(Axis(2), k).t());
        }
        h.zip_mut_with(&y, |a, v| *a += v.max(0.0));
    }
    h
}

/// 低い難易度では、ノーツの間隔に下限を設ける。
fn min_gap_ticks(g: &Grid, stars: f64) -> usize {
    let gap = interp(stars, &[1.2, 2.0, 2.8, 3.6], &[0.5, 0.3, 0.17, 0.0]);
    ((gap / (median(&g.beat) / g.div as f64) - 1e-6).ceil() as usize).max(1)
}

/// 点の高い順に、gap 目盛り以上あけて want 個選ぶ。
///
/// block を渡すと、その長さの区間ごとに平均の4割を先に確保する。静かな所が長く空くのを防ぐため。
pub fn pick(score: &[f32], want: usize, gap: usize, block: usize) -> Vec<bool> {
    let n = score.len();
    let mut chosen = vec![false; n];
    let mut take = |range: std::ops::Range<usize>, want: usize| {
        let mut order: Vec<usize> = range.filter(|&i| score[i].is_finite()).collect();
        order.sort_by(|&a, &b| score[b].total_cmp(&score[a]));
        let mut got = 0;
        for i in order {
            if got >= want {
                break;
            }
            if !chosen[(i + 1).saturating_sub(gap)..(i + gap).min(n)].contains(&true) {
                chosen[i] = true;
                got += 1;
            }
        }
        got
    };
    let mut left = want;
    if block > 0 {
        let usable = |r: std::ops::Range<usize>| score[r].iter().filter(|v| v.is_finite()).count();
        let rate = 0.4 * want as f64 / usable(0..n).max(1) as f64;
        for a in (0..n).step_by(block) {
            let r = a..(a + block).min(n);
            left -= take(r.clone(), (rate * usable(r) as f64).round_ties_even() as usize).min(left);
        }
    }
    take(0..n, left);
    chosen
}

/// 学習モデルを1曲・1難易度に当てはめたもの。密度を変えて何度でも引ける。
pub struct Listener {
    /// 音だけから見た「叩く」確率(対数)
    hit: Vec<f32>,
    base: Array2<f32>,
    gap: usize,
    div: usize,
}

impl Listener {
    pub fn new(f: &Features, g: &Grid, stars: f64) -> Self {
        let m = model();
        let h = encode(m, &static_inputs(f, g, stars));
        let heard = h.dot(&m.audio.0.t()) + &m.audio.1;
        let hit = heard
            .rows()
            .into_iter()
            .map(|r| {
                let top = r.fold(f32::MIN, |a, &b| a.max(b));
                let e = |k: u8| (r[k as usize] - top).exp();
                (e(CIRCLE) + e(HEAD)).ln() - (0..N_LABELS as u8).map(e).sum::<f32>().ln()
            })
            .collect();
        let base = h.dot(&m.mix.0.slice(s![.., ..h.ncols()]).t()) + &m.mix.1;
        Self { hit, base, gap: min_gap_ticks(g, stars), div: g.div }
    }

    pub fn choose(&self, count: usize, active: Option<&[bool]>) -> Vec<bool> {
        pick(&masked(&self.hit, active), count, self.gap, 8 * self.div)
    }

    /// 叩く位置を固定したまま、円・スライダー・長さを直前の並びから決める。
    pub fn label(&self, hits: &[bool], seed: u64, slider_bias: f32, active: &[bool]) -> Vec<u8> {
        const TEMPERATURE: f32 = 0.4;
        let m = model();
        let (n, ch) = (hits.len(), m.inp.1.len());
        let history = m.mix.0.slice(s![.., ch..]);
        // (直前からの距離, ラベル) → 重み。続けて足せるよう並べ直す
        let history = history.t().as_standard_layout().into_owned();
        let mut rng = fastrand::Rng::with_seed(seed);
        let mut out = vec![NONE; n];
        let mut v = vec![0.0f32; self.base.ncols()];
        for i in 0..n {
            let noise: [f32; N_LABELS] =
                std::array::from_fn(|_| -TEMPERATURE * (-(rng.f32().max(1e-12)).ln()).max(1e-12).ln());
            let opened = i > 0 && matches!(out[i - 1], HEAD | HOLD | REPEAT);
            // 次の目盛りを叩く / 休むなら、スライダーはここまでに閉じる
            let blocked = i + 1 >= n || hits[i + 1] || !active[i + 1];
            let ok: &[u8] = match (hits[i], opened, blocked) {
                (true, _, true) => &[CIRCLE],
                (true, _, false) => &[CIRCLE, HEAD],
                (false, true, true) => &[TAIL],
                (false, true, false) => &[HOLD, REPEAT, TAIL],
                (false, false, _) => continue,
            };
            if ok.len() == 1 {
                out[i] = ok[0];
                continue;
            }
            v.copy_from_slice(self.base.row(i).as_slice().unwrap());
            for k in 0..HISTORY.min(i) {
                let w = history.row(k * N_LABELS + out[i - 1 - k] as usize);
                v.iter_mut().zip(w.as_slice().unwrap()).for_each(|(a, b)| *a += b);
            }
            let score = |c: u8| {
                let k = c as usize;
                let s: f32 = v.iter().zip(m.out.0.row(k)).map(|(a, w)| a.max(0.0) * w).sum();
                s + m.out.1[k] + noise[k] + if c == HEAD { slider_bias } else { 0.0 }
            };
            out[i] = ok.iter().copied().max_by(|&a, &b| score(a).total_cmp(&score(b))).unwrap();
        }
        out
    }
}

fn masked(score: &[f32], active: Option<&[bool]>) -> Vec<f32> {
    match active {
        Some(a) => score.iter().zip(a).map(|(s, a)| if *a { *s } else { f32::NEG_INFINITY }).collect(),
        None => score.to_vec(),
    }
}

// ---- ルール版 -----------------------------------------------------------------

/// ★に対する 1 秒あたりのノーツ数の目安（実譜面の中央値に合わせた式）。
pub fn target_density(stars: f64) -> f64 {
    -0.2 + 0.786 * stars
}

fn onset(x: &[f32; 7]) -> f32 {
    0.9 * x[0] + 0.7 * x[1] + x[2] + 0.5 * x[3]
}

/// 目盛りごとの音の強さ。拍の頭は少し強いとみなす。
pub fn strength(f: &Features, g: &Grid) -> Vec<f32> {
    let weight = [0.8, 0.0, 0.3, 0.0];
    let bar = |i: usize| if g.pos[i] == 0 { 0.5 } else { 0.0 };
    tick_features(f, g).iter().enumerate().map(|(i, x)| onset(x) + weight[g.quarter(i)] + bar(i)).collect()
}

/// 学習なし。打点の強さと拍の重みだけで選ぶ。
pub fn by_rules(f: &Features, g: &Grid, stars: f64, count: usize, active: Option<&[bool]>) -> Vec<u8> {
    by_rules_apart(f, g, stars, count, active, min_gap_ticks(g, stars))
}

/// gap は、ノーツの間にあける目盛りの数。
pub fn by_rules_apart(
    f: &Features,
    g: &Grid,
    stars: f64,
    count: usize,
    active: Option<&[bool]>,
    gap: usize,
) -> Vec<u8> {
    let x = tick_features(f, g);
    let quarter = interp(stars, &[3.0, 6.0], &[-0.35, 0.15]) as f32; // 難しいほど 1/4 も使う
    let metric = [1.1, quarter, 0.55, quarter];
    let score: Vec<f32> = x
        .iter()
        .enumerate()
        .map(|(i, x)| onset(x) + metric[g.quarter(i)] + if g.pos[i] == 0 { 0.3 } else { 0.0 } + 0.8 * x[5])
        .collect();
    let chosen = pick(&masked(&score, active), count, gap, 8 * g.div);
    let mut out: Vec<u8> = chosen.iter().map(|c| if *c { CIRCLE } else { NONE }).collect();
    // 間が 1/2 拍以上あき、音が伸びている所はスライダーでつなぐ
    let idx: Vec<usize> = (0..chosen.len()).filter(|&i| chosen[i]).collect();
    let mut k = 0;
    while k + 1 < idx.len() {
        let (a, b) = (idx[k], idx[k + 1]);
        let span = b - a;
        let strong = g.pos[a].is_multiple_of(g.div) || g.quarter(a) == 2;
        if (2..=g.div * 2).contains(&span) && strong && x[a][6] > -0.35 {
            let joined = !g.pos[b].is_multiple_of(g.div) && span <= g.div;
            let t = if joined { b } else { b - (span - 1).min(g.div / 2).max(1) };
            if t > a {
                out[a] = HEAD;
                out[a + 1..t].fill(HOLD);
                out[t] = TAIL;
            }
            k += if joined { 2 } else { 1 };
        } else {
            k += 1;
        }
    }
    out
}

pub fn is_hit(label: u8) -> bool {
    matches!(label, CIRCLE | HEAD)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::{Segment, click_song, extract};

    fn song() -> (Features, Grid) {
        let f = extract(&click_song(150.0, 0.2, 30.0));
        let t = Tempo { segments: vec![Segment { time: 0.2, beat_length: 0.4 }], steady: 1.0 };
        let g = Grid::new(&t, 0.0, 29.0, 4);
        (f, g)
    }

    #[test]
    fn grid_counts_from_the_bar() {
        let seg = |time, beat_length| Segment { time, beat_length };
        let g = Grid::new(&Tempo { segments: vec![seg(1.0, 0.4), seg(5.0, 0.5)], steady: 1.0 }, 0.0, 7.0, 4);
        assert!(g.times.windows(2).all(|w| w[1] > w[0] + 0.04));
        for (t, p) in [(1.0, 0), (0.9, 15), (5.0, 0), (5.5, 4)] {
            let i = g.times.iter().position(|v| (v - t).abs() < 1e-9).unwrap();
            assert_eq!(g.pos[i], p, "{t}");
        }
    }

    #[test]
    fn pick_keeps_the_gap() {
        let s = [5.0, 4.0, 3.0, f32::NEG_INFINITY, 2.0, 1.0];
        assert_eq!(pick(&s, 3, 2, 0), [true, false, true, false, true, false]);
        assert_eq!(pick(&s, 9, 1, 0).iter().filter(|v| **v).count(), 5);
    }

    #[test]
    fn labels_are_well_formed() {
        let (f, g) = song();
        let active = vec![true; g.len()];
        let m = Listener::new(&f, &g, 4.0);
        let hits = m.choose(90, None);
        assert_eq!(hits.iter().filter(|h| **h).count(), 90);
        for lab in [m.label(&hits, 1, 0.5, &active), by_rules(&f, &g, 4.0, 90, None)] {
            let mut open = false;
            for (i, &l) in lab.iter().enumerate() {
                match l {
                    HOLD | REPEAT => assert!(open, "{i}"),
                    TAIL => assert!(std::mem::take(&mut open), "{i}"),
                    _ => assert!(!open, "{i}"),
                }
                open |= l == HEAD;
            }
            assert!(!open && lab.contains(&HEAD) && lab.contains(&CIRCLE));
        }
    }
}
