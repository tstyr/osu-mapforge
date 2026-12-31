//! 曲の解析: 打点の強さ、BPM と拍の位置。

use std::f64::consts::TAU;

use rayon::prelude::*;
use realfft::RealFftPlanner;

use crate::math::*;

pub const SR: u32 = 22050;
const HOP: usize = 110;
pub const FPS: f64 = SR as f64 / HOP as f64;
const WIN: usize = 1024;
/// 低域(キック) / 中低域 / 中域(声・スネア) / 高域(ハット)
const BAND_EDGES: [f64; 5] = [30.0, 150.0, 500.0, 2500.0, 10000.0];
pub const BANDS: usize = 4;
/// 人の作った譜面は、検出した打点のピークより約 26ms 早い位置に置かれている（mp3 / ogg とも）。
/// scripts/evaluate.py で測った値。解析結果の時刻を全部この分だけ前へずらす
const LATENCY_FRAMES: usize = 5;
const MELS: usize = 40;
/// 和音・音色は 0.2 秒ごと
const BLOCK: usize = 40;

pub struct Features {
    /// 帯域ごとの立ち上がり。平均 1 前後
    pub onset: Vec<Vec<f32>>,
    /// 音量 dB
    pub loud: Vec<f32>,
    pub chroma: Vec<Vec<f32>>,
    pub timbre: Vec<Vec<f32>>,
    pub duration: f64,
}

impl Features {
    pub fn frames(&self) -> usize {
        self.loud.len()
    }

    pub fn mix(&self) -> Vec<f32> {
        (0..self.frames()).map(|i| self.onset.iter().map(|b| b[i]).sum::<f32>() / BANDS as f32).collect()
    }
}

pub fn extract(y: &[f32]) -> Features {
    let mut pad = vec![0.0f32; y.len() + WIN];
    pad[WIN / 2..WIN / 2 + y.len()].copy_from_slice(y);
    let n = 1 + (pad.len() - WIN) / HOP;
    let window: Vec<f32> = (0..WIN).map(|i| (0.5 - 0.5 * (TAU * i as f64 / WIN as f64).cos()) as f32).collect();
    let bins = WIN / 2 + 1;
    let freq = |i: usize| i as f64 * SR as f64 / WIN as f64;
    let edges: Vec<f64> = (0..=MELS).map(|i| 30.0 * (10000.0f64 / 30.0).powf(i as f64 / MELS as f64)).collect();
    let mel_bins: Vec<Vec<usize>> = edges
        .windows(2)
        .map(|e| {
            let v: Vec<usize> = (0..bins).filter(|&i| freq(i) >= e[0] && freq(i) < e[1]).collect();
            if !v.is_empty() {
                return v;
            }
            let c = (e[0] * e[1]).sqrt();
            vec![(0..bins).min_by(|&a, &b| (freq(a) - c).abs().total_cmp(&(freq(b) - c).abs())).unwrap()]
        })
        .collect();
    let notes: Vec<(usize, usize)> = (0..bins)
        .filter(|&i| freq(i) > 100.0 && freq(i) < 2000.0)
        .map(|i| (i, (12.0 * (freq(i) / 440.0).log2()).round_ties_even().rem_euclid(12.0) as usize))
        .collect();

    let fft = RealFftPlanner::<f32>::new().plan_fft_forward(WIN);
    let rows: Vec<([f32; MELS], [f32; 12], f32)> = (0..n)
        .into_par_iter()
        .with_min_len(256)
        .map_init(
            || (fft.make_input_vec(), fft.make_output_vec(), fft.make_scratch_vec(), vec![0.0f32; bins]),
            |(input, spec, scratch, mag), t| {
                for ((o, x), w) in input.iter_mut().zip(&pad[t * HOP..]).zip(&window) {
                    *o = x * w;
                }
                fft.process_with_scratch(input, spec, scratch).unwrap();
                mag.iter_mut().zip(spec.iter()).for_each(|(m, c)| *m = c.norm());
                let mut mel = [0.0; MELS];
                for (m, b) in mel.iter_mut().zip(&mel_bins) {
                    *m = b.iter().map(|&i| mag[i]).sum::<f32>() / b.len() as f32;
                }
                let mut ch = [0.0; 12];
                for &(i, k) in &notes {
                    ch[k] += mag[i];
                }
                (mel, ch, mag.iter().map(|m| m * m).sum::<f32>() / bins as f32)
            },
        )
        .collect();

    let all: Vec<f32> = rows.iter().flat_map(|r| r.0).collect();
    let top = quantile(&all, 0.95) as f32 + 1e-9;
    let logm: Vec<[f32; MELS]> = rows.iter().map(|r| r.0.map(|v| (100.0 * v / top).ln_1p())).collect();
    // 3フレーム(15ms)前の近傍最大値との差。ビブラートを打点と間違えにくい
    let centers: Vec<f64> = edges.windows(2).map(|e| (e[0] * e[1]).sqrt()).collect();
    let onset = BAND_EDGES
        .windows(2)
        .map(|b| {
            let ks: Vec<usize> = (0..MELS).filter(|&k| centers[k] >= b[0] && centers[k] < b[1]).collect();
            let mut v = vec![0.0f32; n];
            for t in 3..n {
                let old = &logm[t - 3];
                let s: f32 = ks
                    .iter()
                    .map(|&k| {
                        let prev = old[k].max(old[k.saturating_sub(1)]).max(old[(k + 1).min(MELS - 1)]);
                        (logm[t][k] - prev).max(0.0)
                    })
                    .sum();
                v[t] = s / ks.len() as f32;
            }
            let m = mean(&v) as f32 + 1e-6;
            v.iter_mut().for_each(|x| *x /= m);
            v.drain(..LATENCY_FRAMES);
            v.resize(n, 0.0);
            v
        })
        .collect();

    let blocks = n / BLOCK;
    let block_mean = |f: &dyn Fn(usize) -> f32| -> Vec<f32> {
        (0..blocks).map(|b| (0..BLOCK).map(|i| f(b * BLOCK + i)).sum::<f32>() / BLOCK as f32).collect()
    };
    let chroma = (0..12).map(|k| block_mean(&|t| rows[t].1[k])).collect();
    let timbre = (0..16).map(|k| block_mean(&|t| (logm[t][2 * k] + logm[t][2 * k + 1]) / 2.0)).collect();
    let power: Vec<f32> = rows.iter().map(|r| r.2).collect();
    let loud = smooth(&power, 20).iter().map(|v| 10.0 * (v.max(0.0) + 1e-10).log10()).collect();
    Features { onset, loud, chroma, timbre, duration: y.len() as f64 / SR as f64 }
}

// ---- テンポ -------------------------------------------------------------------

/// time から先は beat_length 秒ごとに拍が来る。time は小節の頭。
#[derive(Clone, Copy, Debug)]
pub struct Segment {
    pub time: f64,
    pub beat_length: f64,
}

#[derive(Clone, Debug)]
pub struct Tempo {
    pub segments: Vec<Segment>,
    /// 1 に近いほどテンポが一定
    pub steady: f64,
}

pub const METER: usize = 4;

impl Tempo {
    pub fn bpm(&self) -> f64 {
        60.0 / self.segments[0].beat_length
    }

    pub fn beats(&self, end: f64) -> Vec<f64> {
        let mut out = vec![];
        for (i, s) in self.segments.iter().enumerate() {
            let stop = self.segments.get(i + 1).map_or(end, |n| n.time - s.beat_length * 0.3);
            let start =
                if i == 0 { s.time - (s.time / s.beat_length).floor() * s.beat_length } else { s.time };
            out.extend(steps(start, stop, s.beat_length));
        }
        out
    }
}

/// start から stop の手前まで step 刻み
fn steps(start: f64, stop: f64, step: f64) -> Vec<f64> {
    let n = ((stop - start) / step).ceil().max(0.0) as usize;
    (0..n).map(|i| start + step * i as f64).collect()
}

fn geomspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    (0..n).map(|i| a * (b / a).powf(i as f64 / (n - 1) as f64)).collect()
}

fn detrend(o: &[f32]) -> Vec<f32> {
    let cap = quantile(o, 0.995) as f32;
    let o: Vec<f32> = o.iter().map(|v| v.min(cap)).collect();
    let avg = smooth(&o, (FPS * 1.5) as usize);
    let o: Vec<f32> = o.iter().zip(&avg).map(|(a, b)| a - b).collect();
    let floor = 0.2 * std_dev(&o) as f32 + 1e-9;
    let sq: Vec<f32> = o.iter().map(|v| v * v).collect();
    let var = smooth(&sq, (FPS * 8.0) as usize);
    o.iter().zip(&var).map(|(v, s)| v / (s.max(0.0).sqrt() + floor)).collect()
}

/// 1拍, 1/2, 1/3, 1/4
const HARM: [f64; 4] = [1.0, 1.0, 0.35, 0.9];

/// 窓ごとの BPM らしさ (窓, BPM)
fn local_score(env: &[f32], bpms: &[f64], win_s: f64, hop_s: f64) -> Vec<Vec<f64>> {
    let (w, h) = ((win_s * FPS) as usize, (hop_s * FPS) as usize);
    let mut env = env.to_vec();
    env.resize(env.len().max(w), 0.0);
    let hann: Vec<f64> = (0..w).map(|i| 0.5 - 0.5 * (TAU * i as f64 / (w - 1) as f64).cos()).collect();
    const N: usize = 1 << 15;
    let fft = RealFftPlanner::<f64>::new().plan_fft_forward(N);
    (0..=(env.len() - w) / h)
        .into_par_iter()
        .map_init(
            || (fft.make_input_vec(), fft.make_output_vec(), fft.make_scratch_vec()),
            |(input, spec, scratch), k| {
                input.fill(0.0);
                for ((o, x), g) in input.iter_mut().zip(&env[k * h..k * h + w]).zip(&hann) {
                    *o = *x as f64 * g;
                }
                let norm = input.iter().map(|v| v * v).sum::<f64>().sqrt() + 1e-9;
                fft.process_with_scratch(input, spec, scratch).unwrap();
                bpms.iter()
                    .map(|b| {
                        let harmonic = |k: usize| {
                            let p = b / 60.0 * k as f64 * N as f64 / FPS;
                            let (i, a) = (p as usize, p.fract());
                            spec[i].norm() * (1.0 - a) + spec[i + 1].norm() * a
                        };
                        (1..=4).map(|k| HARM[k - 1] * harmonic(k)).sum::<f64>() / norm
                    })
                    .collect()
            },
        )
        .collect()
}

/// 譜面で使われる BPM は 170 前後に集まる。
fn prior(bpm: f64) -> f64 {
    (-0.5 * ((bpm / 165.0).log2() / 0.62).powi(2)).exp()
}

/// 指定した周波数(Hz)の成分
fn dft(env: &[f32], freq: f64, first: usize) -> (f64, f64) {
    let step = -TAU * freq / FPS;
    let (mut re, mut im) = (0.0, 0.0);
    for (i, v) in env.iter().enumerate() {
        let (s, c) = (step * (first + i) as f64).sin_cos();
        re += c * *v as f64;
        im += s * *v as f64;
    }
    (re, im)
}

fn comb(env: &[f32], bpm: f64) -> f64 {
    (1..=4usize)
        .into_par_iter()
        .map(|k| {
            let (re, im) = dft(env, bpm / 60.0 * k as f64, 0);
            HARM[k - 1] * re.hypot(im)
        })
        .sum()
}

/// 曲全体で位相が揃う BPM を探す。
struct Refiner<'a> {
    env: &'a [f32],
    spec: Vec<f64>,
    n: usize,
}

impl<'a> Refiner<'a> {
    fn new(env: &'a [f32]) -> Self {
        let n = (env.len() * 8).next_power_of_two();
        let fft = RealFftPlanner::<f64>::new().plan_fft_forward(n);
        let mut input = fft.make_input_vec();
        input.iter_mut().zip(env).for_each(|(o, v)| *o = *v as f64);
        let mut out = fft.make_output_vec();
        fft.process(&mut input, &mut out).unwrap();
        Self { env, spec: out.iter().map(|c| c.norm()).collect(), n }
    }

    fn run(&self, bpm: f64, span: f64) -> f64 {
        let last = self.spec.len() - 1;
        let score = |b: f64| -> f64 {
            (1..=4)
                .map(|k| {
                    let p = (b / 60.0 * k as f64 * self.n as f64 / FPS).min(last as f64 - 1e-6);
                    let (i, a) = (p as usize, p.fract());
                    HARM[k - 1] * (self.spec[i] * (1.0 - a) + self.spec[i + 1] * a)
                })
                .sum()
        };
        let grid = steps(bpm * (1.0 - span), bpm * (1.0 + span), 0.002);
        let best = grid[argmax(&grid.iter().map(|&b| score(b)).collect::<Vec<_>>())];
        // 打ち込み曲の BPM はたいてい切りのよい値。ほぼ同点ならそちらを取る
        let top = comb(self.env, best);
        for (q, keep) in [(1.0, 0.97), (0.5, 0.985), (0.1, 0.997)] {
            let r = (best / q).round_ties_even() * q;
            if (r - best).abs() < 0.12 && comb(self.env, r) >= keep * top {
                return r;
            }
        }
        best
    }
}

/// 拍の位置（秒, 0..beat）
fn phase(env: &[f32], low: &[f32], beat: f64) -> f64 {
    let parts: Vec<((f64, f64), (f64, f64))> = (1..=4usize)
        .into_par_iter()
        .map(|k| (dft(env, k as f64 / beat, 0), dft(low, k as f64 / beat, 0)))
        .collect();
    // 細かい位置は全帯域の 1/2・1/4 成分、表裏の区別はキックと1拍成分で決める
    const FULL: [f64; 4] = [0.7, 1.0, 0.3, 1.0];
    const KICK: [f64; 4] = [1.6, 0.5, 0.0, 0.2];
    let grid = steps(0.0, beat, 0.001);
    let s: Vec<f64> = grid
        .iter()
        .map(|t| {
            (0..4)
                .map(|k| {
                    let (s, c) = (TAU * t * (k + 1) as f64 / beat).sin_cos();
                    let (f, l) = parts[k];
                    FULL[k] * (c * f.0 - s * f.1) + KICK[k] * (c * l.0 - s * l.1)
                })
                .sum()
        })
        .collect();
    grid[argmax(&s)]
}

// 実譜面では、テンポ一定の曲の 97% がこの2つの条件の内側に入る
const STEADY_MIN: f64 = 0.9;
const OFF_TEMPO_MAX: f64 = 0.15;

/// bpm / offset(秒) を渡すと、その値を正として残りだけ推定する。
pub fn estimate_tempo(f: &Features, bpm: Option<f64>, offset: Option<f64>) -> Tempo {
    let env = detrend(&f.mix());
    let low = detrend(&f.onset[0]);
    let peaks = Peaks::new(f);
    let cands = candidates(&env, &low, bpm, offset);
    let score: Vec<f64> =
        cands.iter().map(|&(b, p)| dot(&peaks.beat_fit(&beat_grid(f, b, p), b), &TEMPO_W)).collect();
    let (best, at) = cands[argmax(&score)];
    let beat = 60.0 / best;
    let steady = steadiness(&env, best);
    if bpm.is_none() && offset.is_none() && (steady < STEADY_MIN || off_tempo(&env, best) > OFF_TEMPO_MAX) {
        if let Some(segments) = track_variable(f, &env, &peaks) {
            return Tempo { segments, steady };
        }
    }
    // 指定された位置は小節の頭とみなす
    let time = offset.unwrap_or_else(|| downbeat(f, at, beat));
    Tempo { segments: vec![Segment { time, beat_length: beat }], steady }
}

/// 12秒窓ごとの拍の位相が、曲を通して揃っている度合い (0..1)。
fn steadiness(env: &[f32], bpm: f64) -> f64 {
    let w = (12.0 * FPS) as usize;
    let starts: Vec<usize> = (0..env.len().saturating_sub(w).max(1)).step_by(w / 2).collect();
    [2.0, 4.0]
        .iter()
        .map(|k| {
            let z: Vec<(f64, f64)> =
                starts.par_iter().map(|&s| dft(&env[s..(s + w).min(env.len())], bpm / 60.0 * k, s)).collect();
            let sum = z.iter().fold((0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));
            sum.0.hypot(sum.1) / (z.iter().map(|c| c.0.hypot(c.1)).sum::<f64>() + 1e-9)
        })
        .fold(0.0, f64::max)
}

/// 別のテンポのほうがよく合う時間の割合。途中で曲の速さが切り替わると大きくなる。
fn off_tempo(env: &[f32], bpm: f64) -> f64 {
    let near: Vec<f64> = [0.5, 1.0, 2.0].iter().map(|r| bpm * r).filter(|b| *b > 50.0 && *b < 330.0).collect();
    let mut all = geomspace(70.0, 240.0, 480);
    all.extend(&near);
    let max = |v: &[f64]| v.iter().copied().fold(0.0, f64::max);
    let rows = local_score(env, &all, 8.0, 2.0);
    rows.iter().filter(|r| max(&r[480..]) < 0.7 * max(&r[..480])).count() as f64 / rows.len() as f64
}

fn beat_grid(f: &Features, bpm: f64, phase: f64) -> Vec<f64> {
    steps(phase, f.frames() as f64 / FPS - 60.0 / bpm, 60.0 / bpm)
}

/// (BPM, 拍の位置) の候補。倍・半分のテンポと裏拍も含める。
fn candidates(env: &[f32], low: &[f32], bpm: Option<f64>, offset: Option<f64>) -> Vec<(f64, f64)> {
    let bpms = match bpm {
        Some(b) => vec![b],
        None => {
            let grid = geomspace(55.0, 300.0, 1700);
            let rows = local_score(env, &grid, 12.0, 2.0);
            let total: Vec<f64> =
                (0..grid.len()).map(|i| rows.iter().map(|r| r[i]).sum::<f64>() * prior(grid[i]).sqrt()).collect();
            let fine = Refiner::new(env);
            let base = fine.run(grid[argmax(&total)], 0.012);
            [0.5, 2.0 / 3.0, 0.75, 1.0, 4.0 / 3.0, 1.5, 2.0]
                .iter()
                .map(|r| base * r)
                .filter(|b| (70.0..=300.0).contains(b))
                .map(|b| if b == base { b } else { fine.run(b, 0.001) })
                .collect()
        }
    };
    let mut out = vec![];
    for b in bpms {
        let beat = 60.0 / b;
        match offset {
            Some(o) => out.push((b, o.rem_euclid(beat))),
            None => {
                let p = phase(env, low, beat);
                out.push((b, p));
                out.push((b, (p + beat / 2.0) % beat));
            }
        }
    }
    out
}

/// 帯域ごとの打点の強さ（前後2フレームの最大）と、曲全体での平均・ばらつき
struct Peaks {
    env: Vec<(Vec<f32>, f64, f64)>,
}

impl Peaks {
    fn new(f: &Features) -> Self {
        let env = f
            .onset
            .iter()
            .map(|b| {
                let v = local_max(&b.iter().map(|x| x.min(12.0)).collect::<Vec<_>>(), 5);
                let (m, s) = (mean(&v), std_dev(&v) + 1e-6);
                (v, m, s)
            })
            .collect();
        Self { env }
    }

    /// 1拍を4等分した各位置での帯域ごとの打点の強さと、BPM そのもの。
    fn beat_fit(&self, times: &[f64], bpm: f64) -> Vec<f64> {
        let n = self.env[0].0.len();
        let at = |t: f64| clamp_index((t * FPS).round_ties_even(), n);
        let level = |b: usize, ts: &mut dyn Iterator<Item = f64>| {
            let (mut s, mut c) = (0.0, 0);
            for t in ts {
                s += self.env[b].0[at(t)] as f64;
                c += 1;
            }
            s / c.max(1) as f64
        };
        let mut out = Vec::with_capacity(23);
        for q in 0..4 {
            for b in 0..BANDS {
                let v = level(b, &mut times.windows(2).map(|w| w[0] + (w[1] - w[0]) * q as f64 / 4.0));
                out.push((v - self.env[b].1) / self.env[b].2);
            }
        }
        // 1拍おきの強弱差（倍テンポの目印）
        let beats = &times[..times.len().saturating_sub(1)];
        for b in 0..BANDS {
            let half = |k: usize| level(b, &mut beats.iter().skip(k).step_by(2).copied());
            out.push((half(0) - half(1)).abs() / self.env[b].2);
        }
        let u = (bpm / 165.0).log2();
        out.extend([u, u * u, u.abs().powi(3)]);
        out
    }
}

/// 各拍の (打点4帯域, 和音の変化, 音色の変化, 音量の変化, 4拍単位の和音の変化) を、
/// 小節の頭の候補ごとに平均したもの。曲内で標準化してある。
fn bar_features(f: &Features, times: &[f64]) -> [[f64; 8]; METER] {
    let (n, m) = (f.frames(), f.chroma[0].len());
    let idx: Vec<usize> = times.iter().map(|t| clamp_index((t * FPS).round_ties_even(), n)).collect();
    let mut rows: Vec<Vec<f64>> = f
        .onset
        .iter()
        .map(|b| {
            let v = local_max(&b.iter().map(|x| x.min(12.0)).collect::<Vec<_>>(), 7);
            idx.iter().map(|&i| v[i] as f64).collect()
        })
        .collect();
    let change = |x: &[Vec<f32>], w: usize| -> Vec<f64> {
        let norm: Vec<f64> =
            (0..m).map(|t| x.iter().map(|r| (r[t] as f64).powi(2)).sum::<f64>().sqrt() + 1e-9).collect();
        times
            .iter()
            .map(|t| {
                let c = clamp_index(t * FPS / BLOCK as f64, m);
                let (lo, mid, hi) = (c.saturating_sub(w), (c + 1).min(m), (c + 1 + w).min(m));
                let avg = |r: &[f32], a: usize, b: usize| {
                    (a..b).map(|t| r[t] as f64 / norm[t]).sum::<f64>() / b.saturating_sub(a).max(1) as f64
                };
                let (mut ab, mut aa, mut bb) = (0.0, 0.0, 0.0);
                for r in x {
                    let (p, q) = (avg(r, lo, mid), avg(r, mid, hi));
                    ab += p * q;
                    aa += p * p;
                    bb += q * q;
                }
                1.0 - ab / (aa.sqrt() * bb.sqrt() + 1e-9)
            })
            .collect()
    };
    let k = (FPS * 0.35) as usize;
    rows.push(change(&f.chroma, 3));
    rows.push(change(&f.timbre, 3));
    rows.push(idx.iter().map(|&i| (f.loud[(i + k).min(n - 1)] - f.loud[i.saturating_sub(k)]) as f64).collect());
    rows.push(change(&f.chroma, 9));
    let mut out = [[0.0; 8]; METER];
    for (j, r) in rows.iter().enumerate() {
        let avg = r.iter().sum::<f64>() / r.len() as f64;
        let sd = (r.iter().map(|v| (v - avg).powi(2)).sum::<f64>() / r.len() as f64).sqrt() + 1e-6;
        for (k, o) in out.iter_mut().enumerate() {
            let v: Vec<f64> = r.iter().skip(k).step_by(METER).map(|v| (v - avg) / sd).collect();
            o[j] = v.iter().sum::<f64>() / v.len().max(1) as f64;
        }
    }
    out
}

/// 何番目の拍が小節の頭か
fn bar_head(f: &Features, times: &[f64]) -> usize {
    argmax(&bar_features(f, times).map(|x| dot(&x, &BAR_W)))
}

/// 小節の頭になる最初の拍。
fn downbeat(f: &Features, phase: f64, beat: f64) -> f64 {
    let times = steps(phase, f.frames() as f64 / FPS - 0.1, beat);
    if times.len() < METER * 2 { phase } else { phase + beat * bar_head(f, &times) as f64 }
}

/// テンポが動く曲: 局所テンポを追い、拍を1つずつ拾ってから区間ごとの直線にまとめる。
fn track_variable(f: &Features, env: &[f32], peaks: &Peaks) -> Option<Vec<Segment>> {
    let grid = geomspace(70.0, 240.0, 480);
    let n = grid.len();
    let mut loc = local_score(env, &grid, 8.0, 1.0);
    let flat: Vec<f32> = loc.iter().flatten().map(|v| *v as f32).collect();
    let sd = std_dev(&flat) + 1e-9;
    for row in &mut loc {
        row.iter_mut().zip(&grid).for_each(|(v, b)| *v = *v / sd + 2.0 * (prior(*b) + 1e-3).ln());
    }
    // Viterbi。ゆっくりした変化は安く、飛び移りは一定のコスト
    let mut score = loc[0].clone();
    let mut back: Vec<Vec<usize>> = vec![];
    for row in &loc[1..] {
        let top = argmax(&score);
        let jump = score[top] - 6.0;
        let (mut next, mut from) = (vec![0.0; n], vec![0; n]);
        for i in 0..n {
            let (mut v, mut j) = (f64::MIN, 0);
            for d in -3..=3isize {
                let p = (i as isize - d).rem_euclid(n as isize) as usize;
                let s = score[p] - 0.15 * d.abs() as f64;
                if s > v {
                    (v, j) = (s, p);
                }
            }
            (next[i], from[i]) = if v >= jump { (v + row[i], j) } else { (jump + row[i], top) };
        }
        score = next;
        back.push(from);
    }
    let mut path = vec![argmax(&score)];
    for from in back.iter().rev() {
        path.push(from[*path.last().unwrap()]);
    }
    path.reverse();
    let centers: Vec<f64> = (0..path.len()).map(|i| i as f64 + 4.0).collect();
    let local: Vec<f64> = path.iter().map(|&i| grid[i]).collect();
    let period: Vec<f64> =
        (0..env.len()).map(|i| 60.0 / interp(i as f64 / FPS, &centers, &local) * FPS).collect();
    let beats = dp_beats(&gaussian(env, 1.5), &period);
    if beats.len() < 16 {
        return None;
    }
    // 倍・半分・裏拍の取り違えを、一定テンポの曲と同じ判定器で直す
    let med = 60.0 / median(&beats.windows(2).map(|w| w[1] - w[0]).collect::<Vec<_>>());
    let half: Vec<f64> = beats.windows(2).map(|w| (w[0] + w[1]) / 2.0).collect();
    let mut options = vec![(med, beats.clone()), (med, half.clone())];
    if med * 2.0 <= 260.0 {
        let mut both = [beats.clone(), half].concat();
        both.sort_by(f64::total_cmp);
        options.push((med * 2.0, both));
    }
    if med / 2.0 >= 70.0 {
        for k in 0..2 {
            options.push((med / 2.0, beats.iter().skip(k).step_by(2).copied().collect()));
        }
    }
    let score: Vec<f64> = options.iter().map(|(b, t)| dot(&peaks.beat_fit(t, *b), &TEMPO_W)).collect();
    let beats = options.swap_remove(argmax(&score)).1;
    Some(piecewise(&beats[bar_head(f, &beats)..]))
}

/// 拍間隔が period に近く、打点の強い所を通る列（Ellis の動的計画法）。
fn dp_beats(env: &[f32], period: &[f64]) -> Vec<f64> {
    let n = env.len();
    let mut cum: Vec<f64> = env.iter().map(|v| *v as f64).collect();
    let mut back = vec![usize::MAX; n];
    let longest = period.iter().copied().fold(0.0, f64::max);
    let log: Vec<f64> = (0..(longest * 1.6) as usize + 3).map(|i| (i.max(1) as f64).ln()).collect();
    for i in (period[0] * 0.6) as usize + 1..n {
        let (lo, hi) = ((period[i] * 0.65) as usize, i.min((period[i] * 1.5) as usize));
        let want = period[i].ln();
        let mut best = (f64::MIN, 0);
        for lag in lo.max(1)..=hi {
            let c = cum[i - lag] - 260.0 * (log[lag] - want).powi(2);
            if c > best.0 {
                best = (c, lag);
            }
        }
        if hi > lo {
            cum[i] += best.0;
            back[i] = i - best.1;
        }
    }
    let tail = n.saturating_sub((period[n - 1] * 1.5) as usize);
    let mut i = tail + argmax(&cum[tail..]);
    let mut out = vec![];
    while i != usize::MAX {
        out.push(i as f64 / FPS);
        i = back[i];
    }
    out.reverse();
    out
}

/// 拍の列を、できるだけ少ない等間隔の区間に分ける。
fn piecewise(beats: &[f64]) -> Vec<Segment> {
    const PENALTY: f64 = 0.0035;
    const MIN_LEN: usize = 8;
    let n = beats.len();
    let mut c = vec![[0.0; 5]; n + 1];
    for (i, &y) in beats.iter().enumerate() {
        let x = i as f64;
        let v = [x, y, x * x, x * y, y * y];
        c[i + 1] = std::array::from_fn(|k| c[i][k] + v[k]);
    }
    let fit = |a: usize, b: usize| {
        let m = (b - a) as f64;
        let [sx, sy, sxx, sxy, syy]: [f64; 5] = std::array::from_fn(|k| c[b][k] - c[a][k]);
        let vx = sxx - sx * sx / m;
        let slope = (sxy - sx * sy / m) / vx;
        (slope, (sy - slope * sx) / m, (syy - sy * sy / m - slope * slope * vx).max(0.0))
    };
    let (mut cost, mut prev) = (vec![f64::INFINITY; n + 1], vec![0; n + 1]);
    cost[0] = 0.0;
    for b in MIN_LEN..=n {
        for a in 0..=b - MIN_LEN {
            if cost[a].is_finite() {
                let t = cost[a] + fit(a, b).2 + PENALTY;
                if t < cost[b] {
                    (cost[b], prev[b]) = (t, a);
                }
            }
        }
    }
    let (mut out, mut b) = (vec![], n);
    while b > 0 {
        let (slope, icpt, _) = fit(prev[b], b);
        out.push(Segment { time: icpt + slope * prev[b] as f64, beat_length: slope });
        b = prev[b];
    }
    out.reverse();
    out
}

/// 重みを学習し直すための入力（examples/corpus.rs で使う）: 候補ごとの (BPM, 拍の位置, 特徴)
pub fn tempo_candidates(f: &Features) -> Vec<(f64, f64, Vec<f64>)> {
    let peaks = Peaks::new(f);
    candidates(&detrend(&f.mix()), &detrend(&f.onset[0]), None, None)
        .into_iter()
        .map(|(b, p)| (b, p, peaks.beat_fit(&beat_grid(f, b, p), b)))
        .collect()
}

/// 同じく、小節の頭 4 通りの特徴
pub fn bar_candidates(f: &Features, first: f64, beat: f64) -> [[f64; 8]; METER] {
    bar_features(f, &steps(first, f.duration - 0.1, beat))
}

// 実譜面から学習した重み（scripts/train_tempo.py）
const TEMPO_W: [f64; 23] = [
    0.899, 1.355, 1.623, 1.31, -0.063, -0.742, -0.747, -0.755, 0.163, 0.369, -0.113, 0.712, -0.204, 0.146,
    0.354, 0.224, 0.251, 0.27, 0.121, 0.163, 0.773, -1.142, -0.877,
];
const BAR_W: [f64; 8] = [2.013, -0.065, 0.369, -0.961, 2.111, 1.075, 0.901, 0.291];

/// テスト用: 一定の速さの打点が入った音
#[cfg(test)]
pub fn click_song(bpm: f64, offset: f64, seconds: f64) -> Vec<f32> {
    let mut y = vec![0.0f32; (seconds * SR as f64) as usize];
    let mut rng = fastrand::Rng::with_seed(3);
    let mut hit = |t: f64, freq: f64, level: f64, len: f64, noise: bool| {
        // 解析は打点を LATENCY_FRAMES 早めて返すので、その分遅らせて鳴らす
        let s = ((t + LATENCY_FRAMES as f64 / FPS - 0.003) * SR as f64) as usize;
        for i in 0..(len * SR as f64) as usize {
            if let Some(v) = y.get_mut(s + i) {
                let u = i as f64 / SR as f64;
                let w = if noise { rng.f64() * 2.0 - 1.0 } else { (TAU * freq * u).sin() };
                *v += (level * w * (-u / (len / 5.0)).exp()) as f32;
            }
        }
    };
    let beat = 60.0 / bpm;
    let mut k = 0;
    while offset + k as f64 * beat / 2.0 < seconds - 0.5 {
        let t = offset + k as f64 * beat / 2.0;
        match k % 8 {
            0 => {
                hit(t, 55.0, 0.8, 0.2, false);
                hit(t, 0.0, 0.3, 0.4, true);
            }
            4 => hit(t, 60.0, 0.6, 0.15, false),
            2 | 6 => hit(t, 0.0, 0.4, 0.12, true),
            _ => hit(t, 0.0, 0.12, 0.04, true),
        }
        if k % 8 == 0 {
            let f = [220.0, 261.6, 329.6, 196.0][(k / 8) % 4];
            hit(t, f, 0.25, beat * 4.0, false);
        }
        k += 1;
    }
    y
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_steady_tempo() {
        for (bpm, offset) in [(128.0, 0.2), (174.0, 0.31), (95.5, 0.05)] {
            let f = extract(&click_song(bpm, offset, 40.0));
            let t = estimate_tempo(&f, None, None);
            let ratio = t.bpm() / bpm;
            assert!([0.5, 1.0, 2.0].iter().any(|r| (ratio / r - 1.0).abs() < 1e-3), "{bpm} -> {}", t.bpm());
            let beat = 60.0 / bpm / 2.0;
            let off = (t.segments[0].time - offset + beat / 2.0).rem_euclid(beat) - beat / 2.0;
            assert!(off.abs() < 0.012, "{bpm}: {off}");
        }
    }

    #[test]
    fn given_values_win() {
        let f = extract(&click_song(150.0, 0.1, 20.0));
        let t = estimate_tempo(&f, Some(75.0), Some(0.5));
        assert_eq!((t.bpm(), t.segments[0].time), (75.0, 0.5));
    }

    #[test]
    fn piecewise_splits_only_at_changes() {
        let mut b: Vec<f64> = (0..32).map(|i| 1.0 + i as f64 * 0.5).collect();
        let last = *b.last().unwrap();
        b.extend((1..33).map(|i| last + i as f64 * 0.4));
        let s = piecewise(&b);
        assert_eq!(s.len(), 2);
        assert!((s[0].beat_length - 0.5).abs() < 1e-6 && (s[1].beat_length - 0.4).abs() < 1e-6);
    }
}
