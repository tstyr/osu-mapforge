//! ノーツの位置とスライダーの形。

use std::f64::consts::{PI, TAU};

use anyhow::{Result, bail};

use crate::math::interp;
use crate::osufile::{HEIGHT, HitObject, Kind, P, WIDTH, curve_path, dist};
use crate::style::{LEVELS, Style, note_code};

const MARGIN: f64 = 20.0;
const CENTER: P = (WIDTH / 2.0, HEIGHT / 2.0);

#[derive(Clone, Debug)]
pub struct Note {
    /// ms
    pub time: f64,
    pub slider: bool,
    /// 前のノーツの終わりからの拍数
    pub gap: f64,
    /// ms
    pub beat: f64,
    /// 拍（折り返し込み）
    pub duration: f64,
    pub slides: i32,
    /// スライダー片道の長さ
    pub px: f64,
    pub new_combo: bool,
    /// 盛り上がり (0.8..1.2)
    pub energy: f64,
    pub sounds: Vec<i32>,
}

impl Note {
    fn code(&self) -> i64 {
        note_code(self.gap, self.slider as i64, self.duration, self.slides)
    }
}

/// 1つの譜面を先頭から順に置いていく。style があれば手本を優先し、無い所はルールで置く。
pub struct Placer<'a> {
    notes: &'a [Note],
    stars: f64,
    spread: f64,
    style: Option<&'a Style>,
    rng: fastrand::Rng,
    radius: f64,
    out: Vec<HitObject>,
    pos: P,
    heading: f64,
    /// (時刻, 位置)
    recent: Vec<(f64, P)>,
    from_style: usize,
    used: Vec<usize>,
    turn: f64,
    sign: f64,
}

/// 直線か弧の、種類と制御点
type Shape = (char, Vec<P>);

impl<'a> Placer<'a> {
    pub fn new(
        notes: &'a [Note],
        stars: f64,
        cs: f64,
        spread: f64,
        seed: u64,
        style: Option<&'a Style>,
    ) -> Self {
        let mut rng = fastrand::Rng::with_seed(seed);
        let pos = (CENTER.0 + between(&mut rng, -90.0, 90.0), CENTER.1 + between(&mut rng, -60.0, 60.0));
        let heading = between(&mut rng, -PI, PI);
        Self {
            notes,
            stars,
            spread,
            style,
            rng,
            radius: 54.4 - 4.48 * cs,
            out: Vec::with_capacity(notes.len()),
            pos,
            heading,
            recent: vec![],
            from_style: 0,
            used: vec![],
            turn: 0.6,
            sign: 1.0,
        }
    }

    /// 置いたノーツと、そのうち手本の形を使えた数
    pub fn run(mut self) -> Result<(Vec<HitObject>, usize)> {
        let mut i = 0;
        while i < self.notes.len() {
            let n = self.style.map_or(0, |s| self.borrow(s, i));
            if n == 0 {
                self.by_rule(&self.notes[i])?;
            }
            i += n.max(1);
        }
        Ok((self.out, self.from_style))
    }

    // ---- 共通 -------------------------------------------------------------

    /// 画面に収まれば置く。
    fn commit(&mut self, n: &Note, at: P, shape: Option<Shape>) -> bool {
        let int = |v: f64| v.round_ties_even() as i32;
        let mut o = HitObject::circle(int(n.time), int(at.0), int(at.1));
        o.new_combo = n.new_combo;
        o.hitsound = n.sounds.first().copied().unwrap_or(0);
        let start = (o.x as f64, o.y as f64);
        let mut end = start;
        if let Some((curve, ctrl)) = shape {
            o.kind = Kind::Slider;
            o.end_time = int(n.time + n.duration * n.beat);
            (o.curve, o.slides, o.length) = (curve, n.slides, n.px);
            o.points = ctrl.iter().map(|p| (int(p.0), int(p.1))).collect();
            o.edge_sounds = n.sounds.clone();
            let path = curve_path(&o, 6.0);
            if !path.iter().all(|p| inside(*p, 0.0)) || o.points.iter().all(|p| *p == (o.x, o.y)) {
                return false;
            }
            let last = path.len() - 1;
            let (a, b) = if n.slides % 2 == 1 {
                end = path[last];
                (path[last.saturating_sub(3)], path[last])
            } else {
                (path[last.min(3)], path[0])
            };
            if dist(a, b) > 0.5 {
                self.heading = (b.1 - a.1).atan2(b.0 - a.0);
            }
        } else if !inside(end, 0.0) {
            return false;
        } else if dist(end, self.pos) > 4.0 {
            self.heading = (end.1 - self.pos.1).atan2(end.0 - self.pos.0);
        }
        self.pos = end;
        self.recent.drain(..self.recent.len().saturating_sub(7));
        self.recent.push((n.time, start));
        if o.kind == Kind::Slider && n.slides % 2 == 1 {
            self.recent.push((o.end_time as f64, end));
        }
        self.out.push(o);
        true
    }

    /// まだ画面に残っているノーツの位置（直前の1つを除く）
    fn visible(&self, time: f64, within: f64) -> impl Iterator<Item = P> + '_ {
        let n = self.recent.len();
        let old = &self.recent[n.saturating_sub(6)..n.saturating_sub(1)];
        old.iter().filter(move |r| time - r.0 < within).map(|r| r.1)
    }

    // ---- 手本から ---------------------------------------------------------

    fn borrow(&mut self, st: &Style, i: usize) -> usize {
        let codes: Vec<i64> = self.notes[i..].iter().take(LEVELS[0]).map(Note::code).collect();
        let beat = self.notes[i].beat;
        for lv in LEVELS {
            if lv > codes.len() {
                continue;
            }
            let recent = &self.used[self.used.len().saturating_sub(40)..];
            let mut found: Vec<(f64, usize)> = st
                .find(&codes[..lv])
                .map(|at| {
                    let cost = 1.1 * (st.stars[at] as f64 - self.stars).abs()
                        + 2.5 * (st.beat[at] as f64 / beat).ln().abs()
                        + 0.8 * self.rng.f64()
                        + if recent.contains(&at) { 1.5 } else { 0.0 };
                    (cost, at)
                })
                .filter(|c| c.0 < if lv <= 2 { 3.0 } else { 2.6 })
                .collect();
            found.sort_by(|a, b| a.0.total_cmp(&b.0));
            found.truncate(40);
            let got = self.fit(st, i, lv, &found);
            if got > 0 {
                return got;
            }
        }
        0
    }

    /// 候補 × 回転 × 反転 を試し、画面に収まり、つながりの良いものを置く。
    fn fit(&mut self, st: &Style, i: usize, lv: usize, found: &[(f64, usize)]) -> usize {
        let notes = &self.notes[i..i + lv];
        let mut jitter = [0.0; 12];
        jitter[1..].fill_with(|| between(&mut self.rng, -PI, PI));
        let crowd: Vec<Vec<P>> =
            notes.iter().take(3).map(|n| self.visible(n.time, 900.0).collect()).collect();
        let mut best: Option<(f64, usize, f64, f64)> = None;
        let mut pts: Vec<P> = Vec::with_capacity(lv * 5);
        for &(base, at) in found {
            // 手本のスライダーを、いま必要な長さに合わせて伸び縮みさせる
            let ratio = |k: usize| {
                let len = st.length[at + k] as f64;
                if len > 0.0 { notes[k].px / len.max(1.0) } else { 0.0 }
            };
            let worst = (0..lv).map(ratio).filter(|r| *r > 0.0).map(|r| r.ln().abs()).fold(0.0, f64::max);
            if worst >= 0.75 {
                continue;
            }
            pts.clear();
            let mut p = (0.0, 0.0);
            for k in 0..lv {
                let (j, r, wide) = (at + k, ratio(k), self.spread * notes[k].energy);
                p = (p.0 + st.step[j][0] as f64 * wide, p.1 + st.step[j][1] as f64 * wide);
                pts.push(p);
                for m in st.mids[j].as_chunks::<2>().0.iter().chain([&st.span[j]]) {
                    pts.push((p.0 + m[0] as f64 * r, p.1 + m[1] as f64 * r));
                }
                if st.slides[j] % 2 == 1 {
                    p = *pts.last().unwrap();
                }
            }
            for mirror in [1.0, -1.0] {
                for &jit in &jitter {
                    let angle = self.heading - st.heading[at] as f64 * mirror + jit;
                    let (s, c) = angle.sin_cos();
                    let mut cost = base + 0.35 * jit.abs() + 1.2 * worst;
                    if best.is_some_and(|b| cost >= b.0) {
                        continue;
                    }
                    let (mut off, mut fits) = (0.0, true);
                    for (n, q) in pts.iter().enumerate() {
                        let y = q.1 * mirror;
                        let x = (self.pos.0 + c * q.0 - s * y, self.pos.1 + s * q.0 + c * y);
                        if !inside(x, MARGIN) {
                            fits = false;
                            break;
                        }
                        off += ((x.0 - CENTER.0) / CENTER.0).hypot((x.1 - CENTER.1) / CENTER.1);
                        // 中途半端な重なりを避ける（完全な重なりは普通の技法）
                        if n % 5 == 0 && n / 5 < 3 {
                            let near = |r: &&P| (8.0..self.radius * 1.5).contains(&dist(**r, x));
                            cost += 0.5 * crowd[n / 5].iter().filter(near).count() as f64;
                        }
                    }
                    cost += 0.6 * off / pts.len() as f64;
                    if fits && cost <= 6.0 && best.is_none_or(|b| cost < b.0) {
                        best = Some((cost, at, angle, mirror));
                    }
                }
            }
        }
        let Some((_, at, angle, mirror)) = best else {
            return 0;
        };
        let (s, c) = angle.sin_cos();
        let turn = |v: [f32; 2], r: f64| {
            let (x, y) = (v[0] as f64 * r, v[1] as f64 * r * mirror);
            (c * x - s * y, s * x + c * y)
        };
        for (k, n) in notes.iter().enumerate() {
            let j = at + k;
            // 直前の実際の終点からつなぎ、丸め誤差をためない
            let d = turn(st.step[j], self.spread * n.energy);
            let p = (self.pos.0 + d.0, self.pos.1 + d.1);
            let shape = n.slider.then(|| {
                let (curve, ctrl) = st.shape(j);
                let r = n.px / (st.length[j] as f64).max(1.0);
                let ctrl = ctrl.iter().map(|q| turn(*q, r)).map(|q| (p.0 + q.0, p.1 + q.1)).collect();
                (curve, ctrl)
            });
            if !self.commit(n, p, shape) {
                return k;
            }
            self.from_style += 1;
            self.used.push(j);
        }
        lv
    }

    // ---- ルール ------------------------------------------------------------

    /// 間隔(拍)と★から、次のノーツまでの距離を決める。値は実譜面の中央値。
    fn distance(&self, n: &Note) -> f64 {
        let s = self.stars;
        let d1 = interp(s, &[1.2, 2.2, 2.8, 3.6, 8.0], &[80.0, 100.0, 125.0, 160.0, 150.0]);
        let d2 = interp(
            s,
            &[1.2, 2.2, 2.8, 3.6, 4.4, 5.0, 6.5, 8.0],
            &[50.0, 54.0, 74.0, 91.0, 128.0, 157.0, 170.0, 180.0],
        );
        let d4 = interp(s, &[2.2, 3.6, 5.0, 6.5, 8.0], &[30.0, 18.0, 30.0, 47.0, 57.0]);
        interp(n.gap, &[0.25, 0.5, 1.0, 2.0], &[d4, d2, d1, d1 * 1.1]) * self.spread * n.energy
    }

    fn by_rule(&mut self, n: &Note) -> Result<()> {
        if n.new_combo || self.rng.f64() < 0.08 {
            // まとまりごとに、流す・三角・四角・星・往復 のどれかを続ける
            let mut r = self.rng.f64();
            let kinds = [(0.45, 0.25), (0.7, 0.2), (PI / 2.0, 0.2), (2.09, 0.15), (2.51, 0.12), (2.95, 0.08)];
            self.turn = kinds
                .iter()
                .find(|k| {
                    r -= k.1;
                    r < 0.0
                })
                .map_or(0.45, |k| k.0);
            self.sign = if self.rng.bool() { 1.0 } else { -1.0 };
            if self.stars < 2.8 {
                self.turn = self.turn.min(1.2);
            }
        }
        let stream = n.gap <= 0.3;
        let turn = if stream { 0.18 } else { self.turn };
        let d = self.distance(n);
        let crowd: Vec<P> = self.visible(n.time, 1100.0).collect();
        // 向きのずれと距離の倍率の全組み合わせから、画面に収まる一番ましなもの
        let mut options: Vec<(f64, P, f64)> = vec![];
        for scale in [1.0, 0.75, 0.5] {
            for k in -12..=12i32 {
                let dev = if k == 0 {
                    0.0
                } else {
                    (0.2 + (PI - 0.2) * (k.abs() - 1) as f64 / 11.0) * k.signum() as f64
                };
                let h = self.heading + self.sign * turn + dev;
                let p = (self.pos.0 + d * scale * h.cos(), self.pos.1 + d * scale * h.sin());
                if !inside(p, MARGIN) {
                    continue;
                }
                let near = |r: &&P| (8.0..self.radius * 2.0).contains(&dist(**r, p));
                let cost = dev.abs() * if stream { 1.6 } else { 0.8 }
                    + (1.0 - scale) * 2.0
                    + self.rng.f64() * 0.25
                    + 0.9 * ((p.0 - CENTER.0) / CENTER.0).hypot((p.1 - CENTER.1) / CENTER.1)
                    + 1.2 * crowd.iter().filter(near).count() as f64;
                options.push((cost, p, h));
            }
        }
        options.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut choice = options.first().map_or((CENTER, self.heading), |o| (o.1, o.2));
        if !n.slider {
            self.commit(n, choice.0, None);
            return Ok(());
        }
        // 伸ばせる場所を優先
        let mut bends =
            if n.px > 60.0 { vec![0.0, 0.5, -0.5, 1.1, -1.1, 1.8, -1.8] } else { vec![0.0, 0.3, -0.3] };
        if let Some(o) = options.iter().take(12).find(|o| arc(o.1, o.2, n.px, &bends).is_some()) {
            choice = (o.1, o.2);
        }
        let (p, h) = choice;
        self.rng.shuffle(&mut bends);
        if let Some(shape) = arc(p, h, n.px, &bends)
            && self.commit(n, p, Some(shape))
        {
            return Ok(());
        }
        // どこにも伸ばせないときは、広い側へまっすぐ
        for k in 0..24 {
            let (s, c) = (TAU * k as f64 / 24.0).sin_cos();
            for q in [p, (CENTER.0 - c * n.px / 2.0, CENTER.1 - s * n.px / 2.0)] {
                let e = (q.0 + (n.px + 1.0) * c, q.1 + (n.px + 1.0) * s);
                if inside(q, 4.0) && inside(e, 4.0) && self.commit(n, q, Some(('L', vec![e]))) {
                    return Ok(());
                }
            }
        }
        bail!("スライダーが長すぎて置けません ({:.0}px)", n.px)
    }
}

/// p から h の向きに出る長さ px の直線・弧。向きと曲がり方を変えて、画面に収まるものを選ぶ。
fn arc(p: P, h: f64, px: f64, bends: &[f64]) -> Option<Shape> {
    for turn in [0.0, 0.5, -0.5, 1.1, -1.1, 1.8, -1.8, 2.6, -2.6] {
        for &bend in bends {
            let a = h + turn;
            let at = |k: usize| {
                let q = 1.03 * k as f64 / 8.0;
                if bend == 0.0 {
                    (p.0 + q * px * a.cos(), p.1 + q * px * a.sin())
                } else {
                    let r = px / bend;
                    let b = a + bend * q;
                    (p.0 + r * (b.sin() - a.sin()), p.1 + r * (a.cos() - b.cos()))
                }
            };
            if (0..9).all(|k| inside(at(k), 8.0)) {
                return Some(if bend == 0.0 { ('L', vec![at(8)]) } else { ('P', vec![at(4), at(8)]) });
            }
        }
    }
    None
}

fn between(rng: &mut fastrand::Rng, a: f64, b: f64) -> f64 {
    a + (b - a) * rng.f64()
}

fn inside(p: P, m: f64) -> bool {
    p.0 >= m && p.0 <= WIDTH - m && p.1 >= m && p.1 <= HEIGHT - m
}
