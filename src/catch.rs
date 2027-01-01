//! osu!catch の譜面をルールで作る。どの目盛りを叩くかは osu! と同じ選び方をし、ここでは横の動きを決める。
//! 粒の出方、受け皿の幅と速さ、ハイパーダッシュの条件は、osu! 本体と同じ式を使う。

use anyhow::{Result, bail};

use crate::check;
use crate::generate::{
    Made, Options, Song, active_ticks, lookup1, set_breaks, timing_shell, to_notes, trim_sliders,
};
use crate::math::*;
use crate::osufile::{Beatmap, HEIGHT, HitObject, Kind, WIDTH, curve_path};
use crate::placement::Note;
use crate::rhythm::{self, CIRCLE, Grid, TAIL, is_hit};

/// ★ごとの設定。ランク譜面の基準 (Cup は AR 6・CS 2.5 以下、Salad は 7・3、Platter は 8・3.5、
/// Rain は 9・4、Overdose はそれ以上) に収まる値。OD は AR と同じにする決まり
const AR: [f64; 10] = [4.5, 5.6, 6.3, 7.2, 7.6, 8.4, 8.8, 9.2, 9.4, 9.6];
const CS: [f64; 10] = [2.2, 2.4, 2.7, 3.0, 3.3, 3.7, 3.9, 4.1, 4.2, 4.3];
const HP: [f64; 10] = [2.0, 2.7, 3.3, 4.2, 4.7, 5.3, 5.7, 6.0, 6.2, 6.5];

/// 難易度名の境目の★ (`Mode::level`)
const SALAD: f64 = 2.0;
const PLATTER: f64 = 2.7;
const RAIN: f64 = 4.0;
const OVERDOSE: f64 = 5.3;

/// 譜面の設定（OD など）。bm には osu! 用の値が入っている。AIで作るときも使う。
pub fn settings(bm: &mut Beatmap, stars: f64) {
    bm.ar = lookup1(&AR, stars);
    (bm.od, bm.cs, bm.hp) = (bm.ar, lookup1(&CS, stars), lookup1(&HP, stars));
}

// ---- osu! 本体の決まり ----------------------------------------------------------

/// 受け皿の速さ (px/ms)
const WALK: f64 = 0.5;
const DASH: f64 = 1.0;
/// 幅のうち、取れるのは真ん中のこの割合
const CATCH: f64 = 0.8;
/// 1/60 秒 (ms)
const FRAME: f64 = 1000.0 / 60.0;
/// 小さい粒は、左右にこれだけ散らされる
const SCATTER: f64 = 20.0;

/// 受け皿の幅の半分
fn half_width(cs: f64) -> f64 {
    106.75 / 2.0 * (1.0 - 0.7 * (cs - 5.0) / 5.0).abs()
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Part {
    /// 円と、スライダーの両端
    Fruit,
    /// スライダーの折り返し
    Turn,
    /// 拍ごとの粒
    Drop,
    /// 間を埋める小さい粒。落としてもコンボは切れず、ハイパーダッシュにも関わらない
    Tiny,
}

/// 受け皿で取るもの
#[derive(Clone, Copy, Debug)]
struct Item {
    time: f64,
    x: f64,
    part: Part,
}

/// ノーツ1つから落ちてくるもの。span はスライダーの片道、tick は粒の間隔 (ms)。
fn pour(o: &HitObject, span: f64, tick: f64) -> Vec<Item> {
    let (start, x0) = (o.time as f64, (o.x as f64).clamp(0.0, WIDTH));
    if o.kind == Kind::Spinner {
        return vec![]; // バナナは取らなくてもよい
    }
    if o.kind != Kind::Slider || span.is_nan() || span <= 0.0 {
        return vec![Item { time: start, x: x0, part: Part::Fruit }];
    }
    let path = curve_path(o, 2.0);
    let x_at = |u: f64| {
        let f = u.clamp(0.0, 1.0) * (path.len() - 1) as f64;
        let i = (f as usize).min(path.len() - 2);
        let x = path[i].0 + (path[i + 1].0 - path[i].0) * (f - i as f64);
        (x0 + x - o.x as f64).clamp(0.0, WIDTH)
    };
    // (時刻, 経路上の位置, 種類)。種類のないものは、小さい粒の区切りになるだけの目印
    let slides = o.slides.max(1);
    let end = start + span * slides as f64;
    let mut marks = vec![(start, 0.0, Some(Part::Fruit))];
    let ticks: Vec<f64> =
        (1..).map(|k| k as f64 * tick.max(1.0)).take_while(|d| *d < span - 10.0 && *d < 100_000.0).collect();
    for k in 0..slides {
        let from = start + span * k as f64;
        if k % 2 == 0 {
            marks.extend(ticks.iter().map(|d| (from + d, d / span, Some(Part::Drop))));
        } else {
            marks.extend(ticks.iter().rev().map(|d| (from + span - d, d / span, Some(Part::Drop))));
        }
        if k + 1 < slides {
            marks.push((from + span, ((k + 1) % 2) as f64, Some(Part::Turn)));
        }
    }
    let last = (start + (end - start) / 2.0).max(end - 36.0);
    let u = (last - (end - span)) / span;
    marks.push((last, if slides % 2 == 0 { 1.0 - u } else { u }, None));
    marks.push((end, (slides % 2) as f64, Some(Part::Fruit)));
    let mut out = vec![];
    for (k, &(time, u, part)) in marks.iter().enumerate() {
        if let Some(&(before, from, _)) = k.checked_sub(1).map(|k| &marks[k]) {
            let since = (time as i32 - before as i32) as f64;
            let mut gap = since;
            while gap > 100.0 {
                gap /= 2.0;
            }
            let count = if since > 80.0 { (since / gap).round() as usize } else { 0 };
            out.extend((1..count).map(|k| k as f64 * gap).map(|t| Item {
                time: before + t,
                x: x_at(from + t / since * (u - from)),
                part: Part::Tiny,
            }));
        }
        out.extend(part.map(|part| Item { time, x: x_at(u), part }));
    }
    out
}

/// 譜面全体の、受け皿で取るものの列
fn items(bm: &Beatmap) -> Vec<Item> {
    let fall = |o: &HitObject| {
        let tick = bm.red_at(o.time as f64).beat_length / bm.tick_rate.max(0.1);
        let span = if o.kind == Kind::Slider { bm.slider_duration(o) / o.slides as f64 } else { 0.0 };
        pour(o, span, tick)
    };
    let mut out: Vec<Item> = bm.objects.iter().flat_map(fall).collect();
    out.sort_by(|a, b| a.time.total_cmp(&b.time));
    out
}

/// ハイパーダッシュになるかどうかを、ゲームと同じように順に見ていく
#[derive(Clone)]
struct Pace {
    half: f64,
    time: f64,
    x: f64,
    dir: i32,
    /// 同じ向きに続けて動くときの余り
    excess: f64,
}

impl Pace {
    fn new(cs: f64, time: f64, x: f64) -> Self {
        let half = half_width(cs);
        Self { half, time, x, dir: 0, excess: half }
    }

    /// 次が dir の向きにこれより遠いと、ハイパーダッシュになる
    fn edge(&self, time: f64, dir: i32) -> f64 {
        let slack = if dir == self.dir { self.excess } else { self.half };
        (time as i32 - self.time as i32) as f64 - FRAME / 4.0 + slack
    }

    /// 次へ進む。ハイパーダッシュなら true
    fn go(&mut self, time: f64, x: f64) -> bool {
        let dir = if x > self.x { 1 } else { -1 };
        let left = (self.edge(time, dir) - (x - self.x).abs()) as f32;
        self.excess = if left < 0.0 { self.half } else { (left as f64).min(self.half) };
        (self.time, self.x, self.dir) = (time, x, dir);
        left < 0.0
    }
}

/// それぞれ、次へハイパーダッシュになるかどうか
fn hypers(items: &[Item], cs: f64) -> Vec<bool> {
    let mut out = vec![false; items.len()];
    let mut last: Option<(usize, Pace)> = None;
    for (i, it) in items.iter().enumerate().filter(|i| i.1.part != Part::Tiny) {
        match &mut last {
            Some((k, pace)) => {
                out[*k] = pace.go(it.time, it.x);
                *k = i;
            }
            None => last = Some((i, Pace::new(cs, it.time, it.x))),
        }
    }
    out
}

/// speed (px/ms) で動いて、どうしても取れないものの番号。受け皿のいられる範囲を順に追う。
fn missed(items: &[Item], hyper: &[bool], cs: f64, speed: f64) -> Vec<usize> {
    let reach = half_width(cs) * CATCH;
    let mut out = vec![];
    let mut at: Option<(f64, f64, f64)> = None; // (時刻, 範囲)
    let mut from = None; // ハイパーダッシュの出発点
    for (i, it) in items.iter().enumerate() {
        let tiny = it.part == Part::Tiny;
        // どちらへ散らされるかは決まっているが、ここでは取りやすい方とみなす
        let wide = if tiny { reach + SCATTER } else { reach };
        let (mut lo, mut hi) = (it.x - wide, it.x + wide);
        if let Some(x) = from {
            if tiny {
                continue;
            }
            // 1フレーム早く真上に着く。行き過ぎることはない
            if it.x > x { hi = hi.min(it.x + FRAME) } else { lo = lo.max(it.x - FRAME) }
        } else if let Some((t, a, b)) = at {
            let far = (it.time - t) * speed;
            let (a, b) = ((a - far).max(lo), (b + far).min(hi));
            if a <= b + 1e-6 {
                (lo, hi) = (a, b);
            } else {
                out.push(i);
            }
        }
        at = Some((it.time, lo.max(0.0), hi.min(WIDTH)));
        if !tiny {
            from = hyper[i].then_some(it.x);
        }
    }
    out
}

/// この遊び方だけの検査。`check::problems` から呼ばれる。
pub fn problems(bm: &Beatmap) -> Vec<String> {
    let items = items(bm);
    let hyper = hypers(&items, bm.cs);
    let mut out: Vec<String> = missed(&items, &hyper, bm.cs, DASH)
        .iter()
        .map(|i| format!("{:.0}ms: ダッシュしても取れない", items[*i].time))
        .collect();
    // やさしい譜面のハイパーダッシュは、遊べなくはないので、まとめて1件にする
    let jumps: Vec<f64> = (0..items.len()).filter(|i| hyper[*i]).map(|i| items[i].time).collect();
    if let Some(first) = jumps.first()
        && check::stars(bm).is_ok_and(|s| s < PLATTER)
    {
        let n = jumps.len();
        out.push(format!("{first:.0}ms: やさしい譜面なのにハイパーダッシュがある（全部で{n}か所）"));
    }
    out
}

/// 横の動きは、狭めてもこの割合まで
const MOST_EASED: f64 = 0.35;
/// 動きの真ん中は、前後これだけの平均 (ms)
const AROUND: f64 = 1500.0;

/// ★が狙いより高いとき、横の動きを狭めて近づける。時刻もスライダーの長さもそのまま。
/// 狭めた譜面とその★を返す。狭める必要がないか、近づかないなら None。
pub fn ease(bm: &Beatmap, stars: f64) -> Result<Option<(Beatmap, f64)>> {
    ease_some(bm, stars, &|_| true)
}

/// some に当たるノーツだけを狭める `ease`
fn ease_some(bm: &Beatmap, stars: f64, some: &dyn Fn(&HitObject) -> bool) -> Result<Option<(Beatmap, f64)>> {
    let before = check::stars(bm)?;
    if before <= stars {
        return Ok(None);
    }
    let mid = middles(bm);
    let mut best: Option<(Beatmap, f64)> = None;
    let (mut low, mut high) = (MOST_EASED, 1.0);
    for _ in 0..8 {
        let share = (low + high) / 2.0;
        let narrow = |(o, c): (&HitObject, &f64)| if some(o) { squeeze(o, *c, share) } else { o.clone() };
        let objects = bm.objects.iter().zip(&mid).map(narrow).collect();
        let now = Beatmap { objects, ..bm.clone() };
        let got = check::stars(&now)?;
        if got > stars {
            high = share
        } else {
            low = share
        }
        let nearest = best.as_ref().map_or(before - stars, |b| (b.1 - stars).abs());
        if (got - stars).abs() < nearest {
            best = Some((now, got));
        }
    }
    Ok(best)
}

/// それぞれのノーツのころの、動きの真ん中の x。大きな流れは残すので、画面の真ん中には集まらない。
fn middles(bm: &Beatmap) -> Vec<f64> {
    let all: Vec<(f64, f64)> =
        bm.objects.iter().filter(|o| o.kind != Kind::Spinner).map(|o| (o.time as f64, o.x as f64)).collect();
    let middle = |o: &HitObject| {
        let t = o.time as f64;
        let near =
            &all[all.partition_point(|p| p.0 <= t - AROUND)..all.partition_point(|p| p.0 < t + AROUND)];
        let (mut sum, mut weight) = (0.0, 0.0);
        for (at, x) in near {
            let w = 1.0 - (at - t).abs() / AROUND;
            (sum, weight) = (sum + w * x, weight + w);
        }
        if weight > 0.0 { sum / weight } else { o.x as f64 }
    };
    bm.objects.iter().map(middle).collect()
}

/// 横の動きを c を中心に share 倍へ狭める。スライダーは余った長さを縦に使い、長さを変えない。
fn squeeze(o: &HitObject, c: f64, share: f64) -> HitObject {
    let to = |x: f64| c + share * (x - c);
    let mut new = HitObject { x: to(o.x as f64).round() as i32, ..o.clone() };
    if o.kind == Kind::Slider {
        let path = curve_path(o, 32.0);
        let step = o.length / (path.len() - 1) as f64;
        let (mut y, mut up) = ((o.y as f64).clamp(0.0, HEIGHT), false);
        new.y = y.round() as i32;
        new.points = vec![];
        for w in path.windows(2) {
            let dx = share * (w[1].0 - w[0].0);
            let dy = (step * step - dx * dx).max(0.0).sqrt();
            // できるだけ元の向きに。縦にはみ出すときは折り返す
            if (w[1].1 - w[0].1).abs() > 1.0 {
                up = w[1].1 < w[0].1;
            }
            let next = if up { y - dy } else { y + dy };
            if !(0.0..=HEIGHT).contains(&next) {
                up = !up;
            }
            y = if up { y - dy } else { y + dy };
            new.points.push((to(w[1].0).round() as i32, y.round() as i32));
        }
        // 端まで届くよう、少し先まで描いておく
        let (a, b) =
            (new.points.iter().rev().nth(1).copied().unwrap_or((new.x, new.y)), new.points.last_mut());
        if let Some(b) = b {
            let (dx, dy) = (b.0 - a.0, b.1 - a.1);
            *b = (b.0 + (dx as f64 * 0.2).round() as i32, b.1 + (dy as f64 * 0.2).round() as i32);
        }
        new.curve = 'L';
    }
    new
}

/// start..end (ms) だけ差し替えた譜面が前の★を超えたら、差し替えた所の横の動きを狭めて戻す。
/// 曲全体を作るときは狭めて★を合わせているので、差し替えた所だけ難しいままになるのを防ぐ。
pub fn settle(bm: &mut Beatmap, stars: f64, start: i32, end: i32) -> Result<()> {
    if let Some((eased, _)) = ease_some(bm, stars, &|o| o.time >= start && o.end() <= end)? {
        *bm = eased;
    }
    Ok(())
}

/// start..end (ms) だけ差し替えた譜面の境目を直す。つないだせいで、やさしい譜面に急な動きや
/// ハイパーダッシュが生まれるときは、差し替えた側のノーツを、前後に残したノーツの方へ横に寄せる。
pub fn join(bm: &mut Beatmap, stars: f64, start: i32, end: i32) {
    if stars >= RAIN {
        return;
    }
    let inside = |o: &HitObject| o.time >= start && o.end() <= end;
    let Some(a) = bm.objects.iter().position(inside) else { return };
    let b = a + bm.objects[a..].iter().take_while(|o| inside(o)).count();
    let ends = |bm: &Beatmap, k: usize| {
        let o = &bm.objects[k];
        let x = curve_path(o, 2.0).last().map_or(o.x as f64, |p| p.0);
        let tail = if o.kind == Kind::Slider && o.slides % 2 == 1 { x } else { o.x as f64 };
        (o.kind != Kind::Spinner).then_some((o.x as f64, tail))
    };
    let top = if stars < SALAD { Rules::of(stars).top } else { 0.9 };
    for ahead in [true, false] {
        // 境目から中へ向かって、無理がなくなるまで順に寄せる
        let order: Vec<usize> = if ahead { (a..b).collect() } else { (a..b).rev().collect() };
        let mut moved = 0;
        for k in order {
            let Some(n) = (if ahead { k.checked_sub(1) } else { Some(k + 1) }) else { break };
            if n >= bm.objects.len() {
                break;
            }
            let (Some(here), Some(next)) = (ends(bm, k), ends(bm, n)) else { break };
            let (far, wait) = if ahead {
                (here.0 - next.1, bm.objects[k].time - bm.objects[n].end())
            } else {
                (here.1 - next.0, bm.objects[n].time - bm.objects[k].end())
            };
            // もともと離れていたものは、それ以上に離れなければよい
            let was_far = if moved == 0 { 0.0 } else { (far - moved as f64).abs() };
            let limit = (top * wait as f64).max(was_far);
            if far.abs() <= limit {
                break;
            }
            let o = &mut bm.objects[k];
            let (was, by) = (o.x, ((far.abs() - limit).ceil() * far.signum()) as i32);
            let path = if o.kind == Kind::Slider { curve_path(o, 4.0) } else { vec![(o.x as f64, 0.0)] };
            let (lo, hi) = path.iter().fold((f64::MAX, f64::MIN), |m, p| (m.0.min(p.0), m.1.max(p.0)));
            let by = by.clamp((hi - WIDTH).ceil().min(0.0) as i32, lo.floor().max(0.0) as i32);
            o.x -= by;
            o.points.iter_mut().for_each(|p| p.0 -= by);
            moved = was - o.x;
        }
    }
}

// ---- 横の動き -----------------------------------------------------------------

/// 難易度ごとに、どう動かしてよいか。★が届かなくても、ここは緩めない
#[derive(Clone, Copy)]
struct Rules {
    /// 速さの上限 (px/ms)
    top: f64,
    /// 間がこれより短いときは、ダッシュさせない (ms)
    dash: f64,
    /// 続けてダッシュさせてよい数
    dashes: usize,
    /// ハイパーダッシュに使ってよい間 (ms)
    hyper: f64,
    /// 続けてハイパーダッシュさせてよい数
    hypers: usize,
    /// ハイパーダッシュになる境目の手前にあける余裕 (px)
    clear: f64,
}

impl Rules {
    fn of(stars: f64) -> Self {
        let none = f64::INFINITY;
        if stars < SALAD {
            Self { top: 0.42, dash: none, dashes: 0, hyper: none, hypers: 0, clear: 40.0 }
        } else if stars < PLATTER {
            Self { top: 0.8, dash: 125.0, dashes: 2, hyper: none, hypers: 0, clear: 40.0 }
        } else if stars < RAIN {
            Self { top: 1.0, dash: 62.0, dashes: 4, hyper: 125.0, hypers: 1, clear: 30.0 }
        } else if stars < OVERDOSE {
            Self { top: 1.12, dash: 62.0, dashes: 16, hyper: 90.0, hypers: 2, clear: 25.0 }
        } else {
            Self { top: 1.2, dash: 62.0, dashes: 16, hyper: 62.0, hypers: 3, clear: 20.0 }
        }
    }
}

/// 歩きとみなす速さ
const STROLL: f64 = 0.45;
/// 間がこれより長いと、画面の幅ではハイパーダッシュにならない (ms)
const LONGEST_HYPER: f64 = 330.0;

/// 1秒あたりのノーツ数の出発点
fn first_density(stars: f64) -> f64 {
    interp(stars, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.5], &[1.3, 2.3, 3.4, 4.5, 5.6, 6.8, 8.5])
}

fn end_of(n: &Note) -> f64 {
    n.time + n.duration * n.beat
}

/// どのノーツへハイパーダッシュで飛ぶか。強い音から選ぶ。
fn choose_hypers(notes: &[Note], rules: &Rules, manner: f64) -> Vec<bool> {
    let share = interp(manner, &[3.0, 3.5, 4.0, 5.0, 6.0, 8.0], &[0.0, 0.015, 0.04, 0.09, 0.14, 0.24]);
    let share = if rules.hypers < 2 { share.min(0.04) } else { share };
    let gap = |i: usize| notes[i].time - end_of(&notes[i - 1]);
    let mut order: Vec<usize> =
        (1..notes.len()).filter(|&i| (rules.hyper..LONGEST_HYPER).contains(&gap(i))).collect();
    order.sort_by(|&a, &b| notes[b].energy.total_cmp(&notes[a].energy).then(a.cmp(&b)));
    let mut out = vec![false; notes.len()];
    let mut left = (share * notes.len() as f64).round() as usize;
    for i in order {
        if left == 0 {
            break;
        }
        let run = |v: &mut dyn Iterator<Item = usize>| v.take_while(|k| out[*k]).count();
        let (before, after) = (run(&mut (0..i).rev()), run(&mut (i + 1..notes.len())));
        // 短い間のハイパーダッシュは、ほかと続けない
        let quick = |k: usize| k > 0 && k < notes.len() && out[k] && gap(k) < 125.0;
        let alone = gap(i) < 125.0 || quick(i - 1) || quick(i + 1);
        if before + after < if alone { 1 } else { rules.hypers } {
            out[i] = true;
            left -= 1;
        }
    }
    out
}

/// まとまりごとに変える、動き方
#[derive(Clone, Copy)]
enum Motion {
    /// 同じ向きにこの数だけ流して、折り返す
    Flow(u32),
    /// 毎回折り返す
    Zigzag,
}

/// 左右に流しながら置いていく。spread は動く幅の倍率。
fn place(
    notes: &[Note],
    rules: &Rules,
    jumps: &[bool],
    manner: f64,
    spread: f64,
    cs: f64,
    seed: u64,
) -> Vec<HitObject> {
    let int = |v: f64| v.round_ties_even() as i32;
    let rate = interp(manner, &[1.2, 2.0, 3.0, 4.0, 5.0, 6.0], &[0.4, 0.52, 0.68, 0.8, 0.85, 0.9]);
    let zigzags = interp(manner, &[1.5, 3.0, 5.0, 8.0], &[0.15, 0.3, 0.45, 0.9]);
    let longest = if manner < 6.5 { 4 } else { 2 };
    let mut rng = fastrand::Rng::with_seed(seed);
    let mut at = Pace::new(cs, notes.first().map_or(0.0, |n| n.time - 2000.0), 180.0 + 150.0 * rng.f64());
    let mut dir = if rng.bool() { 1 } else { -1 };
    let (mut motion, mut margin) = (Motion::Flow(3), 40.0);
    let (mut run, mut dashes, mut phrase) = (0, 0, 0usize);
    let mut out: Vec<HitObject> = Vec::with_capacity(notes.len());
    for (i, n) in notes.iter().enumerate() {
        if n.new_combo {
            // 4つのうち1つ目と3つ目を同じ動きにして、繰り返しを感じられるようにする
            let part = (phrase / 8 * 4 + [0, 1, 0, 2][phrase % 4]) as u64;
            phrase += 1;
            rng = fastrand::Rng::with_seed(seed.wrapping_mul(31).wrapping_add(part));
            motion = if rng.f64() < zigzags { Motion::Zigzag } else { Motion::Flow(rng.u32(2..=longest)) };
            margin = 30.0 + 70.0 * rng.f64();
        }
        // 使うかどうかにかかわらず同じ数だけ引き、spread を変えても動き方が変わらないようにする
        let (wobble, whim, bend, lean) = (rng.f64(), rng.f64(), rng.f64(), rng.bool());
        let force = interp(n.energy, &[0.4, 1.0], &[0.7, 1.2]) * (0.9 + 0.2 * wobble);
        let after_hyper = i > 0 && jumps[i - 1];
        let near_hyper = jumps[i] || after_hyper || jumps.get(i + 1) == Some(&true);

        // 向き: 動き方に従い、強い音ではときどき流れを変える
        let turn = match motion {
            Motion::Zigzag => run >= 1,
            Motion::Flow(n) => run >= n,
        } || n.energy > 0.95 && whim < 0.3;
        if turn && !(after_hyper && rules.hypers < 3) {
            (dir, run) = (-dir, 0);
        }
        let wait = n.time - at.time;
        let room = |x: f64, dir: i32, margin: f64| (if dir > 0 { WIDTH - x } else { x }) - margin;
        let limit = |dir: i32| {
            let walk = wait < rules.dash || dashes >= rules.dashes || near_hyper && rules.hypers < 2;
            let far = if walk {
                // 折り返すときは、皿の端で取れる分だけ遠くてもよい
                STROLL.min(rules.top) * wait + if dir == at.dir { 0.0 } else { 0.5 * at.half }
            } else {
                rules.top * wait
            };
            far.min(at.edge(n.time, dir) - rules.clear).max(0.0)
        };
        let want = rate * wait.min(450.0) * spread * force;
        let leap = [dir, -dir].into_iter().find(|d| at.edge(n.time, *d) + 20.0 < room(at.x, *d, 24.0));
        let step = if let Some(d) = leap.filter(|_| jumps[i]) {
            dir = d;
            (at.edge(n.time, d) + 20.0 + 60.0 * (force - 0.6).max(0.0)).min(room(at.x, d, 24.0))
        } else {
            let fits = |d: i32| want.min(limit(d)).min(room(at.x, d, margin));
            if fits(dir) < 0.75 * want.min(limit(dir)) && fits(-dir) > fits(dir) {
                (dir, run) = (-dir, 0);
            }
            fits(dir).max(8.0)
        };
        let x = (at.x + step * dir as f64).round().clamp(0.0, WIDTH);
        dashes = if (x - at.x).abs() > WALK * wait { dashes + 1 } else { 0 };
        run += 1;
        at.go(n.time, x);

        let mut o = HitObject::circle(int(n.time), x as i32, 192);
        o.new_combo = n.new_combo;
        o.hitsound = n.sounds.first().copied().unwrap_or(0);
        if n.slider {
            let span = n.duration * n.beat / n.slides as f64;
            let turn = match motion {
                Motion::Zigzag => true,
                Motion::Flow(n) => run >= n,
            } && !jumps[i];
            if turn {
                (dir, run) = (-dir, 0);
            }
            let want = (rate * span * spread * force).min(rules.top.min(0.9) * span).min(n.px);
            let fits = |d: i32| want.min(room(x, d, margin));
            if fits(dir) < 0.6 * want && fits(-dir) > fits(dir) {
                (dir, run) = (-dir, 0);
            }
            run += 1;
            let bend = [0.0, 0.0, 0.8, -0.8, 1.3, -1.3][(bend * 6.0) as usize % 6];
            let up = if lean { 1.0 } else { -1.0 };
            (o.kind, o.slides, o.length) = (Kind::Slider, n.slides, n.px);
            o.end_time = int(n.time + n.duration * n.beat);
            o.edge_sounds = n.sounds.clone();
            shape(&mut o, fits(dir).max(0.0) * dir as f64, bend, up);
            for p in pour(&o, span, n.beat).iter().skip(1).filter(|p| p.part != Part::Tiny) {
                at.go(p.time, p.x);
            }
            dashes = 0;
        }
        out.push(o);
    }
    out
}

/// 長さを変えずに、終わりが横に dx だけずれた形にする。余った長さは縦に使う。
fn shape(o: &mut HitObject, dx: f64, bend: f64, up: f64) {
    for bend in [bend, 0.0] {
        let chord = if bend == 0.0 { o.length } else { o.length * (bend / 2.0).sin() / (bend / 2.0) };
        let a = (dx / chord).clamp(-0.98, 0.98).acos() * up - bend / 2.0;
        let at = |q: f64| {
            if bend == 0.0 {
                return (q * o.length * a.cos(), q * o.length * a.sin());
            }
            let (r, b) = (o.length / bend, a + bend * q);
            (r * (b.sin() - a.sin()), r * (a.cos() - b.cos()))
        };
        let (lo, hi) =
            (0..=16).map(|k| at(k as f64 / 16.0).1).fold((0f64, 0f64), |m, y| (m.0.min(y), m.1.max(y)));
        o.y = (192.0 - (lo + hi) / 2.0).round() as i32;
        let point = |q: f64| {
            let p = at(q);
            (o.x + p.0.round() as i32, o.y + p.1.round() as i32)
        };
        // 端まで届くよう、少し先まで描いておく
        (o.curve, o.points) =
            if bend == 0.0 { ('L', vec![point(1.03)]) } else { ('P', vec![point(0.515), point(1.03)]) };
        if curve_path(o, 6.0).iter().all(|p| (6.0..=WIDTH - 6.0).contains(&p.0)) {
            return;
        }
    }
}

/// 狙いの割合までスライダーを減らす。スライダーの終わりに音があり、前後と gap 目盛り以上離れていれば、
/// そこは円として残す。
fn thin_sliders(old: Vec<u8>, share: f64, seed: u64, gap: usize, sounds: &dyn Fn(usize) -> bool) -> Vec<u8> {
    let mut new = trim_sliders(old.clone(), share, seed);
    for i in (0..old.len()).filter(|i| old[*i] == TAIL) {
        let near = &old[(i + 1).saturating_sub(gap)..(i + gap).min(old.len())];
        if new[i] != TAIL && sounds(i) && !near.iter().any(|l| is_hit(*l)) {
            new[i] = CIRCLE;
        }
    }
    new
}

/// 音は鳴っているのにノーツのない長い所を、スピナーで埋める。
fn add_spinners(objects: &mut Vec<HitObject>, g: &Grid, act: &[bool]) {
    const SHORTEST: i32 = 1000;
    let ticks: Vec<i32> = g.times.iter().map(|t| (t * 1000.0).round_ties_even() as i32).collect();
    let mut out: Vec<HitObject> = vec![];
    let mut combo = false;
    for mut o in std::mem::take(objects).into_iter().map(Some).chain([None]) {
        if let Some(last) = out.last().map(|l| l.end()) {
            // 前後には、受け皿を戻す時間を残す
            let first = ticks.partition_point(|t| *t <= last);
            let beat = (g.beat[first.min(g.len() - 1)] * 1000.0) as i32;
            let from = ticks.partition_point(|t| *t < last + (beat / 2).max(250) - 2);
            let until = o.as_ref().map_or(i32::MAX, |o| o.time - beat.max(250) + 2);
            let n = (from..ticks.len()).take_while(|k| act[*k] && ticks[*k] <= until).count();
            let whole = act[first.min(from)..from].iter().all(|a| *a);
            // 途中で音が途切れるなら、次のノーツの前までは埋めない
            let whole = whole && (o.is_none() || ticks.get(from + n).is_none_or(|t| *t > until));
            if whole && n > 0 && ticks[from + n - 1] - ticks[from] >= SHORTEST.max(3 * beat) {
                let mut s = HitObject::circle(ticks[from], 256, 192);
                (s.kind, s.end_time, s.new_combo) = (Kind::Spinner, ticks[from + n - 1], true);
                out.push(s);
                combo = true;
            }
        }
        if let Some(o) = &mut o {
            o.new_combo |= std::mem::take(&mut combo);
        }
        out.extend(o);
    }
    *objects = out;
}

// ---- ★合わせ -------------------------------------------------------------------

/// スライダーの割合の標準
const SLIDERS: f64 = 0.35;
/// 動く幅の倍率の範囲
const NARROW: f64 = 0.4;
const WIDE: f64 = 1.5;

pub fn make_map(song: &Song, stars: f64, opt: &Options, log: &dyn Fn(&str)) -> Result<Made> {
    let stars = stars.clamp(1.0, 9.0);
    let f = &song.features;
    let g = Grid::new(&song.tempo, (song.start - 0.05).max(0.0), song.end, song.div);
    let sound = active_ticks(song, &g);
    let seconds: f64 = g.beat.iter().zip(&sound).filter(|x| *x.1).map(|x| x.0 / g.div as f64).sum();
    if seconds < 3.0 {
        bail!("譜面を置ける区間がほとんどありません");
    }
    let power = rhythm::strength(f, &g);
    let top = quantile(&power, 0.9).max(1e-6);
    let usual = quantile(&power, 0.4) as f32;
    let energy: Vec<f64> = power.iter().map(|p| *p as f64 / top).collect();
    let shell = timing_shell(song, stars, opt);
    let rules = Rules::of(stars);
    let share = opt.slider.unwrap_or(SLIDERS);
    let base = first_density(stars) * seconds * opt.density;
    // 難易度に合わない細かいリズムは使わない
    let gap = interp(stars, &[1.2, 2.0, 2.7, 3.0, 3.4, 4.2], &[0.4, 0.24, 0.15, 0.1, 0.08, 0.0]);
    let gap = ((gap / (median(&g.beat) / g.div as f64) - 1e-6).ceil() as usize).max(1);
    let mut act = sound.clone();
    if gap > 1 && g.div == 4 {
        // 目の粗いリズムは、拍と裏拍だけに乗せる
        act.iter_mut().zip(&g.pos).for_each(|(a, pos)| *a &= pos.is_multiple_of(2));
        if act.iter().filter(|a| **a).count() < 8 {
            act = sound.clone(); // 細かい所にしか音がない
        }
    }
    let (mut density, mut spread) = (1.0, 1.0);
    // 折り返しの多さをどの★の流儀にするか。幅を広げても★が届かないときは、上の★の流儀を借りる
    let mut manner = stars;
    let (mut narrow, mut wide) = (0.0f64, f64::INFINITY); // 狭すぎた倍率と、広すぎた倍率
    let mut notes: Vec<Note> = vec![];
    let mut best: Option<Made> = None;
    let mut most = WIDE;
    let mut fresh = true;
    for _ in 0..28 {
        if std::mem::take(&mut fresh) {
            let count = ((base * density).round() as usize).max(8);
            let labels = rhythm::by_rules_apart(f, &g, stars, count, Some(&act), gap);
            let labels = thin_sliders(labels, share, opt.seed, gap, &|i| act[i] && power[i] >= usual);
            notes = to_notes(&labels, &g, song, &shell, stars, &energy);
            (narrow, wide) = (0.0, f64::INFINITY);
        }
        let jumps = choose_hypers(&notes, &rules, manner);
        let mut objects = place(&notes, &rules, &jumps, manner, spread, shell.cs, opt.seed);
        add_spinners(&mut objects, &g, &sound);
        let mut bm = Beatmap { objects, ..shell.clone() };
        set_breaks(&mut bm);
        let got = check::stars(&bm)?;
        log(&format!(
            "★{got:.2}（目標 {stars:.2}）  密度×{density:.2} 幅×{spread:.2}  {} ノーツ",
            bm.objects.len()
        ));
        let off = (got - stars).abs();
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
        if off < 0.04 {
            break;
        }
        if got < stars {
            narrow = narrow.max(spread)
        } else {
            wide = wide.min(spread)
        }
        let stuck = wide - narrow < 0.01;
        if got < stars && (spread >= most || stuck) {
            // 幅だけでは届かないので、折り返しを増やし、それでも足りなければノーツも少しずつ増やす
            if manner > stars + 4.0 {
                break;
            }
            if manner > stars + 0.7 {
                density = (density * 1.07f64).min(density.max(1.7 / opt.density));
            }
            (manner, most, fresh) = (manner + 0.4, most + 0.1, true);
        } else if got > stars && (spread <= NARROW || stuck) {
            (density, fresh) = (density * 0.9, true);
        } else {
            let guess = (spread * (stars / got.max(0.1)).powf(1.4).clamp(0.6, 1.6)).clamp(NARROW, most);
            spread = if guess > narrow && guess < wide { guess } else { (narrow + wide.min(most)) / 2.0 };
        }
    }
    let mut best = best.unwrap();
    best.issues = check::problems(&best.beatmap, f.duration * 1000.0);
    if best.stars < stars - 0.3 {
        best.issues.push(format!("この曲では、★{:.1} より難しくできませんでした", best.stars));
    }
    Ok(best)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::{click_song, extract};
    use crate::generate::{Engine, Hints, splice};
    use crate::npz::{Data, Npz};
    use crate::osufile::{Mode, TimingPoint, parse};

    fn song() -> Song {
        Song::from_features(extract(&click_song(150.0, 0.2, 60.0)), Hints::default()).unwrap()
    }

    fn options(seed: u64) -> Options {
        Options { engine: Engine::Rule, mode: Mode::Catch, seed, ..Default::default() }
    }

    /// 本家のAIが作った譜面
    fn by_ai() -> Beatmap {
        let mut z = Npz::read(std::fs::File::open("tests/data/catch_replay.npz").unwrap()).unwrap();
        let Data::I8(v) = z.take("catch.want").unwrap().data else { panic!() };
        parse(&String::from_utf8(v.into_iter().map(|b| b as u8).collect()).unwrap())
    }

    fn jumps(bm: &Beatmap) -> Vec<Item> {
        let all = items(bm);
        let hyper = hypers(&all, bm.cs);
        all.into_iter().zip(hyper).filter(|i| i.1).map(|i| i.0).collect()
    }

    /// rosu-pp の★計算を、こちらの粒とハイパーダッシュの判定を使って写したもの。
    /// 同じ★になれば、粒の時刻と位置も、どこがハイパーダッシュかも合っている。
    fn stars_by_hand(bm: &Beatmap) -> f64 {
        let half = half_width(bm.cs) * CATCH * (1.0 - (bm.cs - 5.5).max(0.0) * 0.0625);
        let all: Vec<Item> = items(bm).into_iter().filter(|i| i.part != Part::Tiny).collect();
        let hyper = hypers(&all, bm.cs);
        let mut pace = Pace::new(bm.cs, all[0].time, all[0].x);
        let mut player = all[0].x * 41.0 / half;
        let (mut sum, mut peak, mut peaks) = (0.0, 0.0f64, vec![]);
        let (mut past, mut exact, mut waits) = (0.0f64, [0.0f64; 2], [0.0f64; 2]);
        let mut section = ((all[1].time / 750.0).ceil()) * 750.0;
        for i in 1..all.len() {
            let (a, b) = (all[i - 1], all[i]);
            let clear = pace.edge(b.time, if b.x > a.x { 1 } else { -1 }) - (b.x - a.x).abs();
            pace.go(b.time, b.x);
            let (x, delta) = (b.x * 41.0 / half, b.time - a.time);
            while b.time > section {
                peaks.push(peak);
                peak = sum * 0.2f64.powf((section - a.time) / 1000.0);
                section += 750.0;
            }
            let wait = delta.max(40.0);
            let now = player.clamp(x - 25.0, x + 25.0);
            let (moved, full) = (now - player, x - player);
            player = if hyper[i - 1] { x } else { now };
            let w = wait + 16.0;
            let mut d = moved.abs().powf(1.3) / 510.0;
            if moved.abs() > 0.1 {
                if past.abs() > 0.1 && moved.signum() != past.signum() {
                    d += 21.0 / (waits[0] + 16.0).sqrt()
                        * (moved.abs().min(50.0) / 50.0)
                        * (past.abs().min(70.0) / 70.0).max(0.38)
                        * (1.0 - (w / 1000.0).powi(3)).max(0.0);
                }
                d += 12.5 * moved.abs().min(82.0) / 246.0 / w.sqrt();
            }
            let clear = if hyper[i - 1] { 0.0 } else { clear };
            if clear <= 20.0 {
                let edge = if hyper[i - 1] { 0.0 } else { 5.7 };
                d *= 1.0 + edge * (20.0 - clear) / 20.0 * (wait.min(265.0) / 265.0).powf(1.5);
            }
            let same = |a: f64, b: f64| (a - b).abs() < 1e-3;
            if i > 2
                && full.abs() <= 82.0
                && same(full, -exact[0])
                && same(exact[0], -exact[1])
                && same(wait, waits[0])
                && same(wait, waits[1])
            {
                d = 0.0;
            }
            (past, exact, waits) = (moved, [full, exact[0]], [wait, waits[0]]);
            sum = sum * 0.2f64.powf(delta / 1000.0) + d / w;
            peak = peak.max(sum);
        }
        peaks.push(peak);
        peaks.sort_by(|a, b| b.total_cmp(a));
        peaks.iter().zip(0..).map(|(p, k)| p * 0.94f64.powi(k)).sum::<f64>().sqrt() * 4.59
    }

    #[test]
    fn eases_by_narrowing() {
        let old = by_ai();
        let was = check::stars(&old).unwrap();
        let all = items(&old);
        for down in [0.3, 0.8] {
            let (new, got) = ease(&old, was - down).unwrap().unwrap();
            assert!((got - was + down).abs() < 0.1, "{was} {got}");
            assert_eq!(check::stars(&new).unwrap(), got);
            let now = items(&new);
            // 落ちてくるものの数も時刻も変わらず、横の動きだけが同じ割合で狭くなる
            assert_eq!(now.len(), all.len());
            assert!(now.iter().zip(&all).all(|(a, b)| a.time == b.time && a.part == b.part));
            let moved =
                |v: &[Item]| v.windows(2).map(|w| (w[1].x - w[0].x).abs()).sum::<f64>() / v.len() as f64;
            assert!(moved(&now) < moved(&all));
            assert!(missed(&now, &hypers(&now, new.cs), new.cs, DASH).is_empty());
            for (a, b) in new.objects.iter().zip(&old.objects).filter(|o| o.1.kind == Kind::Slider) {
                assert_eq!(
                    (a.time, a.end_time, a.length, a.slides),
                    (b.time, b.end_time, b.length, b.slides)
                );
                let (p, q) = (curve_path(a, 8.0), curve_path(b, 8.0));
                let wide = |p: &[(f64, f64)]| {
                    let (lo, hi) = p.iter().fold((f64::MAX, f64::MIN), |m, p| (m.0.min(p.0), m.1.max(p.0)));
                    hi - lo
                };
                assert!(wide(&p) <= wide(&q) + 8.0, "{} {}", wide(&p), wide(&q));
            }
        }
        // 狙いより低いものには触らない
        assert!(ease(&old, was + 0.1).unwrap().is_none());
    }

    #[test]
    fn settles_only_the_new_part() {
        let old = by_ai();
        let was = check::stars(&old).unwrap();
        let (start, end) = (old.objects[0].time, old.objects[old.objects.len() * 2 / 3].time);
        let mut new = old.clone();
        settle(&mut new, was - 0.2, start, end).unwrap();
        let got = check::stars(&new).unwrap();
        assert!((got - was + 0.2).abs() < 0.1, "{was} {got}");
        assert_eq!(new.objects.len(), old.objects.len());
        let same = |(a, b): (&HitObject, &HitObject)| (a.x, a.y, &a.points) == (b.x, b.y, &b.points);
        let pairs = || new.objects.iter().zip(&old.objects);
        assert!(pairs().filter(|p| p.1.time < start || p.1.end() > end).all(same));
        assert!(!pairs().all(same));
        let mut kept = old.clone();
        settle(&mut kept, was + 0.1, start, end).unwrap();
        assert!(kept.objects.iter().zip(&old.objects).all(same));
    }

    #[test]
    fn agrees_with_rosu() {
        let s = song();
        let mut maps = vec![by_ai()];
        maps.extend([2.0, 5.5].map(|x| make_map(&s, x, &options(1), &|_| {}).unwrap().beatmap));
        for bm in maps {
            let map = rosu_pp::Beatmap::from_bytes(bm.dumps().as_bytes()).unwrap();
            let a = rosu_pp::Difficulty::new().calculate_for_mode::<rosu_pp::catch::Catch>(&map).unwrap();
            let count = |p: &[Part]| items(&bm).iter().filter(|i| p.contains(&i.part)).count() as u32;
            let got = (count(&[Part::Fruit, Part::Turn]), count(&[Part::Drop]), count(&[Part::Tiny]));
            assert_eq!(got, (a.n_fruits, a.n_droplets, a.n_tiny_droplets), "{}", bm.version);
            let by_hand = stars_by_hand(&bm);
            assert!((by_hand - a.stars).abs() < 0.01, "{}: {by_hand} {}", bm.version, a.stars);
        }
    }

    #[test]
    fn makes_clean_maps() {
        let s = song();
        for stars in [1.6, 2.4, 3.3, 4.5, 5.6] {
            let m = make_map(&s, stars, &options(1), &|_| {}).unwrap();
            assert!(m.issues.is_empty(), "{stars}: {:?}", m.issues);
            assert!((m.stars - stars).abs() < 0.15, "{stars}: {}", m.stars);
            let (b, all) = (&m.beatmap, items(&m.beatmap));
            assert_eq!(make_map(&s, stars, &options(1), &|_| {}).unwrap().beatmap.dumps(), b.dumps());
            assert_ne!(make_map(&s, stars, &options(2), &|_| {}).unwrap().beatmap.dumps(), b.dumps());
            // ハイパーダッシュは難しいものだけ。Cup は歩くだけで取れる
            let n = jumps(b).len();
            assert!(
                if stars < PLATTER { n == 0 } else { stars < RAIN && n * 40 < b.objects.len() || n > 0 },
                "{stars}: {n}"
            );
            assert!(n * 4 < b.objects.len(), "{stars}: {n}");
            if stars < SALAD {
                assert!(missed(&all, &vec![false; all.len()], b.cs, WALK).is_empty());
            }
            // 端に張り付かず、同じ所に積み上がらない
            let edge = all.iter().filter(|i| !(40.0..=472.0).contains(&i.x)).count();
            assert!(edge * 5 < all.len(), "{stars}: {edge}/{}", all.len());
            let heads: Vec<i32> = b.objects.iter().map(|o| o.x).collect();
            assert!(!heads.windows(4).any(|w| w.iter().all(|x| (x - w[0]).abs() < 8)), "{stars}");
            let (lo, hi) = (heads.iter().min().unwrap(), heads.iter().max().unwrap());
            assert!(hi - lo > 300, "{stars}: {lo}..{hi}");
        }
    }

    #[test]
    fn density_changes_the_count() {
        // 裏拍にも音がある曲
        let s = Song::from_features(extract(&click_song(300.0, 0.2, 60.0)), Hints::default()).unwrap();
        let count = |density| {
            let m = make_map(&s, 3.0, &Options { density, ..options(1) }, &|_| {}).unwrap();
            assert!((m.stars - 3.0).abs() < 0.15, "{density}: {}", m.stars);
            m.beatmap.objects.len()
        };
        let (few, usual, many) = (count(0.7), count(1.0), count(1.3));
        assert!(few < usual && usual < many && few * 6 < many * 5, "{few} {usual} {many}");
    }

    #[test]
    fn splice_makes_no_new_jumps() {
        let s = song();
        for stars in [1.7, 2.5, 3.2] {
            let make = |seed| make_map(&s, stars, &options(seed), &|_| {}).unwrap();
            let a = make(1);
            for seed in 2..8 {
                let b = make(seed);
                let c = splice(&s, &a, &b, 20_000, 30_000).unwrap();
                assert!(c.issues.is_empty(), "{stars}: {:?}", c.issues);
                let all = items(&c.beatmap);
                let edge = jumps(&c.beatmap)
                    .iter()
                    .filter(|i| {
                        (19_000.0..21_000.0).contains(&i.time) || (29_000.0..31_000.0).contains(&i.time)
                    })
                    .count();
                assert_eq!(edge, 0, "{stars}");
                if stars < SALAD {
                    assert!(missed(&all, &vec![false; all.len()], c.beatmap.cs, WALK).is_empty());
                }
                let outside = |m: &Made| -> Vec<_> {
                    let o = m.beatmap.objects.iter();
                    o.filter(|o| o.end() < 20_000 || o.time > 30_000).cloned().collect()
                };
                assert_eq!(outside(&a), outside(&c));
            }
        }
    }

    #[test]
    fn finds_what_cannot_be_caught() {
        let map = |objects: Vec<HitObject>| Beatmap {
            objects,
            timing: vec![TimingPoint::red(0.0, 400.0, 4)],
            mode: 2,
            ..Default::default()
        };
        let at = |t, x| HitObject::circle(t, x, 192);
        // 遠くても、ハイパーダッシュになるので取れる。ただし、やさしい譜面では知らせる
        let far = map(vec![at(0, 20), at(200, 490), at(1000, 480)]);
        assert_eq!(jumps(&far).len(), 1);
        let found = problems(&far);
        assert!(found.len() == 1 && found[0].contains("ハイパーダッシュ"), "{found:?}");
        // 速すぎるスライダーの小さい粒には、ハイパーダッシュがない
        let wild = HitObject {
            kind: Kind::Slider,
            slides: 1,
            length: 480.0,
            points: vec![(490, 192)],
            end_time: 1000 + 190,
            ..at(1000, 10)
        };
        let mut m = map(vec![wild]);
        m.slider_multiplier = 480.0 / 190.0 * 4.0;
        assert!(!problems(&m).is_empty());
        // 本家のAIの譜面には、取れない所はない
        let mut ai = by_ai();
        assert_eq!(problems(&ai), Vec::<String>::new());
        ai.objects.iter_mut().for_each(crate::osufile::fit_inside); // 組み立てのときと同じ
        // 縦に長すぎるスライダーは、落ちてくるだけなので構わない
        let tall = HitObject { points: vec![(100, 600)], length: 240.0, ..ai.objects[0].clone() };
        ai.objects[0] = HitObject { x: 100, y: 300, curve: 'L', ..tall };
        ai.objects[0].end_time = ai.objects[0].time + ai.slider_duration(&ai.objects[0]).round() as i32;
        assert_eq!(check::problems(&ai, 1e9), Vec::<String>::new());
    }

    #[test]
    fn long_gaps_get_a_spinner() {
        let s = song();
        let g = Grid::new(&s.tempo, 0.0, 30.0, 4);
        let ms = |beats: i32| (s.tempo.segments[0].time * 1000.0) as i32 + beats * 400;
        let act = vec![true; g.len()];
        let mut o = vec![HitObject::circle(ms(4), 100, 192), HitObject::circle(ms(20), 100, 192)];
        add_spinners(&mut o, &g, &act);
        let kinds: Vec<_> = o.iter().map(|o| o.kind).collect();
        assert_eq!(kinds, [Kind::Circle, Kind::Spinner, Kind::Circle, Kind::Spinner]);
        assert!(o[1].time - o[0].time >= 250 && o[2].time - o[1].end_time >= 250);
        assert!(o[2].new_combo);
    }
}
