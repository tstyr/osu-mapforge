//! モデルが書いた出来事の列 → 譜面。

use super::tokens::{Event, Kind};
use super::{mania, taiko};
use crate::osufile::{self, Beatmap, HitObject, Mode, P, TimingPoint, control_path, dist, fit_inside};

/// 座標は 32px のマス + 2px 刻みの補正で書かれている。マスは左上 (-256, -256) から 33 列
const CELL: i32 = 32;
const COLUMNS: i32 = 33;
const REFINE: i32 = 2;

/// 1つの点（円、スライダーの頭・途中・終わりなど）
#[derive(Clone, Debug)]
pub(super) struct Group {
    pub kind: Kind,
    pub time: Option<i32>,
    at: P,
    column: Option<i32>,
    pub new_combo: bool,
    /// (効果音, 通常音, 追加音)
    pub sounds: Vec<(i32, i32, i32)>,
    pub volumes: Vec<i32>,
    pub speed: Option<f64>,
}

pub(super) fn groups(events: &[Event], reds: &[TimingPoint]) -> Vec<Group> {
    let empty = Group {
        kind: Kind::Circle,
        time: None,
        at: (f64::NAN, 0.0),
        column: None,
        new_combo: false,
        sounds: vec![],
        volumes: vec![],
        speed: None,
    };
    let mut out = vec![];
    let mut g = empty.clone();
    let mut last = (256.0, 192.0);
    for (i, e) in events.iter().enumerate() {
        let next = events.get(i + 1);
        match e.kind {
            Kind::Time => {
                let snap = next.filter(|n| n.kind == Kind::Snap).map_or(0, |n| n.value);
                g.time = Some(if snap > 0 { resnap(e.value, reds, snap) } else { e.value });
            }
            Kind::Pos => {
                let (dx, dy) = match next.filter(|n| n.kind == Kind::PosRefine) {
                    Some(n) => (n.value % (CELL / REFINE) * REFINE, n.value / (CELL / REFINE) * REFINE),
                    None => (CELL / 2, CELL / 2),
                };
                g.at = (
                    ((e.value % COLUMNS - 8) * CELL + dx) as f64,
                    ((e.value / COLUMNS - 8) * CELL + dy) as f64,
                );
            }
            Kind::Column => g.column = Some(e.value),
            Kind::NewCombo => g.new_combo = true,
            Kind::Hitsound => {
                let v = e.value;
                g.sounds.push((v % 8 * 2, v / 8 % 3 + 1, v / 24 % 3 + 1));
            }
            Kind::Volume => g.volumes.push(e.value),
            Kind::ScrollSpeed => g.speed = Some(e.value as f64 / 100.0),
            _ if e.closes_group() => {
                let mut done = std::mem::replace(&mut g, empty.clone());
                done.kind = e.kind;
                if e.needs_time() && done.time.is_none() {
                    continue; // 時刻が抜けた点は置きようがない
                }
                if done.at.0.is_nan() {
                    done.at = last;
                }
                last = if e.kind == Kind::SpinnerEnd { (256.0, 192.0) } else { done.at };
                out.push(done);
            }
            _ => {}
        }
    }
    out
}

/// 1拍を divisor 等分した目盛りのうち、より粗い目盛りには乗らないものへ寄せる。
fn resnap(time: i32, reds: &[TimingPoint], divisor: i32) -> i32 {
    let coarser: &[i32] = match divisor {
        1 => &[],
        4 => &[2],
        6 => &[2, 3],
        8 => &[4],
        9 => &[3],
        10 => &[2, 5],
        12 => &[4, 6],
        14 => &[2, 7],
        15 => &[3, 5],
        16 => &[8],
        _ => &[1],
    };
    const MARGIN: f64 = 20.0;
    let ticks = |red: &TimingPoint, d: i32| -> [i32; 4] {
        let tick = red.beat_length / d as f64;
        let base = time as f64 - (time as f64 - red.time.round_ties_even()).rem_euclid(tick);
        [-1.0, 0.0, 1.0, 2.0].map(|k| (base + k * tick) as i32)
    };
    let fine = |red: &TimingPoint| -> Vec<i32> {
        let skip: Vec<i32> = coarser.iter().flat_map(|c| ticks(red, *c)).collect();
        ticks(red, divisor).into_iter().filter(|t| !skip.contains(t)).collect()
    };
    let k = reds.partition_point(|p| p.time <= time as f64).saturating_sub(1);
    let start = reds[k].time.round_ties_even();
    let end = reds.get(k + 1).map_or(f64::INFINITY, |n| n.time.round_ties_even());
    // 最初の赤線より前も、同じ拍が続いているとみなす
    let start = if k == 0 { f64::MIN } else { start };
    let inside = |t: i32, lo: f64, hi: f64| t as f64 >= lo && t as f64 <= hi;
    let mut all: Vec<i32> =
        fine(&reds[k]).into_iter().filter(|t| inside(*t, start - MARGIN, end + MARGIN)).collect();
    if k > 0 {
        all.extend(fine(&reds[k - 1]).into_iter().filter(|t| inside(*t, f64::MIN, start + MARGIN)));
    }
    if let Some(n) = reds.get(k + 1) {
        all.extend(fine(n).into_iter().filter(|t| inside(*t, end - MARGIN, f64::MAX)));
    }
    all.into_iter().min_by_key(|t| (t - time).abs()).unwrap_or(time)
}

#[derive(Clone, Copy, Debug)]
pub(super) enum Change {
    Speed(f64),
    Volume(i32),
    Kiai(bool),
}

/// events を shell（設定と赤線だけの譜面）に載せる。kiai は秒。
pub fn assemble(shell: &Beatmap, events: &[Event], kiai: &[(f64, f64)]) -> Beatmap {
    let mut bm = Beatmap { objects: vec![], ..shell.clone() };
    bm.timing.retain(|p| p.uninherited);
    let mut changes: Vec<(i32, Change)> = vec![];
    for (a, b) in kiai {
        let ms = |t: &f64| (t * 1000.0).round() as i32;
        changes.extend([(ms(a), Change::Kiai(true)), (ms(b), Change::Kiai(false))]);
    }
    if bm.game() == Mode::Taiko {
        let (notes, with) = taiko::notes(events, &bm.timing);
        bm.objects = notes;
        changes.extend(with);
        add_green_lines(&mut bm, changes);
        crate::taiko::fit_rolls(&mut bm);
        return bm;
    }
    if let Some(keys) = bm.keys() {
        bm.objects = notes(events, &bm.timing, keys);
        mania::tidy(&mut bm);
        add_green_lines(&mut bm, changes);
        return bm;
    }
    let (mut spinner, mut slider): (Option<Group>, Option<Group>) = (None, None);
    let mut anchors: Vec<(char, P)> = vec![];
    let mut tail: Option<Group> = None;
    for g in groups(events, &bm.timing) {
        let time = g.time.unwrap_or(0);
        let base = |g: &Group| {
            let mut o = HitObject::circle(g.time.unwrap_or(0), g.at.0 as i32, g.at.1 as i32);
            o.new_combo = g.new_combo;
            o
        };
        match g.kind {
            Kind::Circle => {
                let mut o = base(&g);
                if let Some(s) = g.sounds.first() {
                    (o.hitsound, o.sample) = (s.0, (s.1, s.2));
                }
                changes.extend(g.volumes.first().map(|v| (time, Change::Volume(*v))));
                bm.objects.push(o);
            }
            Kind::Spinner => spinner = Some(g),
            Kind::SpinnerEnd => {
                let Some(s) = spinner.take().filter(|s| s.time < g.time) else {
                    continue;
                };
                let mut o = HitObject::circle(s.time.unwrap_or(0), 256, 192);
                (o.kind, o.end_time, o.new_combo) = (osufile::Kind::Spinner, time, true);
                if let Some(s) = g.sounds.first() {
                    (o.hitsound, o.sample) = (s.0, (s.1, s.2));
                }
                changes.extend(g.volumes.first().map(|v| (time, Change::Volume(*v))));
                bm.objects.push(o);
            }
            Kind::SliderHead => {
                slider = Some(g);
                anchors.clear();
                tail = None;
            }
            Kind::BezierAnchor => anchors.push(('B', g.at)),
            Kind::PerfectAnchor => anchors.push(('P', g.at)),
            Kind::CatmullAnchor => anchors.push(('C', g.at)),
            Kind::RedAnchor => anchors.extend([('B', g.at); 2]),
            Kind::LastAnchor => {
                // 位置は最初のもの、時刻と音は最後のものを使う
                if tail.is_none() {
                    anchors.push(('B', g.at));
                }
                tail = Some(g);
            }
            Kind::SliderEnd => {
                let (Some(head), Some(tail)) = (slider.take(), tail.take()) else {
                    continue;
                };
                let o = base(&head);
                if let Some(o) = finish_slider(&bm, o, &head, &anchors, &tail, &g, &mut changes) {
                    bm.objects.push(o);
                }
            }
            _ => {}
        }
    }
    bm.objects.sort_by_key(|o| o.time);
    shorten_early_sliders(&mut bm, &changes);
    add_green_lines(&mut bm, changes);
    for o in &mut bm.objects {
        fit_inside(o);
    }
    let ends: Vec<f64> = bm.objects.iter().map(|o| o.time as f64 + bm.slider_duration(o)).collect();
    for (o, end) in bm.objects.iter_mut().zip(ends) {
        if o.kind == osufile::Kind::Slider {
            o.end_time = end.round_ties_even() as i32;
        }
    }
    bm
}

/// mania のノーツ。終わりの書かれていない長押しは捨てる。
fn notes(events: &[Event], reds: &[TimingPoint], keys: i32) -> Vec<HitObject> {
    let mut open: Vec<Option<HitObject>> = vec![None; keys as usize];
    let mut out = vec![];
    for g in groups(events, reds) {
        let (Some(time), Some(c)) = (g.time, g.column.filter(|c| *c < keys)) else {
            continue;
        };
        let mut o = HitObject::circle(time, osufile::column_x(c, keys), 192);
        if let Some(s) = g.sounds.first() {
            (o.hitsound, o.sample) = (s.0, (s.1, s.2));
        }
        o.volume = g.volumes.first().copied().unwrap_or(0);
        match g.kind {
            Kind::Circle => out.push(o),
            Kind::Hold => open[c as usize] = Some(o),
            Kind::HoldEnd => out.extend(open[c as usize].take().map(|o| HitObject {
                kind: osufile::Kind::Hold,
                end_time: time,
                ..o
            })),
            _ => {}
        }
    }
    out
}

fn finish_slider(
    bm: &Beatmap,
    mut o: HitObject,
    head: &Group,
    anchors: &[(char, P)],
    tail: &Group,
    end: &Group,
    changes: &mut Vec<(i32, Change)>,
) -> Option<HitObject> {
    let start = head.time?;
    let total = (end.time? - start) as f64;
    let span = (tail.time? - start) as f64;
    if total <= 0.0 || span <= 0.0 {
        return None;
    }
    let slides = (total / span).round_ties_even().max(1.0);
    let span = total / slides;
    let curve = anchors.first()?.0;
    let mut pts = vec![head.at];
    pts.extend(anchors.iter().map(|a| a.1));
    let path = control_path(curve, &pts);
    let longest: f64 = path.windows(2).map(|w| dist(w[0], w[1])).sum();
    if longest < 1.0 {
        return None;
    }
    // 速さ1倍のとき、1回の片道で進む距離
    let unit = span * 100.0 * bm.slider_multiplier / bm.red_at(start as f64).beat_length;
    let tidy = |speed: f64| {
        let v = (speed * 20.0).round_ties_even() / 20.0;
        if v < 0.1 { (speed * 100.0).round_ties_even() / 100.0 } else { v }
    };
    let mut speed = head.speed.filter(|v| *v > 0.0).unwrap_or_else(|| tidy(longest / unit));
    if speed * unit > longest * 1.5 {
        speed = tidy(longest / unit);
    }
    let speed = speed.clamp(0.1, 10.0);
    o.length = speed * unit;
    // 制御点より長いときは、形ごと引き伸ばす
    let grow = if o.length > longest + 1e-4 { o.length / longest } else { 1.0 };
    let int = |v: f64| v.round_ties_even() as i32;
    let place = |p: P| (int(head.at.0 + (p.0 - head.at.0) * grow), int(head.at.1 + (p.1 - head.at.1) * grow));
    o.points = anchors.iter().map(|a| place(a.1)).collect();
    if o.points.iter().all(|p| *p == (o.x, o.y)) {
        return None;
    }
    (o.kind, o.curve, o.slides) = (osufile::Kind::Slider, curve, slides as i32);
    let body = tail.sounds.first();
    if let Some(s) = body {
        (o.hitsound, o.sample) = (s.0, (s.1, s.2));
    }
    let nodes = head.sounds.iter().chain(tail.sounds.iter().skip(1)).chain(&end.sounds);
    let nodes: Vec<_> = nodes.take(slides as usize + 1).collect();
    o.edge_sounds = nodes.iter().map(|s| s.0).collect();
    o.edge_samples = nodes.iter().map(|s| (s.1, s.2)).collect();

    changes.push((start, Change::Speed(speed)));
    let volumes = head.volumes.iter().chain(tail.volumes.iter().skip(1)).chain(&end.volumes);
    for (i, &v) in volumes.take(slides as usize + 1).enumerate() {
        let t = int(start as f64 + span * i as f64);
        changes.push((t, Change::Volume(v)));
        // 折り返しの音だけ音量が違うときは、すぐ後で胴の音量に戻す
        if let Some(&b) = tail.volumes.first().filter(|b| **b != v)
            && i < slides as usize
            && span > 6.0
        {
            changes.push((t + 6, Change::Volume(b)));
        }
    }
    Some(o)
}

/// 最初の赤線より前では速さを変えられない。速いスライダーはそのままだと長く続いて次のノーツに重なるので、
/// 同じ時間で終わる長さに縮める。
fn shorten_early_sliders(bm: &mut Beatmap, changes: &[(i32, Change)]) {
    let first = bm.timing[0].time;
    let early = |o: &&mut HitObject| o.kind == osufile::Kind::Slider && o.time as f64 + 1.0 < first;
    for o in bm.objects.iter_mut().filter(early) {
        let speeds = changes.iter().filter_map(|c| match c.1 {
            Change::Speed(v) if c.0 <= o.time => Some((c.0, v)),
            _ => None,
        });
        if let Some((_, v)) = speeds.max_by_key(|c| c.0) {
            o.length /= v.max(1.0);
        }
    }
}

/// 速さ・音量・サビの変わり目を緑線にする。
fn add_green_lines(bm: &mut Beatmap, mut changes: Vec<(i32, Change)>) {
    changes.sort_by_key(|c| c.0);
    let reds = std::mem::take(&mut bm.timing);
    let mut last_red = reds[0].time;
    let mut out: Vec<TimingPoint> = vec![];
    let (mut speed, mut volume, mut kiai) = (1.0, reds[0].volume, false);
    let mut next_red = reds.into_iter().peekable();
    let mut i = 0;
    loop {
        let time = changes.get(i).map_or(f64::INFINITY, |c| c.0 as f64);
        while let Some(mut r) = next_red.next_if(|r| r.time <= time + 1.0) {
            (r.volume, r.kiai) = (volume, kiai);
            speed = 1.0; // 赤線で速さは元に戻る
            last_red = r.time;
            out.push(r);
        }
        if i >= changes.len() {
            break;
        }
        let before = (speed, volume, kiai);
        while let Some((_, c)) = changes.get(i).filter(|c| c.0 as f64 == time) {
            match *c {
                Change::Speed(v) => speed = v,
                Change::Volume(v) => volume = v,
                Change::Kiai(v) => kiai = v,
            }
            i += 1;
        }
        if before != (speed, volume, kiai) {
            let mut p = TimingPoint::red(time.max(last_red), -100.0 / speed, 4);
            (p.uninherited, p.volume, p.kiai) = (false, volume, kiai);
            out.push(p);
        }
    }
    out.sort_by(|a, b| a.time.total_cmp(&b.time).then(b.uninherited.cmp(&a.uninherited)));
    bm.timing = out;
}

#[cfg(test)]
mod tests {
    use super::super::tokens::Ruleset;
    use super::*;

    fn red(time: f64, beat: f64) -> TimingPoint {
        TimingPoint::red(time, beat, 4)
    }

    #[test]
    fn times_go_to_the_right_ticks() {
        let reds = [red(100.0, 400.0), red(1000.0, 300.0)];
        assert_eq!(resnap(305, &reds, 2), 300);
        assert_eq!(resnap(290, &reds, 4), 200); // 300 は 1/2 の位置なので 1/4 では選ばない
        assert_eq!(resnap(1070, &reds, 4), 1075);
        assert_eq!(resnap(1310, &reds, 1), 1300);
        assert_eq!(resnap(-280, &reds, 1), -300);
    }

    #[test]
    fn speed_survives_a_red_line_at_the_same_time() {
        let mut bm = Beatmap { timing: vec![red(0.0, 400.0), red(10000.4, 300.0)], ..Default::default() };
        add_green_lines(&mut bm, vec![(10000, Change::Speed(1.5))]);
        assert_eq!(bm.sv_at(10000.0), 1.5, "{:?}", bm.timing);
    }

    #[test]
    fn slider_from_events() {
        let shell = Beatmap { timing: vec![red(0.0, 400.0)], slider_multiplier: 1.0, ..Default::default() };
        let t = Event::time;
        let v = Ruleset::Std.vocab();
        let m = |k| v.mark(k);
        let pos = |x: i32, y: i32| v.decode(1664 + ((y + 256) / 32 * 33 + (x + 256) / 32) as i64, 0).unwrap();
        let ev = [
            t(400),
            pos(96, 96),
            m(Kind::NewCombo),
            v.decode(2877 + 200, 0).unwrap(),
            m(Kind::SliderHead),
            t(600),
            pos(192, 96),
            m(Kind::LastAnchor),
            t(800),
            pos(96, 96),
            m(Kind::SliderEnd),
        ];
        let b = assemble(&shell, &ev, &[]);
        let o = &b.objects[0];
        assert_eq!((o.time, o.x, o.y, o.slides, o.end_time, o.new_combo), (400, 112, 112, 2, 800, true));
        assert_eq!((o.length, b.sv_at(400.0)), (100.0, 2.0)); // 96px の線を 100px に伸ばす
        assert_eq!(o.points, [(212, 112)]);

        // 最初の赤線より前でも、終わる時刻は変わらない
        let late = Beatmap { timing: vec![red(1600.0, 400.0)], ..shell };
        let b = assemble(&late, &ev, &[]);
        let o = &b.objects[0];
        assert_eq!((o.time, o.slides, o.end_time, o.length), (400, 2, 800, 50.0));
    }
}
