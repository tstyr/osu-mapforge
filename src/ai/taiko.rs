//! AIが書いた taiko の単語 → ノーツ。連打・でんでんの読み方は本家 Mapperatorinator の postprocessor と同じ規則。

use super::post::{Change, groups};
use super::tokens::{Event, Kind};
use crate::osufile::{self, HitObject, TimingPoint};
use crate::taiko::{self, MIN_BALLOON, ROLL_X};

/// これより近い (ms) 2つのノーツは叩き分けられないので、後のほうを除く
const TOO_CLOSE: i32 = 20;

/// ノーツと、それに付く速さ・音量の指定。連打の長さは、速さが決まった後で `taiko::fit_rolls` が決める。
pub fn notes(events: &[Event], reds: &[TimingPoint]) -> (Vec<HitObject>, Vec<(i32, Change)>) {
    let (mut roll, mut balloon) = (None, None);
    let (mut out, mut changes) = (vec![], vec![]);
    // 続いている途中の印 (`Unused`) は groups が読み飛ばす
    for g in groups(events, reds) {
        let Some(time) = g.time else { continue };
        let mut o = HitObject::circle(time, 256, 192);
        if let Some(s) = g.sounds.first() {
            (o.hitsound, o.sample) = (s.0, (s.1, s.2));
        }
        let mut with = vec![];
        with.extend(g.volumes.first().map(|v| (time, Change::Volume(*v))));
        with.extend(g.speed.filter(|v| *v > 0.0).map(|v| (time, Change::Speed(v.clamp(0.1, 10.0)))));
        let (o, with) = match g.kind {
            Kind::Circle => (HitObject { new_combo: g.new_combo, ..o }, with),
            // 終わりが書かれないまま次が始まったら、前のものは捨てる
            Kind::Drumroll => {
                roll = Some((HitObject { kind: osufile::Kind::Slider, x: ROLL_X, ..o }, with));
                continue;
            }
            Kind::Denden => {
                let o = HitObject { kind: osufile::Kind::Spinner, new_combo: true, ..o };
                balloon = Some((o, with));
                continue;
            }
            Kind::DrumrollEnd | Kind::DendenEnd => {
                let open = if g.kind == Kind::DrumrollEnd { &mut roll } else { &mut balloon };
                let Some((o, with)) = open.take().filter(|(o, _)| o.time < time) else { continue };
                if g.kind == Kind::DendenEnd && time - o.time < MIN_BALLOON {
                    continue; // 短すぎて叩けない（本家は残す）
                }
                (HitObject { end_time: time, ..o }, with)
            }
            _ => continue,
        };
        out.push(o);
        changes.extend(with);
    }
    out.sort_by_key(|o| o.time);
    (untangle(out, reds), changes)
}

/// 重なったノーツを直す（本家にはない）。次のノーツに掛かる連打・でんでんは、その手前で終える。
fn untangle(notes: Vec<HitObject>, reds: &[TimingPoint]) -> Vec<HitObject> {
    let mut out: Vec<HitObject> = vec![];
    for o in notes {
        if out.last().is_some_and(|p| o.time - p.time < TOO_CLOSE) {
            continue;
        }
        if let Some(p) = out.last_mut().filter(|p| p.kind != osufile::Kind::Circle && p.end() + 10 > o.time) {
            let limit = o.time as f64 - 10.0;
            let k = reds.partition_point(|r| r.time <= limit).saturating_sub(1);
            if !taiko::cut_short(p, &reds[k], limit) {
                out.pop();
            }
        }
        out.push(o);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::super::post::assemble;
    use super::super::tokens::Ruleset;
    use super::*;
    use crate::check;
    use crate::osufile::{Beatmap, CLAP, FINISH, parse};
    use crate::taiko::WHISTLE;

    /// 印ごとに、時刻・効果音・音量・速さを付けた単語の列
    fn events(list: &[(i32, Kind)]) -> Vec<Event> {
        let v = Ruleset::Taiko.vocab();
        let add = |kind, n: i64| v.decode(v.start(kind) + n, 0).unwrap();
        let mut out = vec![];
        for &(t, kind) in list {
            out.push(Event::time(t));
            if matches!(kind, Kind::Circle | Kind::Drumroll | Kind::Denden) {
                // 大きいカツ、通常音は 2、追加音は 3
                let sound = (FINISH + WHISTLE) as i64 / 2 + 8 + 48;
                out.extend([add(Kind::ScrollSpeed, 150), add(Kind::Hitsound, sound), add(Kind::Volume, 70)]);
            }
            out.push(v.mark(kind));
        }
        out
    }

    fn shell() -> Beatmap {
        let timing = vec![TimingPoint::red(0.0, 400.0, 4), TimingPoint::red(20_000.0, 300.0, 4)];
        Beatmap { mode: 1, slider_multiplier: 1.4, timing, ..Default::default() }
    }

    fn made(list: &[(i32, Kind)]) -> Beatmap {
        let bm = assemble(&shell(), &events(list), &[]);
        assert_eq!(check::problems(&bm, 60_000.0), [""; 0], "{:?}", bm.objects);
        bm
    }

    fn spans(bm: &Beatmap) -> Vec<(i32, osufile::Kind, i32)> {
        bm.objects.iter().map(|o| (o.time, o.kind, o.end())).collect()
    }

    #[test]
    fn rolls_and_balloons_from_events() {
        use osufile::Kind::{Circle, Slider, Spinner};
        let mut ev = events(&[(400, Kind::Circle), (800, Kind::Drumroll)]);
        // 続いている途中の印には時刻が付くが、ノーツにはならない
        let sustain = |n| Ruleset::Taiko.vocab().decode(n, 0).unwrap();
        ev.extend([Event::time(1805), sustain(4095)]);
        ev.extend(events(&[(4000, Kind::DrumrollEnd), (4400, Kind::Denden)]));
        ev.extend([Event::time(5405), sustain(4096)]);
        ev.extend(events(&[(6000, Kind::DendenEnd), (20_300, Kind::Drumroll), (20_900, Kind::DrumrollEnd)]));
        let bm = assemble(&shell(), &ev, &[]);
        let want = [(400, Circle, 400), (800, Slider, 4000), (4400, Spinner, 6000), (20_300, Slider, 20_900)];
        assert_eq!(spans(&bm), want);
        assert_eq!(check::problems(&bm, 60_000.0), [""; 0]);
        assert!(bm.objects.iter().all(|o| (o.hitsound, o.sample) == (6, (2, 3))));
        assert_eq!(bm.objects.iter().map(|o| o.new_combo).collect::<Vec<_>>(), [false, false, true, false]);
        assert!([400.0, 800.0, 4400.0, 20_300.0].iter().all(|t| bm.sv_at(*t) == 1.5));
        // 本家と同じ、左右に折り返す形。長さ = 速さ × 時間 × 100 / 1拍 × SliderMultiplier
        let roll = &bm.objects[1];
        assert_eq!((roll.x, roll.y, roll.slides, roll.curve), (0, 192, 1, 'L'));
        assert!((roll.length - 1.5 * 3200.0 * 100.0 / 400.0 * 1.4).abs() < 1e-9);
        assert_eq!(roll.points, [(512, 192), (0, 192), (512, 192), (0, 192)]);
        // 書き出しても読み直せる
        let back = parse(&bm.dumps());
        assert_eq!(spans(&back), want);
        assert_eq!(back.objects, bm.objects);
    }

    #[test]
    fn broken_words_are_harmless() {
        use Kind::*;
        let count = |list: &[(i32, Kind)]| made(list).objects.len();
        assert_eq!(count(&[(400, Circle), (800, Drumroll)]), 1); // 終わりがない
        assert_eq!(count(&[(400, DrumrollEnd), (800, DendenEnd), (1200, Circle)]), 1); // 始まりがない
        let empty = [(400, Drumroll), (400, DrumrollEnd), (800, Denden), (700, DendenEnd), (900, Circle)];
        assert_eq!(count(&empty), 1); // 長さがない
        assert_eq!(count(&[(400, Denden), (600, DendenEnd), (900, Circle)]), 1); // 短すぎて叩けない
        // 始まりが2つあれば後のほうを使う。種類の違う終わりでは閉じない
        let bm = made(&[(400, Drumroll), (800, Drumroll), (1000, DendenEnd), (1600, DrumrollEnd)]);
        assert_eq!(spans(&bm), [(800, osufile::Kind::Slider, 1600)]);
        // 時刻のないもの、ほかの遊び方のもの
        let v = Ruleset::Taiko.vocab();
        let odd = [v.mark(Drumroll), v.mark(DrumrollEnd), v.mark(Denden), v.mark(SliderEnd), v.mark(Hold)];
        assert!(assemble(&shell(), &odd, &[]).objects.is_empty());
        assert!(assemble(&shell(), &[], &[]).objects.is_empty());
    }

    #[test]
    fn overlaps_are_untangled() {
        use Kind::*;
        // 連打の途中にノーツがあれば、その手前の4分の1拍で終える
        let bm = made(&[(400, Drumroll), (1600, Circle), (2000, DrumrollEnd), (2400, Circle)]);
        let (circle, roll, spin) = (osufile::Kind::Circle, osufile::Kind::Slider, osufile::Kind::Spinner);
        assert_eq!(spans(&bm), [(400, roll, 1500), (1600, circle, 1600), (2400, circle, 2400)]);
        // 短くなりすぎる連打はただのノーツに。でんでんは置かない
        let bm = made(&[(400, Drumroll), (500, Circle), (900, DrumrollEnd)]);
        assert_eq!(spans(&bm), [(400, circle, 400), (500, circle, 500)]);
        let bm = made(&[(400, Denden), (600, Circle), (1900, DendenEnd), (2400, Denden), (4000, DendenEnd)]);
        assert_eq!(spans(&bm), [(600, circle, 600), (2400, spin, 4000)]);
        // 同じ時刻に重なったものは1つにする
        assert_eq!(made(&[(400, Circle), (400, Circle), (410, Circle), (500, Circle)]).objects.len(), 2);
        assert_eq!(bm.objects[0].hitsound & CLAP, 0);
    }
}
