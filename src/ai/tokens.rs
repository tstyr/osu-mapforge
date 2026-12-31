//! Mapperatorinator V32 の「単語」と、曲の時刻つきの出来事との変換。
//! 番号はモデルの重みと組になっているので、固定の値として持つ。

use std::ops::Range;

pub const SOS: i64 = 1;
pub const EOS: i64 = 2;
pub const TIMING_SOS: i64 = 3;
pub const TIMING_EOS: i64 = 4;
pub const MAP_SOS: i64 = 5;
pub const MAP_EOS: i64 = 6;
/// 時刻。1つ 10ms
pub const TIME: Range<i64> = 9..1647;
/// 出力できる単語の数
pub const VOCAB: usize = 4069;

const GAMEMODE_STD: i64 = 4069;
const DIFFICULTY: i64 = 4073;
const MAPPER_UNKNOWN: i64 = 11703;
const CS: i64 = 11704;
const YEAR: i64 = 11726;
const HITSOUNDED: i64 = 11797;
const SONG_LENGTH: i64 = 11799;
const SONG_POSITION: i64 = 11860;
const DESCRIPTOR_UNKNOWN: i64 = 12109;
const GLOBAL_SV: i64 = 12124;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Time,
    Snap,
    Pos,
    PosRefine,
    ScrollSpeed,
    NewCombo,
    Hitsound,
    Volume,
    Circle,
    Spinner,
    SpinnerEnd,
    SliderHead,
    BezierAnchor,
    PerfectAnchor,
    CatmullAnchor,
    RedAnchor,
    LastAnchor,
    SliderEnd,
    Beat,
    Measure,
    TimingPoint,
    /// 長く続いている印。譜面には出ない
    Sustain,
}

use Kind::*;

const STARTS: [(i64, Kind); 24] = [
    (9, Time),
    (1647, Snap),
    (1664, Pos),
    (2621, PosRefine),
    (2877, ScrollSpeed),
    (3878, NewCombo),
    (3879, Hitsound),
    (3952, Volume),
    (4053, Circle),
    (4054, Spinner),
    (4055, SpinnerEnd),
    (4056, SliderHead),
    (4057, BezierAnchor),
    (4058, PerfectAnchor),
    (4059, CatmullAnchor),
    (4060, RedAnchor),
    (4061, LastAnchor),
    (4062, SliderEnd),
    (4063, Beat),
    (4064, Measure),
    (4065, TimingPoint),
    (4066, Sustain),
    (4067, Sustain),
    (4068, Sustain),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Event {
    pub kind: Kind,
    /// Time は曲頭からの ms。ほかは種類ごとの番号
    pub value: i32,
    /// Sustain の種類を戻せるように、元の番号も持つ
    token: i64,
}

impl Event {
    pub fn time(ms: i32) -> Self {
        Self { kind: Time, value: ms, token: 0 }
    }

    pub fn mark(kind: Kind) -> Self {
        let token = STARTS.iter().find(|s| s.1 == kind).unwrap().0;
        Self { kind, value: 0, token }
    }

    /// 窓の開始時刻 frame からの時刻として読む。
    pub fn decode(token: i64, frame: i32) -> Option<Self> {
        let i = STARTS.partition_point(|s| s.0 <= token).checked_sub(1)?;
        if token >= VOCAB as i64 {
            return None;
        }
        let (start, kind) = STARTS[i];
        let v = (token - start) as i32;
        // 時刻は 10ms 単位に切り捨てて学習されているので、真ん中の値に戻す
        let value = if kind == Time { frame + v * 10 + 5 } else { v };
        Some(Self { kind, value, token })
    }

    pub fn encode(&self, frame: i32) -> i64 {
        if self.kind == Time {
            TIME.start + (((self.value - frame) / 10) as i64).clamp(0, TIME.end - TIME.start - 1)
        } else {
            self.token
        }
    }

    fn untimed(&self) -> bool {
        matches!(self.kind, BezierAnchor | PerfectAnchor | CatmullAnchor | RedAnchor)
    }

    fn timed(&self) -> bool {
        use Kind::*;
        matches!(
            self.kind,
            Circle
                | Spinner
                | SpinnerEnd
                | SliderHead
                | LastAnchor
                | SliderEnd
                | Beat
                | Measure
                | TimingPoint
        )
    }

    /// 1つのまとまりを締めくくる単語か
    pub fn closes_group(&self) -> bool {
        self.timed() || self.untimed()
    }

    /// このまとまりには時刻が必ず付くはずか（スライダーの最後の点は、付かなくても使える）
    pub fn needs_time(&self) -> bool {
        self.timed() && self.kind != LastAnchor
    }
}

/// 出来事の列と、それぞれの時刻
#[derive(Clone, Debug, Default)]
pub struct Track {
    pub events: Vec<Event>,
    pub times: Vec<i32>,
}

impl Track {
    pub fn push(&mut self, e: Event, time: i32) {
        self.events.push(e);
        self.times.push(time);
    }

    /// 新しく足した分の時刻を埋める。end は最後に続く出来事の時刻とみなす値。
    pub fn fill_times(&mut self, end: f64) {
        let (start, n) = (self.times.len(), self.events.len());
        let mut now = self.times.last().copied().unwrap_or(0);
        for e in &self.events[start..] {
            if e.kind == Time {
                now = e.value;
            }
            self.times.push(now);
        }
        // 時刻のないスライダーの途中の点は、前後から割り振る
        let mut between = false;
        let mut now = end;
        for i in (start..n).rev() {
            let e = &self.events[i];
            between = (between && !e.timed()) || e.untimed();
            if !between {
                now = self.times[i] as f64;
                continue;
            }
            if e.untimed() {
                let (mut count, mut before) = (0, 0.0);
                for j in (0..=i).rev() {
                    if self.events[j].kind == Time {
                        before = self.times[j] as f64;
                        break;
                    }
                    count += self.events[j].untimed() as i32;
                }
                now = ((now - before) / (count + 1) as f64 * count as f64 + before).trunc();
            }
            self.times[i] = now as i32;
        }
    }

    pub fn cut_after(&mut self, time: f64) {
        let keep = self.times.iter().rposition(|t| *t as f64 <= time).map_or(0, |i| i + 1);
        self.events.truncate(keep);
        self.times.truncate(keep);
    }

    pub fn cut_before(&mut self, time: i32) {
        let keep: Vec<bool> = self.times.iter().map(|t| *t >= time).collect();
        let mut k = keep.iter();
        self.events.retain(|_| *k.next().unwrap());
        self.times.retain(|t| *t >= time);
    }

    /// from <= 時刻 < to の範囲の単語
    fn window(&self, from: i32, to: i32) -> Vec<i64> {
        let upto = |t: i32| self.times.iter().rposition(|v| *v < t).map_or(0, |i| i + 1);
        let (a, b) = (upto(from), upto(to));
        self.events[a.min(b)..b].iter().map(|e| e.encode(from)).collect()
    }
}

/// 譜面全体への注文
#[derive(Clone, Debug)]
pub struct Order {
    pub stars: f64,
    pub year: i64,
    pub hitsounds: bool,
    pub slider_multiplier: f64,
    pub cs: f64,
    /// ms
    pub song_length: f64,
}

impl Order {
    fn tokens(&self) -> [i64; 9] {
        [
            GAMEMODE_STD,
            DIFFICULTY + (self.stars * 2.0).clamp(0.0, 23.0) as i64,
            MAPPER_UNKNOWN,
            YEAR + self.year - 2007,
            HITSOUNDED + self.hitsounds as i64,
            SONG_LENGTH + (self.song_length / 10_000.0).clamp(0.0, 60.0) as i64,
            GLOBAL_SV + (self.slider_multiplier.clamp(0.4, 3.6) * 100.0).round_ties_even() as i64 - 40,
            CS + (self.cs * 2.0).clamp(0.0, 20.0) as i64,
            DESCRIPTOR_UNKNOWN,
        ]
    }

    /// frame から始まる窓を作らせるための前置き。limit 未満に収まるよう、長すぎる文脈は後ろを残して削る。
    pub fn prompt(&self, timing: &Track, map: &Track, frame: i32, width: i32, limit: usize) -> Vec<i64> {
        let speed = map.events.iter().zip(&map.times).rev();
        let speed = speed.into_iter().find(|(e, t)| e.kind == ScrollSpeed && **t < frame);
        let ratio = frame as f64 / self.song_length;
        let place = if ratio <= 0.0 {
            -1
        } else if ratio >= 1.0 {
            101
        } else {
            (ratio * 100.0).round_ties_even() as i64
        };
        let (timing, map) = (timing.window(frame, frame + width), map.window(frame, frame + width));
        let mut max = usize::MAX;
        loop {
            let tail = |v: &[i64]| v[v.len().saturating_sub(max)..].to_vec();
            let mut p = self.tokens().to_vec();
            p.push(speed.map_or(2877 + 100, |(e, _)| e.token));
            p.extend([SONG_POSITION + 1 + place, SOS, TIMING_SOS]);
            p.extend(tail(&timing));
            p.extend([TIMING_EOS, MAP_SOS]);
            p.extend(tail(&map));
            if p.len() < limit || max < 4 {
                return p;
            }
            max = max.min(limit) / 2;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokens_survive_the_trip() {
        for t in 9..VOCAB as i64 {
            assert_eq!(Event::decode(t, 1637).unwrap().encode(1637), t);
        }
        assert!(Event::decode(2, 0).is_none() && Event::decode(4069, 0).is_none());
    }

    #[test]
    fn anchors_are_spread_in_time() {
        // T(100) 頭 アンカー アンカー T(400) 最後の点
        let mut t = Track::default();
        for (k, v) in
            [(Time, 100), (SliderHead, 0), (BezierAnchor, 0), (BezierAnchor, 0), (Time, 400), (LastAnchor, 0)]
        {
            t.events.push(if k == Time { Event::time(v) } else { Event::mark(k) });
        }
        t.fill_times(1000.0);
        assert_eq!(t.times, [100, 100, 200, 300, 400, 400]);
        t.cut_after(250.0);
        assert_eq!(t.events.len(), 3);
        t.cut_before(150);
        assert_eq!(t.times, [200]);
    }
}
