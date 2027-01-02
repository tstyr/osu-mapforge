//! osu!mania だけに要る決まり: 書いている最中に遊べない置き方を選ばせないことと、できた後の手直し。
//! どちらも本家 Mapperatorinator の mania_constraints / mania_cleanup と同じ規則。

use super::tokens::{Kind, MAP_SOS, Ruleset, SOS, TIMING_SOS, Vocab};
use crate::osufile::{self, Beatmap, HitObject};

/// 単語表にある鍵の数
const COLUMNS: usize = 18;
/// 同じ鍵を続けて押すときに、あける長さ (10ms 単位)
const GAP: i64 = 4;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Held {
    /// この窓の中ではまだ分からない（窓の前から押しているかもしれない）
    Unknown,
    Open,
    Closed,
}

/// 鍵ごとの様子を追い、次に選んではいけない単語を決める。
pub struct Guard {
    v: &'static Vocab,
    keys: usize,
    held: [Held; COLUMNS],
    /// 押し始めた時刻と、最後に押した・離した時刻
    press: [Option<i64>; COLUMNS],
    last: [Option<i64>; COLUMNS],
    /// いま書いているノーツの時刻と鍵
    time: Option<i64>,
    column: Option<usize>,
    /// 直前が時刻か刻みだった（次は鍵）
    wants_column: bool,
    /// 譜面の部分に入っている
    active: bool,
}

/// ノーツを置いてよい、1拍の割り方
const SNAPS: [i64; 8] = [1, 2, 3, 4, 6, 8, 12, 16];

/// 1拍を7つや9つに割る刻みを選ばせない（元の処理にはない）。遅い曲で★を高く頼むと、
/// 曲と関係なく細かく刻んで難しくしようとするため。
pub fn keep_to_the_beat(logits: &mut [f32]) {
    let first = Ruleset::Mania.vocab().start(Kind::Snap);
    for d in (0..=16).filter(|d| !SNAPS.contains(d)) {
        logits[(first + d) as usize] = f32::NEG_INFINITY;
    }
}

/// ノーツの種類。禁止の印では、鍵の後ろにこの順で並ぶ
const TYPES: [Kind; 4] = [Kind::Circle, Kind::Hold, Kind::HoldEnd, Kind::HoldSustain];

impl Guard {
    /// prompt は窓の前置き。前の窓から続いている長押しもここから分かる。
    pub fn new(keys: u8, prompt: &[i64]) -> Self {
        let mut g = Self {
            v: Ruleset::Mania.vocab(),
            keys: keys as usize,
            held: [Held::Unknown; COLUMNS],
            press: [None; COLUMNS],
            last: [None; COLUMNS],
            time: None,
            column: None,
            wants_column: false,
            active: false,
        };
        prompt.iter().for_each(|t| g.saw(*t));
        g
    }

    /// 単語を1つ読む。
    pub fn saw(&mut self, token: i64) {
        if [SOS, TIMING_SOS, MAP_SOS].contains(&token) {
            self.held = [Held::Unknown; COLUMNS];
            (self.time, self.column, self.wants_column) = (None, None, false);
            self.active = token != TIMING_SOS;
            return;
        }
        let e = self.v.decode(token, 0);
        let kind = e.map(|e| e.kind);
        self.wants_column = matches!(kind, Some(Kind::Time | Kind::Snap));
        match kind {
            Some(Kind::Time) => (self.time, self.column) = (Some(token), None),
            Some(Kind::Column) => self.column = e.map(|e| e.value as usize),
            // 種類の単語は、番号が全部 Circle 以降にある
            Some(k) if token >= self.v.start(Kind::Circle) => {
                if let (Some(t), Some(c)) = (self.time.take(), self.column.take()) {
                    self.place(k, t, c);
                }
                self.column = None;
            }
            _ => {}
        }
    }

    fn place(&mut self, kind: Kind, t: i64, c: usize) {
        match kind {
            Kind::Circle | Kind::HoldEnd => (self.held[c], self.last[c]) = (Held::Closed, Some(t)),
            Kind::Hold => (self.held[c], self.last[c], self.press[c]) = (Held::Open, Some(t), Some(t)),
            Kind::HoldSustain => {
                if self.held[c] != Held::Open {
                    self.press[c] = None;
                }
                self.held[c] = Held::Open;
            }
            _ => {}
        }
    }

    /// 禁止する鍵 (下から COLUMNS 個) と種類 (`TYPES` の順) の印。
    fn banned(&self) -> u32 {
        let (true, Some(t)) = (self.active, self.time) else { return 0 };
        if let Some(c) = self.column {
            let types = match self.held[c] {
                Held::Open => 0b0011,
                Held::Closed => 0b1100,
                Held::Unknown => 0,
            };
            return types << COLUMNS;
        }
        if !self.wants_column {
            return 0;
        }
        let bits = |f: &dyn Fn(usize) -> bool| (0..COLUMNS).filter(|c| f(*c)).map(|c| 1 << c).sum::<u32>();
        let outside = bits(&|c| c >= self.keys);
        let busy = bits(&|c| match self.held[c] {
            Held::Closed => self.last[c].is_some_and(|l| t - l < GAP),
            Held::Open => self.press[c] == Some(t),
            Held::Unknown => false,
        });
        let all = (1 << COLUMNS) - 1;
        if outside | busy == all { outside } else { outside | busy }
    }

    pub fn apply(&self, logits: &mut [f32]) {
        let banned = self.banned();
        let first = self.v.start(Kind::Column) as usize;
        for b in (0..32).filter(|b| banned >> b & 1 == 1) {
            let t = if b < COLUMNS { first + b } else { self.v.start(TYPES[b - COLUMNS]) as usize };
            logits[t] = f32::NEG_INFINITY;
        }
    }
}

/// 同じ鍵で、押す（離す）間にあける長さ (ms)
const MIN_GAP: f64 = 40.0;
/// いちばん短い長押し (ms と拍)
const MIN_HOLD: f64 = 30.0;
const MIN_HOLD_BEATS: f64 = 1.0 / 16.0;
/// 時刻を整数に丸めた分のゆとり (ms)
const ROUNDING: f64 = 2.0;
/// 1本の長押しが極端に長くなって他鍵が止まる暴走を防ぐ上限 (ms)
pub const MAX_HOLD_MS: i32 = 3200;

pub fn is_runaway_hold(o: &HitObject) -> bool {
    o.kind == osufile::Kind::Hold && o.end_time - o.time > MAX_HOLD_MS
}

/// 暴走して極端に長く残った長押し（> 3.2秒）を 4 拍（最大 1.8 秒）までに短縮する。
pub fn trim_long_holds(bm: &mut Beatmap) -> usize {
    if bm.keys().is_none() || !bm.has_red() {
        return 0;
    }
    let mut fixed = 0usize;
    for i in 0..bm.objects.len() {
        if is_runaway_hold(&bm.objects[i]) {
            let beat = bm.red_at(bm.objects[i].time as f64).beat_length;
            let cap = (beat * 4.0).round().clamp(400.0, 1800.0) as i32;
            bm.objects[i].end_time = bm.objects[i].time + cap;
            fixed += 1;
        }
    }
    fixed
}

/// 鍵ごとに見て、重なり、近すぎるもの、短すぎる長押しを直す。
pub fn tidy(bm: &mut Beatmap) {
    let keys = bm.keys().expect("mania の譜面");
    let beat = |t: i32| bm.red_at(t as f64).beat_length;
    let hold = |o: &HitObject| o.kind == osufile::Kind::Hold;
    let mut out: Vec<HitObject> = vec![];
    for c in 0..keys {
        let mut v: Vec<HitObject> = bm.objects.iter().filter(|o| o.column(keys) == c).cloned().collect();
        v.sort_by_key(|o| (o.time, !hold(o)));
        v.dedup_by_key(|o| o.time); // 同時なら長押しの方を残す
        for i in 0..v.len() {
            if let Some(next) = v.get(i + 1).map(|n| n.time)
                && hold(&v[i])
                && ((next - v[i].end_time) as f64) < MIN_GAP - ROUNDING
            {
                v[i].end_time = (next as f64 - (beat(next) / 4.0).max(MIN_GAP)) as i32;
            }
        }
        for o in v.iter_mut().filter(|o| hold(o)) {
            let least = MIN_HOLD.max(beat(o.time) * MIN_HOLD_BEATS) - ROUNDING;
            if ((o.end_time - o.time) as f64) < least {
                (o.kind, o.end_time) = (osufile::Kind::Circle, 0);
            }
        }
        let mut free = f64::MIN;
        v.retain(|o| {
            let ok = o.time as f64 - free >= MIN_GAP - ROUNDING;
            if ok {
                free = o.end() as f64;
            }
            ok
        });
        out.extend(v);
    }
    out.sort_by_key(|o| (o.time, o.x));
    bm.objects = out;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::npz::Npz;
    use crate::osufile::{TimingPoint, column_x};

    /// 本家が書いている最中に禁止したものと、1語ごとに同じか。
    #[test]
    fn bans_what_the_original_bans() {
        let mut z = Npz::read(std::fs::File::open("tests/data/mania_replay.npz").unwrap()).unwrap();
        for (name, keys) in [("mania4", 4), ("mania7", 7)] {
            let mut ints = |k: &str| z.take(&format!("{name}.{k}")).unwrap().i64();
            let (prompts, outs, masks) = (ints("prompts"), ints("outs"), ints("masks"));
            let (mut a, mut b) = (0, 0);
            for (p, o) in ints("prompt_len").into_iter().zip(ints("out_len")) {
                let (p, o) = (p as usize, o as usize);
                let mut g = Guard::new(keys, &prompts[a..a + p]);
                for i in b..b + o {
                    assert_eq!(g.banned() as i64, masks[i], "{name} {i}番目");
                    g.saw(outs[i]);
                }
                (a, b) = (a + p, b + o);
            }
            assert!(masks.iter().any(|m| *m != 0));
        }
    }

    #[test]
    fn untangles_the_columns() {
        let note = |t, c| HitObject::circle(t, column_x(c, 4), 192);
        let hold = |t, e, c| HitObject { kind: osufile::Kind::Hold, end_time: e, ..note(t, c) };
        let mut m = Beatmap {
            mode: 3,
            cs: 4.0,
            timing: vec![TimingPoint::red(0.0, 400.0, 4)],
            objects: vec![
                note(0, 0),
                note(20, 0),       // 近すぎる
                hold(400, 820, 0), // 次に食い込む
                note(800, 0),
                note(800, 1),
                hold(800, 1000, 1),  // 同時なら長押しが残る
                hold(1200, 1210, 2), // 短すぎる
            ],
            ..Default::default()
        };
        tidy(&mut m);
        let want = [note(0, 0), hold(400, 700, 0), note(800, 0), hold(800, 1000, 1), note(1200, 2)];
        assert_eq!(m.objects, want);
    }
}
