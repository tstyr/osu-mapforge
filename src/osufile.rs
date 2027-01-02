//! `.osu` / `.osz` の読み書き。osu!standard (mode 0) と osu!mania (mode 3) を扱う。

use std::fmt::Write as _;
use std::io::{Read, Write as _};
use std::path::Path;

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

pub const WIDTH: f64 = 512.0;
pub const HEIGHT: f64 = 384.0;
pub const FINISH: i32 = 4;
pub const CLAP: i32 = 8;
const TAU: f64 = std::f64::consts::TAU;

pub type P = (f64, f64);

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TimingPoint {
    pub time: f64,
    /// 赤線: 1拍の長さ(ms)。緑線: -100/SV倍率
    pub beat_length: f64,
    pub meter: i32,
    pub sample_set: i32,
    pub volume: i32,
    pub uninherited: bool,
    pub kiai: bool,
}

impl TimingPoint {
    pub fn red(time: f64, beat_length: f64, meter: i32) -> Self {
        Self { time, beat_length, meter, sample_set: 2, volume: 60, uninherited: true, kiai: false }
    }

    pub fn sv(&self) -> f64 {
        if self.uninherited { 1.0 } else { (-100.0 / self.beat_length).clamp(0.1, 10.0) }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Kind {
    Circle,
    Slider,
    Spinner,
    /// osu!mania の長押し
    Hold,
}

/// 作れる鍵数
pub const KEYS: std::ops::RangeInclusive<u8> = 4..=10;

/// 遊び方。画面、コマンド、保存のどれでも、`Display` の名前 (osu, taiko, catch, 4k など) で表す。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub enum Mode {
    #[default]
    Std,
    Taiko,
    Catch,
    /// 鍵数ごとに別のものとして扱う
    Mania(u8),
}

impl Mode {
    /// .osu の Mode の値
    pub fn id(self) -> i32 {
        match self {
            Self::Std => 0,
            Self::Taiko => 1,
            Self::Catch => 2,
            Self::Mania(_) => 3,
        }
    }

    pub fn keys(self) -> Option<u8> {
        if let Self::Mania(k) = self { Some(k) } else { None }
    }

    /// 文章の中での呼び名
    pub fn label(self) -> String {
        match self {
            Self::Std => "osu!".into(),
            Self::Mania(k) => format!("{k}K"),
            _ => self.to_string(),
        }
    }

    /// ★に合った難易度名。呼び方は遊び方ごとの慣例に合わせる
    pub fn level(self, stars: f64) -> String {
        let names = match self {
            Self::Std | Self::Mania(_) => ["Easy", "Normal", "Hard", "Insane", "Extra", "Expert+"],
            Self::Taiko => ["Kantan", "Futsuu", "Muzukashii", "Oni", "Inner Oni", "Hell Oni"],
            Self::Catch => ["Cup", "Salad", "Platter", "Rain", "Overdose", "Deluge"],
        };
        let name = names[[2.0, 2.7, 4.0, 5.3, 6.5].iter().filter(|l| stars >= **l).count()];
        match self {
            Self::Mania(k) => format!("{k}K {name}"),
            _ => name.into(),
        }
    }
}

/// 同じ難易度名がかぶるとき（`Insane` が複数など）、`Insane 2` のような番号ではなく
/// 難しさの順が分かる名前（`Light Insane` / `Insane` / `Upper Insane` / `Insane+`）に分ける。
pub fn unique_versions(items: &[(Mode, f64, &str)]) -> Vec<String> {
    let mut out: Vec<String> = items.iter().map(|i| i.2.to_string()).collect();
    let mut groups: std::collections::BTreeMap<(Mode, String), Vec<usize>> = Default::default();
    for (idx, (mode, _, ver)) in items.iter().enumerate() {
        groups.entry((*mode, ver.to_string())).or_default().push(idx);
    }
    for ((mode, full), mut idxs) in groups {
        if idxs.len() <= 1 {
            continue;
        }
        idxs.sort_by(|&a, &b| items[a].1.total_cmp(&items[b].1).then(a.cmp(&b)));
        let (prefix, base) = match mode {
            Mode::Mania(k) => {
                let p = format!("{k}K ");
                (p.clone(), full.strip_prefix(&p).unwrap_or(&full).to_string())
            }
            _ => (String::new(), full.clone()),
        };
        let labels: Option<Vec<String>> = match idxs.len() {
            2 => Some(vec![format!("Light {base}"), base.clone()]),
            3 => Some(vec![format!("Light {base}"), base.clone(), format!("Upper {base}")]),
            4 => {
                Some(vec![format!("Light {base}"), base.clone(), format!("Upper {base}"), format!("{base}+")])
            }
            _ => None,
        };
        match labels {
            Some(ls) => {
                for (i, label) in idxs.into_iter().zip(ls) {
                    out[i] = format!("{prefix}{label}");
                }
            }
            None => {
                for i in idxs {
                    out[i] = format!("{prefix}{base} {:.2}", items[i].1);
                }
            }
        }
    }
    // 念のため完全な重複だけ番号で外す
    let mut seen: Vec<String> = Vec::with_capacity(out.len());
    for name in &mut out {
        let base = name.clone();
        let mut k = 2;
        while seen.contains(name) {
            *name = format!("{base} {k}");
            k += 1;
        }
        seen.push(name.clone());
    }
    out
}

impl std::fmt::Display for Mode {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            Self::Std => f.write_str("osu"),
            Self::Taiko => f.write_str("taiko"),
            Self::Catch => f.write_str("catch"),
            Self::Mania(k) => write!(f, "{k}k"),
        }
    }
}

impl std::str::FromStr for Mode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, String> {
        let s = s.trim().to_ascii_lowercase();
        Ok(match s.as_str() {
            "osu" | "osu!" | "std" | "standard" => Self::Std,
            "taiko" => Self::Taiko,
            "catch" | "ctb" => Self::Catch,
            _ => {
                let keys = s.strip_suffix('k').and_then(|k| k.parse().ok()).filter(|k| KEYS.contains(k));
                let (lo, hi) = (KEYS.start(), KEYS.end());
                Self::Mania(keys.ok_or(format!(
                    "遊び方「{s}」は選べません。osu、taiko、catch、{lo}k〜{hi}k のどれかにしてください"
                ))?)
            }
        })
    }
}

impl TryFrom<String> for Mode {
    type Error = String;

    fn try_from(s: String) -> Result<Self, String> {
        s.parse()
    }
}

impl From<Mode> for String {
    fn from(m: Mode) -> Self {
        m.to_string()
    }
}

/// 鍵 (左から 0..) の中央の x
pub fn column_x(column: i32, keys: i32) -> i32 {
    ((column as f64 + 0.5) * WIDTH / keys as f64) as i32
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HitObject {
    pub time: i32,
    pub x: i32,
    pub y: i32,
    pub kind: Kind,
    pub new_combo: bool,
    pub hitsound: i32,
    /// スライダー・スピナー・長押しの終わり
    pub end_time: i32,
    pub curve: char,
    /// 始点を除く制御点
    pub points: Vec<(i32, i32)>,
    pub slides: i32,
    pub length: f64,
    pub edge_sounds: Vec<i32>,
    /// 音色 (通常音, 追加音)。0 は譜面の設定どおり
    pub sample: (i32, i32),
    pub edge_samples: Vec<(i32, i32)>,
    /// このノーツだけの音量。0 は譜面の設定どおり
    #[serde(default)]
    pub volume: i32,
}

impl HitObject {
    pub fn circle(time: i32, x: i32, y: i32) -> Self {
        Self {
            time,
            x,
            y,
            kind: Kind::Circle,
            new_combo: false,
            hitsound: 0,
            end_time: 0,
            curve: 'L',
            points: vec![],
            slides: 1,
            length: 0.0,
            edge_sounds: vec![],
            sample: (0, 0),
            edge_samples: vec![],
            volume: 0,
        }
    }

    /// 左から何番目の鍵か (0..)
    pub fn column(&self, keys: i32) -> i32 {
        ((self.x as f64 * keys as f64 / WIDTH) as i32).clamp(0, keys - 1)
    }

    pub fn end(&self) -> i32 {
        if self.kind == Kind::Circle { self.time } else { self.end_time }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Beatmap {
    pub title: String,
    pub artist: String,
    /// 英字欄。空なら title / artist の英数字だけを使う
    pub title_ascii: String,
    pub artist_ascii: String,
    pub creator: String,
    pub version: String,
    pub source: String,
    pub tags: String,
    pub audio_filename: String,
    pub background: String,
    pub preview_time: i32,
    pub hp: f64,
    pub cs: f64,
    pub od: f64,
    pub ar: f64,
    pub slider_multiplier: f64,
    pub tick_rate: f64,
    pub stack_leniency: f64,
    pub mode: i32,
    pub timing: Vec<TimingPoint>,
    pub breaks: Vec<(i32, i32)>,
    pub objects: Vec<HitObject>,
}

impl Default for Beatmap {
    fn default() -> Self {
        Self {
            title: "Untitled".into(),
            artist: "Unknown".into(),
            title_ascii: String::new(),
            artist_ascii: String::new(),
            creator: "mapforge".into(),
            version: "Normal".into(),
            source: String::new(),
            tags: String::new(),
            audio_filename: "audio.mp3".into(),
            background: String::new(),
            preview_time: -1,
            hp: 5.0,
            cs: 4.0,
            od: 7.0,
            ar: 8.0,
            slider_multiplier: 1.4,
            tick_rate: 1.0,
            stack_leniency: 0.7,
            mode: 0,
            timing: vec![],
            breaks: vec![],
            objects: vec![],
        }
    }
}

impl Beatmap {
    /// 英字欄に書く (曲名, アーティスト名)
    fn latin(&self) -> (String, String) {
        let pick = |given: &str, full: &str| ascii(if given.trim().is_empty() { full } else { given });
        (pick(&self.title_ascii, &self.title), pick(&self.artist_ascii, &self.artist))
    }

    pub fn game(&self) -> Mode {
        match self.mode {
            1 => Mode::Taiko,
            2 => Mode::Catch,
            3 => Mode::Mania(self.cs as u8),
            _ => Mode::Std,
        }
    }

    /// osu!mania なら鍵数
    pub fn keys(&self) -> Option<i32> {
        self.game().keys().map(i32::from)
    }

    pub fn has_red(&self) -> bool {
        self.timing.iter().any(|p| p.uninherited)
    }

    pub fn red_at(&self, t: f64) -> &TimingPoint {
        let mut reds = self.timing.iter().filter(|p| p.uninherited);
        let mut cur = reds.next().expect("赤線がない譜面");
        for p in reds {
            if p.time <= t + 1.0 {
                cur = p;
            }
        }
        cur
    }

    pub fn sv_at(&self, t: f64) -> f64 {
        self.timing.iter().take_while(|p| p.time <= t + 1.0).last().map_or(1.0, TimingPoint::sv)
    }

    /// 折り返しを含む全体の長さ(ms)
    pub fn slider_duration(&self, o: &HitObject) -> f64 {
        let t = o.time as f64;
        let velocity = self.slider_multiplier * 100.0 * self.sv_at(t);
        o.length / velocity * self.red_at(t).beat_length * o.slides as f64
    }

    pub fn dumps(&self) -> String {
        let mut s = String::with_capacity(self.objects.len() * 60 + 2000);
        let n = num;
        let _ = write!(
            s,
            "osu file format v14\n\n[General]\nAudioFilename: {}\nAudioLeadIn: 0\nPreviewTime: {}\nCountdown: 0\n\
             SampleSet: Soft\nStackLeniency: {}\nMode: {}\nLetterboxInBreaks: 0\nWidescreenStoryboard: 1\n\n\
             [Editor]\nDistanceSpacing: 1\nBeatDivisor: 4\nGridSize: 4\nTimelineZoom: 1\n\n\
             [Metadata]\nTitle:{}\nTitleUnicode:{}\nArtist:{}\nArtistUnicode:{}\nCreator:{}\nVersion:{}\n\
             Source:{}\nTags:{}\nBeatmapID:0\nBeatmapSetID:-1\n\n\
             [Difficulty]\nHPDrainRate:{}\nCircleSize:{}\nOverallDifficulty:{}\nApproachRate:{}\n\
             SliderMultiplier:{}\nSliderTickRate:{}\n\n[Events]\n//Background and Video events\n",
            self.audio_filename,
            self.preview_time,
            n(self.stack_leniency),
            self.mode,
            self.latin().0,
            oneline(&self.title),
            self.latin().1,
            oneline(&self.artist),
            oneline(&self.creator),
            oneline(&self.version),
            oneline(&self.source),
            oneline(&self.tags),
            n(self.hp),
            n(self.cs),
            n(self.od),
            n(self.ar),
            n(self.slider_multiplier),
            n(self.tick_rate),
        );
        if !self.background.is_empty() {
            let _ = writeln!(s, "0,0,\"{}\",0,0", self.background);
        }
        s.push_str("//Break Periods\n");
        for (a, b) in &self.breaks {
            let _ = writeln!(s, "2,{a},{b}");
        }
        s.push_str("\n[TimingPoints]\n");
        for p in &self.timing {
            let _ = writeln!(
                s,
                "{},{},{},{},0,{},{},{}",
                n(p.time),
                n(p.beat_length),
                p.meter,
                p.sample_set,
                p.volume,
                p.uninherited as i32,
                p.kiai as i32
            );
        }
        s.push_str("\n\n[Colours]\n");
        for (i, c) in ["255,140,170", "120,200,255", "255,215,110", "150,235,170"].iter().enumerate() {
            let _ = writeln!(s, "Combo{} : {c}", i + 1);
        }
        s.push_str("\n[HitObjects]\n");
        for o in &self.objects {
            dump_object(&mut s, o);
        }
        s
    }
}

/// 有効数字12桁。整数なら小数点を付けない。
fn num(v: f64) -> String {
    if v == 0.0 || !v.is_finite() {
        return "0".into();
    }
    let digits = (11 - v.abs().log10().floor() as i32).clamp(0, 20) as usize;
    let s = format!("{v:.digits$}");
    if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.').to_string() } else { s }
}

fn oneline(s: &str) -> String {
    s.replace(['\r', '\n'], " ").trim().to_string()
}

/// Title / Artist は ASCII だけ。日本語名などは Unicode 側に残る。
fn ascii(s: &str) -> String {
    let out: String = oneline(s).chars().filter(char::is_ascii).collect();
    let out = out.trim();
    if out.is_empty() { "Untitled".into() } else { out.into() }
}

fn dump_object(s: &mut String, o: &HitObject) {
    let nc = if o.new_combo { 4 } else { 0 };
    let (normal, add, vol) = (o.sample.0, o.sample.1, o.volume);
    let _ = write!(s, "{},{},{},", o.x, o.y, o.time);
    let _ = match o.kind {
        Kind::Circle => writeln!(s, "{},{},{normal}:{add}:0:{vol}:", 1 | nc, o.hitsound),
        Kind::Spinner => writeln!(s, "{},{},{},{normal}:{add}:0:{vol}:", 8 | nc, o.hitsound, o.end_time),
        Kind::Hold => writeln!(s, "{},{},{}:{normal}:{add}:0:{vol}:", 128 | nc, o.hitsound, o.end_time),
        Kind::Slider => {
            let _ = write!(s, "{},{},{}", 2 | nc, o.hitsound, o.curve);
            for (x, y) in &o.points {
                let _ = write!(s, "|{x}:{y}");
            }
            let edges: Vec<String> = (0..=o.slides as usize)
                .map(|i| o.edge_sounds.get(i).copied().unwrap_or(0).to_string())
                .collect();
            let sets: Vec<String> = (0..edges.len())
                .map(|i| o.edge_samples.get(i).copied().unwrap_or((0, 0)))
                .map(|(a, b)| format!("{a}:{b}"))
                .collect();
            let (edges, sets) = (edges.join("|"), sets.join("|"));
            writeln!(s, ",{},{},{edges},{sets},{normal}:{add}:0:{vol}:", o.slides, num(o.length))
        }
    };
}

/// `.osu` を読む。壊れた行は飛ばす（古い譜面には珍しくない）。
pub fn parse(text: &str) -> Beatmap {
    let mut bm = Beatmap::default();
    let mut kv = std::collections::HashMap::<&str, &str>::new();
    let mut section = "";
    let mut raw = vec![];
    for line in text.lines() {
        let s = line.trim_matches(|c: char| c.is_whitespace() || c == '\u{feff}');
        if s.is_empty() || s.starts_with("//") {
            continue;
        }
        if let Some(name) = s.strip_prefix('[').and_then(|x| x.strip_suffix(']')) {
            section = name;
            continue;
        }
        match section {
            "General" | "Metadata" | "Difficulty" => {
                if let Some((k, v)) = s.split_once(':') {
                    kv.insert(k.trim(), v.trim());
                }
            }
            "Events" => {
                let f: Vec<&str> = s.split(',').collect();
                if matches!(f[0], "2" | "Break") && f.len() > 2 {
                    if let (Some(a), Some(b)) = (float(f[1]), float(f[2])) {
                        bm.breaks.push((a as i32, b as i32));
                    }
                } else if f[0] == "0" && f.len() > 2 {
                    bm.background = f[2].trim_matches('"').into();
                }
            }
            "TimingPoints" => bm.timing.extend(parse_timing(s)),
            "HitObjects" => raw.push(s),
            _ => {}
        }
    }
    let text = |a: &str, b: &str| {
        kv.get(a).filter(|v| !v.is_empty()).or(kv.get(b)).copied().unwrap_or_default().to_string()
    };
    let num = |k: &str, d: f64| kv.get(k).and_then(|v| float(v)).unwrap_or(d);
    bm.title = text("TitleUnicode", "Title");
    bm.artist = text("ArtistUnicode", "Artist");
    bm.title_ascii = text("Title", "");
    bm.artist_ascii = text("Artist", "");
    bm.creator = text("Creator", "");
    bm.version = text("Version", "");
    bm.source = text("Source", "");
    bm.tags = text("Tags", "");
    bm.audio_filename = text("AudioFilename", "");
    bm.preview_time = num("PreviewTime", -1.0) as i32;
    bm.mode = num("Mode", 0.0) as i32;
    bm.hp = num("HPDrainRate", 5.0);
    bm.cs = num("CircleSize", 5.0);
    bm.od = num("OverallDifficulty", 5.0);
    bm.ar = num("ApproachRate", bm.od);
    bm.slider_multiplier = num("SliderMultiplier", 1.4);
    bm.tick_rate = num("SliderTickRate", 1.0);
    bm.stack_leniency = num("StackLeniency", 0.7);
    // 同時刻なら赤線が先
    bm.timing.sort_by(|a, b| a.time.total_cmp(&b.time).then(b.uninherited.cmp(&a.uninherited)));
    if !bm.has_red() {
        return bm;
    }
    for s in raw {
        if let Some(mut o) = parse_object(s) {
            if o.kind == Kind::Slider {
                o.end_time = (o.time as f64 + bm.slider_duration(&o)).round_ties_even() as i32;
            }
            bm.objects.push(o);
        }
    }
    bm.objects.sort_by_key(|o| o.time);
    bm
}

fn float(s: &str) -> Option<f64> {
    s.trim().parse::<f64>().ok().filter(|v| v.is_finite())
}

fn parse_timing(s: &str) -> Option<TimingPoint> {
    let f: Vec<&str> = s.split(',').map(str::trim).collect();
    let (time, beat) = (float(f.first()?)?, float(f.get(1)?)?);
    let red = f.get(6).is_none_or(|v| *v == "1");
    if beat == 0.0 || (red && beat < 0.0) {
        return None;
    }
    let int = |i: usize, d: i32| f.get(i).map_or(Some(d), |v| v.parse().ok());
    Some(TimingPoint {
        time,
        beat_length: beat,
        meter: int(2, 4)?,
        sample_set: int(3, 1)?,
        volume: int(5, 100)?,
        uninherited: red,
        kiai: int(7, 0)? & 1 == 1,
    })
}

fn parse_object(s: &str) -> Option<HitObject> {
    let f: Vec<&str> = s.split(',').collect();
    let t: i32 = f.get(3)?.trim().parse().ok()?;
    // osu! (lazer) と同じ上限。いたずらで桁外れの値を入れた譜面がある
    const FAR: f64 = 131_072.0;
    const MANY: i32 = 9000;
    let place = |s: &str| float(s).filter(|v| v.abs() <= FAR).map(|v| v as i32);
    let mut o = HitObject::circle(float(f[2])? as i32, place(f[0])?, place(f[1])?);
    o.new_combo = t & 4 != 0;
    o.hitsound = f.get(4)?.trim().parse().ok()?;
    let pair = |s: &str| {
        let mut v = s.split(':').map(|x| x.trim().parse().unwrap_or(0));
        (v.next().unwrap_or(0), v.next().unwrap_or(0))
    };
    let sample = |i: usize| f.get(i).map_or((0, 0), |s| pair(s));
    let volume = |s: &str| s.split(':').nth(3).and_then(|v| v.trim().parse().ok()).unwrap_or(0).clamp(0, 100);
    if t & 1 != 0 {
        o.sample = sample(5);
        o.volume = f.get(5).map_or(0, |s| volume(s));
        return Some(o);
    }
    if t & 128 != 0 {
        let (end, rest) = f.get(5)?.split_once(':').unwrap_or((f[5], ""));
        (o.kind, o.end_time) = (Kind::Hold, float(end)? as i32);
        (o.sample, o.volume) = (pair(rest), volume(rest));
        return (o.end_time > o.time).then_some(o);
    }
    if t & 8 != 0 {
        o.kind = Kind::Spinner;
        o.end_time = float(f.get(5)?)? as i32;
        o.sample = sample(6);
        return Some(o);
    }
    if t & 2 == 0 {
        return None;
    }
    let mut parts = f.get(5)?.split('|');
    o.kind = Kind::Slider;
    o.curve = parts.next()?.chars().next()?;
    for p in parts.filter(|p| p.contains(':')) {
        let (x, y) = p.split_once(':')?;
        o.points.push((place(x)?, place(y.split(':').next()?)?));
    }
    o.slides = f.get(6)?.trim().parse().ok()?;
    o.length = f.get(7).map_or(Some(0.0), |v| float(v))?;
    if let Some(e) = f.get(8).filter(|e| !e.is_empty()) {
        o.edge_sounds = e.split('|').map(|v| v.trim().parse().ok()).collect::<Option<_>>()?;
    }
    if let Some(e) = f.get(9).filter(|e| !e.is_empty()) {
        o.edge_samples = e.split('|').map(pair).collect();
    }
    o.sample = sample(10);
    let ok = o.length > 0.0 && o.length <= FAR && (1..=MANY).contains(&o.slides);
    (!o.points.is_empty() && ok).then_some(o)
}

// ---- スライダーの形 ---------------------------------------------------------

pub fn dist(a: P, b: P) -> f64 {
    (a.0 - b.0).hypot(a.1 - b.1)
}

/// スライダーの通り道を約 step px 間隔の点列で返す。length で切る / 延長する。
pub fn curve_path(o: &HitObject, step: f64) -> Vec<P> {
    let mut pts = vec![(o.x as f64, o.y as f64)];
    pts.extend(o.points.iter().map(|&(x, y)| (x as f64, y as f64)));
    let raw = control_path(o.curve, &pts);
    if raw.len() < 2 { vec![pts[0], pts[0]] } else { resample(&raw, o.length, step) }
}

/// 制御点だけで決まる通り道（長さの指定は考えない）。
pub fn control_path(curve: char, pts: &[P]) -> Vec<P> {
    let mut raw = vec![];
    if curve == 'P' && pts.len() == 3 {
        raw = arc(pts[0], pts[1], pts[2]);
    }
    if raw.is_empty() {
        match curve {
            'B' | 'P' => {
                let mut seg = vec![pts[0]];
                for w in pts.windows(2) {
                    if w[0] == w[1] && seg.len() > 1 {
                        raw.extend(bezier(&seg)); // 赤アンカー
                        seg = vec![w[1]];
                    } else if w[0] != w[1] {
                        seg.push(w[1]);
                    }
                }
                if seg.len() > 1 {
                    raw.extend(bezier(&seg));
                }
            }
            'C' => raw = catmull(pts),
            _ => raw = pts.to_vec(),
        }
    }
    raw
}

fn bezier(p: &[P]) -> Vec<P> {
    if p.len() == 2 {
        return p.to_vec();
    }
    let n = (p.len() * 8).clamp(8, 64);
    let mut q = p.to_vec();
    (0..=n)
        .map(|i| {
            let t = i as f64 / n as f64;
            q.copy_from_slice(p);
            for k in (1..q.len()).rev() {
                for j in 0..k {
                    q[j] = (q[j].0 + (q[j + 1].0 - q[j].0) * t, q[j].1 + (q[j + 1].1 - q[j].1) * t);
                }
            }
            q[0]
        })
        .collect()
}

fn catmull(p: &[P]) -> Vec<P> {
    let mut out = vec![];
    for i in 0..p.len() - 1 {
        let (a, b, c, d) = (p[i.saturating_sub(1)], p[i], p[i + 1], p[(i + 2).min(p.len() - 1)]);
        for k in 0..13 {
            let t = k as f64 / 12.0;
            let f = |a: f64, b: f64, c: f64, d: f64| {
                0.5 * (2.0 * b
                    + (c - a) * t
                    + (2.0 * a - 5.0 * b + 4.0 * c - d) * t * t
                    + (3.0 * b - a - 3.0 * c + d) * t * t * t)
            };
            out.push((f(a.0, b.0, c.0, d.0), f(a.1, b.1, c.1, d.1)));
        }
    }
    out
}

fn arc(a: P, b: P, c: P) -> Vec<P> {
    let d = 2.0 * (a.0 * (b.1 - c.1) + b.0 * (c.1 - a.1) + c.0 * (a.1 - b.1));
    if d.abs() < 1e-3 {
        return vec![];
    }
    let sq = |p: P| p.0 * p.0 + p.1 * p.1;
    let (sa, sb, sc) = (sq(a), sq(b), sq(c));
    let ux = (sa * (b.1 - c.1) + sb * (c.1 - a.1) + sc * (a.1 - b.1)) / d;
    let uy = (sa * (c.0 - b.0) + sb * (a.0 - c.0) + sc * (b.0 - a.0)) / d;
    let r = dist(a, (ux, uy));
    let ang = |p: P| (p.1 - uy).atan2(p.0 - ux);
    let (t0, tb, t1) = (ang(a), ang(b), ang(c));
    let ccw = (tb - t0).rem_euclid(TAU) < (t1 - t0).rem_euclid(TAU);
    let sweep = if ccw { (t1 - t0).rem_euclid(TAU) } else { -(t0 - t1).rem_euclid(TAU) };
    let n = ((sweep.abs() * r / 6.0) as usize).clamp(8, 4096); // ほぼ直線だと半径が限りなく大きくなる
    (0..=n)
        .map(|i| {
            let t = t0 + sweep * i as f64 / n as f64;
            (ux + r * t.cos(), uy + r * t.sin())
        })
        .collect()
}

fn resample(p: &[P], length: f64, step: f64) -> Vec<P> {
    let n = ((length / step).ceil() as usize).max(1);
    let mark = |k: usize| length * (k + 1) as f64 / n as f64;
    let (mut out, mut done, mut k) = (vec![p[0]], 0.0, 0);
    let (mut a, mut dir) = (p[0], (1.0, 0.0));
    for &b in &p[1..] {
        let d = dist(a, b);
        if d < 1e-9 {
            continue;
        }
        dir = ((b.0 - a.0) / d, (b.1 - a.1) / d);
        while k < n && mark(k) <= done + d {
            let u = mark(k) - done;
            out.push((a.0 + dir.0 * u, a.1 + dir.1 * u));
            k += 1;
        }
        done += d;
        a = b;
    }
    while k < n {
        // 制御点より長い分は直進
        let u = mark(k) - done;
        out.push((a.0 + dir.0 * u, a.1 + dir.1 * u));
        k += 1;
    }
    out
}

/// 画面からはみ出したノーツを内側へ寄せる。大きすぎるスライダーは縮めず、寄せるだけ。
pub fn fit_inside(o: &mut HitObject) {
    let p = if o.kind == Kind::Slider { curve_path(o, 4.0) } else { vec![(o.x as f64, o.y as f64)] };
    let shift = |v: &mut dyn Iterator<Item = f64>, size: f64| {
        let (lo, hi) = v.fold((f64::MAX, f64::MIN), |(l, h), x| (l.min(x), h.max(x)));
        if lo < 0.0 {
            (-lo).ceil() as i32
        } else if hi > size {
            -(hi - size).ceil() as i32
        } else {
            0
        }
    };
    let (dx, dy) = (shift(&mut p.iter().map(|q| q.0), WIDTH), shift(&mut p.iter().map(|q| q.1), HEIGHT));
    o.x += dx;
    o.y += dy;
    for q in &mut o.points {
        *q = (q.0 + dx, q.1 + dy);
    }
}

// ---- .osz -------------------------------------------------------------------

pub fn safe_name(s: &str) -> String {
    let s: String =
        oneline(s).chars().map(|c| if c < ' ' || r#"\/:*?"<>|"#.contains(c) { '_' } else { c }).collect();
    let s: String = s.trim_matches([' ', '.']).chars().take(80).collect();
    if s.is_empty() { "untitled".into() } else { s }
}

/// maps と、音源や背景 (zip 内の名前, 中身) から .osz を作る。
pub fn pack_osz(maps: &[Beatmap], files: &[(&str, &[u8])]) -> Result<Vec<u8>> {
    let mut z = zip::ZipWriter::new(std::io::Cursor::new(vec![]));
    let pack = zip::write::SimpleFileOptions::default();
    let store = pack.compression_method(zip::CompressionMethod::Stored); // 音声や画像は縮まないのでそのまま
    for (name, body) in files {
        z.start_file(*name, store)?;
        z.write_all(body)?;
    }
    let mut used: Vec<String> = vec![];
    for m in maps {
        // 中のファイル名は、文字化けしないよう英数字だけにする。長いときは曲名の方を縮める
        // （難易度名が切れると、どれも同じ名前になってしまう）
        let short = |s: &str, n: usize| ascii(s).chars().take(n).collect::<String>();
        let latin = m.latin();
        let mut k = 1;
        let name = loop {
            let count = if k > 1 { format!(" {k}") } else { String::new() };
            let tail = format!(" ({}) [{}{count}]", short(&m.creator, 16), short(&m.version, 24));
            let head = short(&format!("{} - {}", latin.1, latin.0), 80 - tail.len());
            let name = safe_name(&(head.trim_end().to_string() + &tail)) + ".osu";
            if !used.iter().any(|u| u.eq_ignore_ascii_case(&name)) {
                break name;
            }
            k += 1;
        };
        z.start_file(&name, pack)?;
        used.push(name);
        z.write_all(m.dumps().as_bytes())?;
    }
    Ok(z.finish()?.into_inner())
}

pub fn read_osz(path: &Path) -> Result<Vec<Beatmap>> {
    // 展開すると巨大になる細工をした zip でメモリを使い切らないための上限
    const MAX_FILE: u64 = 10 << 20;
    const MAX_ALL: usize = 100 << 20;
    let mut total = 0;
    let mut z = zip::ZipArchive::new(std::fs::File::open(path)?).context("zip として開けません")?;
    let mut out = vec![];
    for i in 0..z.len() {
        let mut f = z.by_index(i)?;
        if f.name()?.to_lowercase().ends_with(".osu") {
            let mut raw = vec![];
            f.by_ref().take(MAX_FILE).read_to_end(&mut raw)?;
            total += raw.len();
            ensure!(total <= MAX_ALL, "中の譜面が大きすぎます");
            out.push(parse(&String::from_utf8_lossy(&raw)));
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Beatmap {
        let mut s = HitObject::circle(1000, 100, 100);
        s.kind = Kind::Slider;
        s.new_combo = true;
        s.curve = 'P';
        s.points = vec![(150, 60), (200, 100)];
        s.slides = 2;
        s.length = 70.0;
        s.edge_sounds = vec![0, 8, 4];
        s.edge_samples = vec![(1, 2), (0, 0), (2, 3)];
        s.sample = (2, 1);
        let mut m = Beatmap { title: "夜の歌 Night".into(), ..Default::default() };
        m.timing = vec![TimingPoint::red(20.125, 333.333333333, 4)];
        m.timing.push(TimingPoint {
            beat_length: -50.0,
            uninherited: false,
            ..TimingPoint::red(900.0, 1.0, 4)
        });
        m.objects = vec![HitObject::circle(500, 10, 20), s];
        m.objects[1].end_time = (1000.0 + m.slider_duration(&m.objects[1])).round() as i32;
        m
    }

    #[test]
    fn modes_have_names() {
        for m in [Mode::Std, Mode::Taiko, Mode::Catch, Mode::Mania(4), Mode::Mania(10)] {
            assert_eq!(m.to_string().parse(), Ok(m));
            let json = serde_json::to_string(&m).unwrap();
            assert_eq!(serde_json::from_str::<Mode>(&json).unwrap(), m);
            let cs = m.keys().map_or(4.0, f64::from);
            assert_eq!(Beatmap { mode: m.id(), cs, ..Default::default() }.game(), m);
        }
        assert_eq!("CTB".parse(), Ok(Mode::Catch));
        for bad in ["3k", "11k", "k", "mania", ""] {
            assert!(bad.parse::<Mode>().is_err(), "{bad}");
        }
        let names =
            [(Mode::Std, 1.9, "Easy"), (Mode::Std, 2.0, "Normal"), (Mode::Mania(7), 9.0, "7K Expert+")];
        for (m, stars, name) in
            names.into_iter().chain([(Mode::Taiko, 5.0, "Oni"), (Mode::Catch, 3.0, "Platter")])
        {
            assert_eq!(m.level(stars), name);
        }
    }

    #[test]
    fn round_trip() {
        let m = sample();
        let back = parse(&m.dumps());
        assert_eq!(back.objects, m.objects);
        assert_eq!(back.timing, m.timing);
        assert_eq!(back.title, "夜の歌 Night");
        assert!(m.dumps().contains("Title:Night\n"));
    }

    #[test]
    fn mania_round_trip() {
        let note = |t, c| HitObject::circle(t, column_x(c, 7), 192);
        let hold = HitObject {
            kind: Kind::Hold,
            end_time: 900,
            sample: (2, 1),
            volume: 55,
            hitsound: 8,
            ..note(500, 6)
        };
        let m = Beatmap {
            mode: 3,
            cs: 7.0,
            timing: vec![TimingPoint::red(0.0, 400.0, 4)],
            objects: vec![note(100, 0), hold],
            ..Default::default()
        };
        assert!(m.dumps().contains("\n475,192,500,128,8,900:2:1:0:55:\n"), "{}", m.dumps());
        let back = parse(&m.dumps());
        assert_eq!((back.objects.clone(), back.keys()), (m.objects, Some(7)));
        for k in KEYS {
            let k = k as i32;
            assert!((0..k).all(|c| HitObject::circle(0, column_x(c, k), 192).column(k) == c), "{k}");
        }
    }

    #[test]
    fn numbers() {
        assert_eq!(num(4.0), "4");
        assert_eq!(num(-50.0), "-50");
        assert_eq!(num(333.3333333333333), "333.333333333");
        assert_eq!(num(0.1 + 0.2), "0.3");
        assert_eq!(num(123456.0), "123456");
    }

    #[test]
    fn broken_lines_are_skipped() {
        let m = parse(
            "[TimingPoints]\n0,500,4\nx,y\n10,NaN\n[HitObjects]\n1,2,3\n5,6,700,1,0\n1,1,9,2,0,B|x,1,0\n",
        );
        assert_eq!((m.timing.len(), m.objects.len()), (1, 1));
        assert!(parse("").timing.is_empty());
    }

    #[test]
    fn absurd_sliders_are_harmless() {
        let m = parse(
            "[TimingPoints]\n0,500,4\n[HitObjects]\n0,0,100,2,0,L|9:9,2000000000,50\n\
             0,0,200,2,0,L|9:9,1,1e12\n-10000,0,300,2,0,P|10001:1|10000:1,1,100\n",
        );
        assert_eq!(m.objects.len(), 1);
        assert!(control_path('P', &[(-10000.0, 0.0), (10001.0, 1.0), (10000.0, 1.0)]).len() < 5000);
        assert!(curve_path(&m.objects[0], 4.0).len() < 100);
    }

    #[test]
    fn path_has_the_right_length() {
        for (c, pts) in [
            ('L', vec![(200, 100)]),
            ('P', vec![(150, 60), (200, 100)]),
            ('B', vec![(150, 0), (150, 0), (200, 99)]),
        ] {
            let mut o = HitObject::circle(0, 100, 100);
            (o.kind, o.curve, o.points, o.length) = (Kind::Slider, c, pts, 90.0);
            let p = curve_path(&o, 2.0);
            let len: f64 = p.windows(2).map(|w| dist(w[0], w[1])).sum();
            assert!((len - 90.0).abs() < 2.0, "{c} {len}");
        }
    }

    #[test]
    fn stays_inside() {
        let mut o = HitObject::circle(0, 500, -7);
        (o.kind, o.curve, o.points, o.length) = (Kind::Slider, 'L', vec![(560, -7)], 60.0);
        fit_inside(&mut o);
        assert!(
            curve_path(&o, 4.0).iter().all(|p| (0.0..=512.0).contains(&p.0) && (0.0..=384.0).contains(&p.1))
        );
    }

    #[test]
    fn long_names_keep_the_difficulties_apart() {
        let long = "Very Long Name From The Original Soundtrack".repeat(2);
        let map =
            |v: &str| Beatmap { title: long.clone(), artist: long.clone(), version: v.into(), ..sample() };
        // 記号だけの名前は英数字にするとどちらも Untitled になる
        let maps = [map("Normal"), map("Hard"), map("★"), map("☆")];
        let z = pack_osz(&maps, &[("audio.mp3", b"x")]).unwrap();
        let z = zip::ZipArchive::new(std::io::Cursor::new(z)).unwrap();
        let names: Vec<_> = z.file_names().map(|n| n.unwrap().to_string()).collect();
        assert_eq!(names.len(), 5, "{names:?}");
        assert!(names.iter().any(|n| n.ends_with("[Hard].osu")), "{names:?}");
        assert!(names.iter().all(|n| n.len() <= 100), "{names:?}");
    }

    #[test]
    fn unique_versions_avoid_collisions() {
        let got = unique_versions(&[
            (Mode::Std, 2.36, "Normal"),
            (Mode::Std, 4.73, "Insane"),
            (Mode::Std, 4.76, "Insane"),
            (Mode::Std, 5.12, "Insane"),
            (Mode::Mania(4), 4.05, "4K Insane"),
            (Mode::Mania(4), 4.06, "4K Insane"),
            (Mode::Mania(4), 4.30, "4K Insane"),
            (Mode::Mania(4), 4.35, "4K Insane"),
        ]);
        assert_eq!(
            got,
            vec![
                "Normal",
                "Light Insane",
                "Insane",
                "Upper Insane",
                "4K Light Insane",
                "4K Insane",
                "4K Upper Insane",
                "4K Insane+",
            ]
        );
    }

    #[test]
    fn names() {
        assert_eq!(safe_name("a/b:c?. "), "a_b_c_");
        assert_eq!(safe_name("..."), "untitled");
    }
}
