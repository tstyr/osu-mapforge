//! 配置の手本。実際の譜面を「前のノーツからどう動いたか」の列に直して貯める。
//!
//! 保存先の .npz は元の譜面の形そのものを含むので、再配布しないこと。

use std::io::Read;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use rayon::prelude::*;

use crate::npz::{self, Array, Data, Npz};
use crate::osufile::{Beatmap, Kind, P, curve_path, parse, read_osz};

/// 何個続きの同じリズムを探すか
pub const LEVELS: [usize; 6] = [8, 6, 4, 3, 2, 1];
pub const CURVES: [char; 3] = ['L', 'P', 'B'];

/// リズムが同じかどうかを見る番号。1/12 拍単位。
pub fn note_code(gap_beats: f64, kind: i64, dur_beats: f64, slides: i32) -> i64 {
    let gap = (gap_beats * 12.0).round_ties_even().clamp(0.0, 48.0) as i64;
    let dur = (dur_beats * 12.0).round_ties_even().clamp(0.0, 96.0) as i64;
    gap | kind << 6 | dur << 8 | (slides.min(7) as i64) << 15
}

/// 続けて並んだ番号をまとめたハッシュ
fn roll(codes: &[i64]) -> u64 {
    codes.iter().fold(0, |h: u64, &c| h.wrapping_mul(1_000_003).wrapping_add(c as u64).wrapping_add(7))
}

#[derive(Default)]
pub struct Style {
    map_id: Vec<i64>,
    pub stars: Vec<f32>,
    code: Vec<i64>,
    /// 1拍(ms)
    pub beat: Vec<f32>,
    /// 前のノーツの終点 → この始点
    pub step: Vec<[f32; 2]>,
    /// 始点 → スライダー終点（折り返しを含めた最終位置ではなく、片道の端）
    pub span: Vec<[f32; 2]>,
    /// スライダーの途中の点（はみ出しの判定用）
    pub mids: Vec<[f32; 6]>,
    /// 直前の移動方向
    pub heading: Vec<f32>,
    pub length: Vec<f32>,
    pub slides: Vec<i64>,
    curve: Vec<i64>,
    ctrl_at: Vec<i64>,
    /// 制御点。始点からの相対
    ctrl: Vec<[f32; 2]>,
    /// 譜面ごとの (★, スライダー率)
    slider_ratio: Vec<[f32; 2]>,
    /// LEVELS ごとの、ハッシュ順に並べた (ハッシュ, 位置)
    index: Vec<Vec<(u64, u32)>>,
}

impl Style {
    fn indexed(mut self) -> Self {
        self.index = LEVELS
            .iter()
            .map(|&lv| {
                let mut v: Vec<(u64, u32)> = (0..(self.code.len() + 1).saturating_sub(lv))
                    .filter(|&i| self.map_id[i] == self.map_id[i + lv - 1])
                    .map(|i| (roll(&self.code[i..i + lv]), i as u32))
                    .collect();
                v.sort_unstable();
                v
            })
            .collect();
        self
    }

    pub fn len(&self) -> usize {
        self.code.len()
    }

    pub fn is_empty(&self) -> bool {
        self.code.is_empty()
    }

    pub fn maps(&self) -> usize {
        self.slider_ratio.len()
    }

    /// codes と同じリズムの並びが始まる位置。長さは LEVELS のどれか。
    pub fn find(&self, codes: &[i64]) -> impl Iterator<Item = usize> + '_ {
        let v = LEVELS.iter().position(|l| *l == codes.len()).map_or(&[][..], |k| &self.index[k]);
        let key = roll(codes);
        let from = v.partition_point(|e| e.0 < key);
        v[from..].iter().take_while(move |e| e.0 == key).map(|e| e.1 as usize)
    }

    /// i 番目のスライダーの (曲線の種類, 制御点)
    pub fn shape(&self, i: usize) -> (char, &[[f32; 2]]) {
        (CURVES[self.curve[i] as usize], &self.ctrl[self.ctrl_at[i] as usize..self.ctrl_at[i + 1] as usize])
    }

    pub fn slider_share(&self, stars: f64) -> f64 {
        let (mut sum, mut total) = (0.0, 0.0);
        for r in &self.slider_ratio {
            let w = (-0.5 * ((r[0] as f64 - stars) / 0.6).powi(2)).exp() + 1e-6;
            sum += w * r[1] as f64;
            total += w;
        }
        sum / total
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(d) = path.parent() {
            std::fs::create_dir_all(d)?;
        }
        let n = self.len();
        let f = |shape: &[usize], v: &[f32]| Array::new(shape, Data::F32(v.to_vec()));
        let i = |v: &[i64]| Array::new(&[v.len()], Data::I64(v.to_vec()));
        let tmp = path.with_extension("tmp");
        npz::write(
            std::io::BufWriter::new(std::fs::File::create(&tmp)?),
            &[
                ("map_id", i(&self.map_id)),
                ("stars", f(&[n], &self.stars)),
                ("code", i(&self.code)),
                ("beat", f(&[n], &self.beat)),
                ("move", f(&[n, 2], self.step.as_flattened())),
                ("span", f(&[n, 2], self.span.as_flattened())),
                ("mids", f(&[n, 3, 2], self.mids.as_flattened())),
                ("heading", f(&[n], &self.heading)),
                ("length", f(&[n], &self.length)),
                ("slides", i(&self.slides)),
                ("curve", i(&self.curve)),
                ("ctrl_at", i(&self.ctrl_at)),
                ("ctrl", f(&[self.ctrl.len(), 2], self.ctrl.as_flattened())),
                ("slider_ratio", f(&[self.maps(), 2], self.slider_ratio.as_flattened())),
            ],
        )?;
        std::fs::rename(tmp, path)?;
        Ok(())
    }

    pub fn load(path: &Path) -> Result<Self> {
        let file =
            std::fs::File::open(path).with_context(|| format!("手本が開けません: {}", path.display()))?;
        let mut z = Npz::read(std::io::BufReader::new(file))?;
        let mut f = |k: &str| z.take(k).map(Array::f32);
        fn split<const N: usize>(v: Vec<f32>) -> Vec<[f32; N]> {
            v.as_chunks().0.to_vec()
        }
        let mut s = Self {
            stars: f("stars")?,
            beat: f("beat")?,
            step: split(f("move")?),
            span: split(f("span")?),
            mids: split(f("mids")?),
            heading: f("heading")?,
            length: f("length")?,
            ctrl: split(f("ctrl")?),
            slider_ratio: split(f("slider_ratio")?),
            ..Default::default()
        };
        let mut i = |k: &str| z.take(k).map(Array::i64);
        (s.map_id, s.code, s.slides) = (i("map_id")?, i("code")?, i("slides")?);
        (s.curve, s.ctrl_at) = (i("curve")?, i("ctrl_at")?);
        let n = s.len();
        let sizes = [s.map_id.len(), s.stars.len(), s.beat.len(), s.step.len(), s.span.len(), s.mids.len()];
        let sizes = [&sizes[..], &[s.heading.len(), s.length.len(), s.slides.len(), s.curve.len()]].concat();
        ensure!(
            n > 0
                && !s.slider_ratio.is_empty()
                && sizes.iter().all(|&x| x == n)
                && s.ctrl_at.len() == n + 1
                && s.ctrl_at[0] == 0
                && s.ctrl_at.is_sorted()
                && s.ctrl_at[n] as usize == s.ctrl.len()
                && s.curve.iter().all(|c| (0..3).contains(c)),
            "手本のファイルが壊れています: {}",
            path.display()
        );
        Ok(s.indexed())
    }

    /// (★, 譜面) の列から手本を作る。
    pub fn build(maps: &[(f64, Beatmap)]) -> Result<Self> {
        let mut s = Self { ctrl_at: vec![0], ..Default::default() };
        for (n, (stars, bm)) in maps.iter().enumerate() {
            if bm.mode == 0 && bm.objects.len() >= 20 && bm.has_red() {
                s.add(n as i64, *stars as f32, bm);
            }
        }
        ensure!(!s.slider_ratio.is_empty(), "使える osu!standard の譜面が見つかりません");
        Ok(s.indexed())
    }

    fn add(&mut self, id: i64, stars: f32, bm: &Beatmap) {
        let mut prev: Option<(P, i32)> = None;
        let mut head = 0.0f64;
        for o in &bm.objects {
            let beat = bm.red_at(o.time as f64).beat_length;
            let at = (o.x as f64, o.y as f64);
            let mut kind = match o.kind {
                Kind::Circle => 0,
                Kind::Slider => 1,
                Kind::Spinner => 2,
                Kind::Hold => continue, // standard にはない
            };
            let mut end = at;
            let (mut rel, mut curve, mut length, mut slides) = ([(0.0, 0.0); 4], 0, 0.0, 1);
            if o.kind == Kind::Slider {
                match CURVES.iter().position(|c| *c == o.curve) {
                    Some(c) if o.points.len() <= 12 && o.length <= 800.0 => {
                        let path = curve_path(o, (o.length / 4.0).max(2.0));
                        rel = [0.25, 0.5, 0.75, 1.0].map(|q| {
                            let p = path[(q * (path.len() - 1) as f64).round_ties_even() as usize];
                            (p.0 - at.0, p.1 - at.1)
                        });
                        self.ctrl.extend(
                            o.points.iter().map(|p| [(p.0 as f64 - at.0) as f32, (p.1 as f64 - at.1) as f32]),
                        );
                        (curve, length, slides) = (c as i64, o.length, o.slides);
                        if slides % 2 == 1 {
                            end = (at.0 + rel[3].0, at.1 + rel[3].1);
                        }
                    }
                    _ => kind = 3, // 珍しい形は手本にしない
                }
            }
            let step = prev.map_or((0.0, 0.0), |(p, _)| (at.0 - p.0, at.1 - p.1));
            let gap = prev.map_or(4.0, |(_, t)| (o.time - t) as f64 / beat);
            self.map_id.push(id);
            self.stars.push(stars);
            self.code.push(note_code(gap, kind, (o.end() - o.time) as f64 / beat, slides));
            self.beat.push(beat as f32);
            self.step.push([step.0 as f32, step.1 as f32]);
            self.span.push([rel[3].0 as f32, rel[3].1 as f32]);
            self.mids
                .push(std::array::from_fn(|i| (if i % 2 == 0 { rel[i / 2].0 } else { rel[i / 2].1 }) as f32));
            self.heading.push(head as f32);
            self.length.push(length as f32);
            self.slides.push(slides as i64);
            self.curve.push(curve);
            self.ctrl_at.push(self.ctrl.len() as i64);
            if kind == 1 && slides % 2 == 1 {
                let tail = (rel[3].0 - rel[2].0, rel[3].1 - rel[2].1);
                if tail.0.hypot(tail.1) > 1.0 {
                    head = tail.1.atan2(tail.0);
                }
            } else if step.0.hypot(step.1) > 4.0 {
                head = step.1.atan2(step.0);
            }
            prev = Some((end, o.end()));
        }
        let sliders = bm.objects.iter().filter(|o| o.kind == Kind::Slider).count();
        self.slider_ratio.push([stars, sliders as f32 / bm.objects.len() as f32]);
    }
}

/// フォルダ・.osz・.osu から osu!standard の譜面を集める。壊れたファイルは飛ばす。
/// 多すぎるときは、偏らないよう limit 個のファイルを無作為に選ぶ。
pub fn collect(paths: &[PathBuf], limit: usize, log: &dyn Fn(&str)) -> Vec<Beatmap> {
    fn walk(p: &Path, out: &mut Vec<PathBuf>, unsure: &mut Vec<PathBuf>) {
        let mut items: Vec<_> = std::fs::read_dir(p).into_iter().flatten().flatten().collect();
        items.sort_by_key(|e| e.file_name());
        for e in items {
            // リンクはたどらない（輪になっていると終わらない）
            match e.file_type() {
                Ok(t) if t.is_dir() => walk(&e.path(), out, unsure),
                Ok(t) if t.is_file() => match ext(&e.path()).as_str() {
                    "osz" | "osu" => out.push(e.path()),
                    "" => unsure.push(e.path()),
                    _ => {}
                },
                _ => {}
            }
        }
    }
    let (mut files, mut unsure) = (vec![], vec![]);
    for p in paths {
        if p.is_dir() { walk(p, &mut files, &mut unsure) } else { files.push(p.clone()) }
    }
    let mut rng = fastrand::Rng::with_seed(1);
    // osu! lazer は、音や画像も含めた何万ものファイルを、拡張子なしで置いている。中を見るのは
    // 時間がかかるので、混ぜておいて、必要な数が見つかったらやめる
    rng.shuffle(&mut unsure);
    let mut found = vec![];
    for (i, some) in unsure.chunks(512).enumerate() {
        if found.len() >= limit {
            break;
        }
        log(&format!("譜面を探しています（{}個まで確認）", i * 512));
        found.extend(some.par_iter().filter(|p| is_map(p)).cloned().collect::<Vec<_>>());
    }
    found.truncate(limit);
    files.extend(found);
    if files.len() > limit {
        rng.shuffle(&mut files);
        files.truncate(limit);
    }
    let mut out = vec![];
    for q in files {
        let got = if ext(&q) == "osz" {
            read_osz(&q)
        } else {
            std::fs::read(&q).map(|b| vec![parse(&String::from_utf8_lossy(&b))]).map_err(Into::into)
        };
        match got {
            Ok(v) => out.extend(v),
            Err(e) => log(&format!("読み飛ばし: {} ({e})", q.display())),
        }
    }
    out.retain(|b| b.mode == 0 && b.has_red() && !b.objects.is_empty());
    out
}

/// 拡張子のないファイルが .osu かどうか。
fn is_map(p: &Path) -> bool {
    let mut head = vec![];
    let n = std::fs::File::open(p).and_then(|f| f.take(24).read_to_end(&mut head));
    n.is_ok() && String::from_utf8_lossy(&head).contains("osu file format")
}

fn ext(p: &Path) -> String {
    p.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default()
}
