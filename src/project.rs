//! 1曲ぶんの作業: 読み込み、3つの作り方の使い分け、.osz にまとめる所まで。

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use anyhow::{Context, Result, bail};

use crate::ai::{self, Device, Job, Known, Model, Ruleset};
use crate::background;
use crate::generate::{self, Engine, Hints, Made, Options, Song, red_lines, splice};
use crate::osufile::{Beatmap, TimingPoint, pack_osz, safe_name};
use crate::paths;

const NOBODY: &str = "mapforge";

fn creator_file() -> PathBuf {
    paths::home().join("creator.txt")
}

/// 譜面の作者名。一度決めたら、どの曲の .osz にもこれを入れる。
/// 投稿には osu! のユーザー名と同じである必要があるので、決めるまではそれを使う。
pub fn creator() -> String {
    let set = fs::read_to_string(creator_file()).unwrap_or_default().trim().to_string();
    if !set.is_empty() {
        return set;
    }
    let found = paths::osu_settings().iter().find_map(|f| user_name(&fs::read_to_string(f).ok()?));
    found.unwrap_or_else(|| NOBODY.into())
}

/// osu! の設定に残っているユーザー名。メールアドレスでログインしていれば使わない。
fn user_name(settings: &str) -> Option<String> {
    let all = settings.lines().filter_map(|l| l.split_once('='));
    let name = all.filter(|(k, _)| k.trim() == "Username").map(|(_, v)| v.trim()).next()?;
    (!name.is_empty() && !name.contains('@')).then(|| name.into())
}

/// 作者名を覚える。空なら元に戻す。
pub fn set_creator(name: &str) -> Result<()> {
    let name: String = name.chars().filter(|c| !c.is_control()).take(50).collect();
    fs::create_dir_all(paths::home())?;
    fs::write(creator_file(), name.trim()).context("作者名を保存できませんでした")
}

#[derive(Clone)]
pub struct Project {
    pub song: Song,
    /// .osz に入れる音源の名前と中身
    pub audio: Arc<(String, Vec<u8>)>,
    /// 背景画像の名前と中身
    pub background: Option<Arc<(String, Vec<u8>)>>,
    /// AIに聴かせる音
    listen: Arc<Vec<f32>>,
}

impl Project {
    pub fn open(path: &Path, hints: Hints) -> Result<Self> {
        let (song, a) = Song::load(path, hints)?;
        let background = a.cover.as_deref().and_then(|c| background::prepare(c).ok()).map(Arc::new);
        Ok(Self {
            song,
            audio: Arc::new(a.for_osu(path)?),
            background,
            listen: Arc::new(ai::listen_track(&a)),
        })
    }

    /// いまの拍で作った譜面か。拍を変える前の譜面とは、つないだり混ぜたりできない。
    pub fn fits(&self, b: &Beatmap) -> bool {
        let beats = |t: &TimingPoint| (t.time, t.beat_length);
        let now = red_lines(&self.song.tempo);
        b.timing.iter().filter(|t| t.uninherited).map(beats).eq(now.iter().map(beats))
    }

    /// (ファイル名, 中身)。同じ名前の難易度には番号を付けて区別する。
    pub fn package<'a>(&self, maps: impl IntoIterator<Item = &'a Made>) -> Result<(String, Vec<u8>)> {
        let mut out: Vec<Beatmap> = vec![];
        let creator = creator();
        for m in maps {
            let mut b = m.beatmap.clone();
            (b.title, b.artist) = (self.song.title.clone(), self.song.artist.clone());
            (b.title_ascii, b.artist_ascii) = (self.song.title_ascii.clone(), self.song.artist_ascii.clone());
            b.creator = creator.clone();
            b.audio_filename = self.audio.0.clone();
            b.background = self.background.as_ref().map_or(String::new(), |g| g.0.clone());
            let base = b.version.clone();
            let mut k = 2;
            while out.iter().any(|o| o.version == b.version) {
                b.version = format!("{base} {k}");
                k += 1;
            }
            out.push(b);
        }
        let name = safe_name(&format!("{} - {}", self.song.artist, self.song.title)) + ".osz";
        let files = [Some(&self.audio), self.background.as_ref()].into_iter().flatten();
        Ok((name, pack_osz(&out, &files.map(|f| (&*f.0, &*f.1)).collect::<Vec<_>>())?))
    }
}

/// 譜面を作る係。AIモデルは最初に使うときに読み込み、使い回す。
#[derive(Default)]
pub struct Maker {
    pub device: Device,
    pub stop: Arc<AtomicBool>,
    model: Option<Model>,
    known: Known,
}

/// 1回の注文で作るものの一覧。first に続けて、同じ曲の osu!mania の譜面を also の鍵数ごとに作る。
/// 手本は osu! の譜面専用で、osu!mania 用のAIは別に入れるものなので、使えないときはルールで作る。
pub fn with_keys(first: Options, also: &[u8], holds: Option<f64>, mania_ai: bool) -> Vec<Options> {
    let mut also = also.to_vec();
    also.sort();
    also.dedup();
    let ai = first.engine == Engine::Ai;
    let extra = also.into_iter().map(|k| Options {
        engine: if ai && mania_ai { Engine::Ai } else { Engine::Rule },
        style: None,
        keys: Some(k),
        slider: holds,
        // AIは量の指示を受け付けないので、代わりにルールで作るときも標準にする
        density: if ai { 1.0 } else { first.density },
        ..first.clone()
    });
    let extra: Vec<_> = extra.collect();
    std::iter::once(first).chain(extra).collect()
}

impl Maker {
    pub fn new(device: Device, stop: Arc<AtomicBool>) -> Self {
        Self { device, stop, model: None, known: Known::default() }
    }

    /// GPU のメモリを空ける。
    pub fn rest(&mut self) {
        self.model = None;
    }

    /// AIに作らせる。GPUの計算が途中で失敗したら、CPUで最初からやり直す。
    fn with_ai(
        &mut self,
        rules: Ruleset,
        log: &dyn Fn(&str),
        mut run: impl FnMut(&mut Model) -> Result<Made>,
    ) -> Result<Made> {
        let m = self.model(rules, self.device, log)?;
        let e = match run(m) {
            Err(e) if m.broken => e,
            done => {
                // 壊れる前にできたものを返すこともある
                self.model.take_if(|m| m.broken);
                return done;
            }
        };
        let on_gpu = m.on_gpu();
        self.model = None; // 壊れたものを使い回さない
        if !on_gpu || self.device != Device::Auto {
            return Err(e);
        }
        log(&format!("GPUでの計算に失敗したので、CPUでやり直します（遅くなります）: {e:#}"));
        run(self.model(rules, Device::Cpu, log)?)
    }

    fn model(&mut self, rules: Ruleset, device: Device, log: &dyn Fn(&str)) -> Result<&mut Model> {
        // 両方を置くとメモリが倍になるので、遊び方が変わったら入れ替える
        self.model.take_if(|m| m.rules != rules);
        if self.model.is_none() {
            if !ai::setup::ready(rules) {
                let (game, flag) =
                    if rules == Ruleset::Mania { ("osu!mania 用の", " --mania") } else { ("", "") };
                bail!(
                    "{game}AIの準備がまだです。画面の「AIを使えるようにする」か、mapforge ai-setup{flag} を実行してください"
                );
            }
            log("AIを起動しています");
            let mut m = Model::open(rules, device, log)?;
            m.stop = self.stop.clone();
            self.model = Some(m);
        }
        Ok(self.model.as_mut().unwrap())
    }

    pub fn make(&mut self, p: &Project, stars: f64, opt: &Options, log: &dyn Fn(&str)) -> Result<Made> {
        if self.stop.load(Relaxed) {
            bail!("中止しました");
        }
        if opt.engine == Engine::Ai {
            let mut known = std::mem::take(&mut self.known);
            let made = self.with_ai(Ruleset::of(opt.keys), log, |m| {
                ai::make_map_knowing(m, &p.song, &p.listen, stars, opt, Job::Whole, &mut known, log)
            });
            self.known = known;
            return made;
        }
        generate::make_map(&p.song, stars, opt, log)
    }

    /// start..end (ms) だけを、別の乱数で作り直す。
    pub fn redo(
        &mut self,
        p: &Project,
        old: &Made,
        opt: &Options,
        (start, end): (i32, i32),
        log: &dyn Fn(&str),
    ) -> Result<Made> {
        if !p.fits(&old.beatmap) {
            bail!("拍を変えた後は、先に全体を作り直してください");
        }
        let new = if opt.engine == Engine::Ai {
            self.with_ai(Ruleset::of(opt.keys), log, |m| {
                let job = Job::Part { start, end, ask: old.ask };
                ai::make_map(m, &p.song, &p.listen, old.target, opt, job, log)
            })?
        } else {
            generate::make_map(&p.song, old.target, opt, log)?
        };
        splice(&p.song, old, &new, start, end)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::anyhow;

    #[test]
    fn finds_the_user_name() {
        assert_eq!(user_name("Ruleset = osu\r\nUsername = Some One\r\nToken = x").unwrap(), "Some One");
        for s in ["", "Username = \n", "Username = a@example.com", "LastUsername = x"] {
            assert_eq!(user_name(s), None, "{s}");
        }
    }

    #[test]
    fn adds_mania_sets() {
        let first = |engine| Options { engine, density: 1.3, careful: true, seed: 9, ..Default::default() };
        let show = |v: Vec<Options>| -> Vec<_> {
            assert!(v.iter().all(|o| o.careful && o.seed == 9));
            v.into_iter().map(|o| (o.engine, o.keys, o.slider, o.density)).collect()
        };
        use Engine::*;
        let got = show(with_keys(first(Style), &[7, 4, 7], Some(0.3), true));
        let keys = |k, d| (Rule, Some(k), Some(0.3), d);
        assert_eq!(got, [(Style, None, None, 1.3), keys(4, 1.3), keys(7, 1.3)]);
        let got = show(with_keys(first(Ai), &[4], None, true));
        assert_eq!(got, [(Ai, None, None, 1.3), (Ai, Some(4), None, 1.0)]);
        let got = show(with_keys(first(Ai), &[4], Some(0.3), false));
        assert_eq!(got, [(Ai, None, None, 1.3), keys(4, 1.0)]);
        assert_eq!(with_keys(first(Rule), &[], None, true).len(), 1);
    }

    /// モデルと GPU がある PC でだけ動く。
    #[test]
    fn moves_to_the_cpu_when_the_gpu_fails() {
        if !ai::setup::ready(Ruleset::Std) || ai::gpu::list().is_empty() {
            return;
        }
        let made = || Made {
            beatmap: Beatmap::default(),
            stars: 3.0,
            target: 3.0,
            issues: vec![],
            borrowed: 0.0,
            ask: 3.0,
        };
        let mut k = Maker::default();
        let run = |m: &mut Model| {
            if !m.on_gpu() {
                return Ok(made());
            }
            m.broken = true;
            Err(anyhow!("壊れた"))
        };
        assert!(k.with_ai(Ruleset::Std, &|_| {}, run).is_ok());
        assert!(!k.model.as_ref().unwrap().on_gpu());

        // GPU のせいでない失敗（やめた、ノーツが無いなど）では、やり直さない
        k.rest();
        assert!(k.with_ai(Ruleset::Std, &|_| {}, |_| Err(anyhow!("中止しました"))).is_err());
        assert!(k.model.as_ref().unwrap().on_gpu());

        // 途中で壊れても、できたものがあればそれを返し、壊れたモデルは捨てる
        let saved = |m: &mut Model| {
            m.broken = true;
            Ok(made())
        };
        assert!(k.with_ai(Ruleset::Std, &|_| {}, saved).is_ok() && k.model.is_none());

        // GPU を名指ししたときは、勝手に CPU へ移らない
        let id = ai::gpu::best(&ai::gpu::list()).unwrap().id;
        let mut k = Maker::new(Device::Gpu(id), Arc::default());
        assert!(k.with_ai(Ruleset::Std, &|_| {}, run).is_err() && k.model.is_none());
    }
}
