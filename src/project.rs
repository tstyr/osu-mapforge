//! 1曲ぶんの作業: 読み込み、3つの作り方の使い分け、.osz にまとめる所まで。

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use anyhow::{Context, Result, bail, ensure};

use crate::ai::{self, Device, Job, Known, Model, Ruleset};
use crate::audio;
use crate::background;
use crate::generate::{self, Engine, Hints, Made, Options, Song, red_lines, splice};
use crate::loudness;
use crate::osufile::{Beatmap, Mode, TimingPoint, pack_osz, safe_name};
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

fn volume_file() -> PathBuf {
    paths::home().join("volume.txt")
}

/// 曲の音量を自動でそろえるかどうか。どの曲にも使う。
pub fn levels_volume() -> bool {
    fs::read_to_string(volume_file()).map_or(true, |s| s.trim() != "off")
}

pub fn set_levels_volume(on: bool) -> Result<()> {
    fs::create_dir_all(paths::home())?;
    fs::write(volume_file(), if on { "on" } else { "off" }).context("音量の設定を保存できませんでした")
}

type Asset = Arc<(String, Vec<u8>)>;

#[derive(Clone)]
pub struct Project {
    pub song: Song,
    /// .osz に入れる音源の名前と中身
    pub audio: Asset,
    /// 音源の音量を元から変えた量 (dB)
    pub louder: f64,
    /// 背景画像の名前と中身
    pub background: Option<Asset>,
    /// AIに聴かせる音
    listen: Arc<Vec<f32>>,
}

fn levelled(a: &audio::Audio, path: &Path, on: bool) -> Result<(Asset, f64)> {
    let by = if on { loudness::gain(&a.channels, a.rate) } else { 0.0 };
    Ok((Arc::new(a.for_osu(path, by)?), by))
}

impl Project {
    pub fn open(path: &Path, hints: Hints) -> Result<Self> {
        let (song, a) = Song::load(path, hints)?;
        let background = a.cover.as_deref().and_then(|c| background::prepare(c).ok()).map(Arc::new);
        let (audio, louder) = levelled(&a, path, levels_volume())?;
        Ok(Self { song, audio, louder, background, listen: Arc::new(ai::listen_track(&a)) })
    }

    /// .osz に入れる音源を、元のファイルから作り直す。
    pub fn set_level(&mut self, source: &Path, on: bool) -> Result<()> {
        (self.audio, self.louder) = levelled(&audio::decode(source)?, source, on)?;
        Ok(())
    }

    /// いまの拍で作った譜面か。拍を変える前の譜面とは、つないだり混ぜたりできない。
    pub fn fits(&self, b: &Beatmap) -> bool {
        let beats = |t: &TimingPoint| (t.time, t.beat_length);
        let now = red_lines(&self.song.tempo);
        b.timing.iter().filter(|t| t.uninherited).map(beats).eq(now.iter().map(beats))
    }

    /// (ファイル名, 中身)。かぶる難易度名は `Light Insane` / `Insane` / `Upper Insane` のように分ける。
    pub fn package<'a>(&self, maps: impl IntoIterator<Item = &'a Made>) -> Result<(String, Vec<u8>)> {
        let maps: Vec<&Made> = maps.into_iter().collect();
        let keys: Vec<(Mode, f64, &str)> =
            maps.iter().map(|m| (m.beatmap.game(), m.stars, m.beatmap.version.as_str())).collect();
        let names = crate::osufile::unique_versions(&keys);
        let mut out: Vec<Beatmap> = vec![];
        let creator = creator();
        for (m, version) in maps.into_iter().zip(names) {
            let mut b = m.beatmap.clone();
            (b.title, b.artist) = (self.song.title.clone(), self.song.artist.clone());
            (b.title_ascii, b.artist_ascii) = (self.song.title_ascii.clone(), self.song.artist_ascii.clone());
            b.creator = creator.clone();
            b.audio_filename = self.audio.0.clone();
            b.background = self.background.as_ref().map_or(String::new(), |g| g.0.clone());
            b.version = version;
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

/// 1つの遊び方と、作る難易度の★
pub type Set = (Mode, Vec<f64>);

/// 1回の注文で作るものを、作る順に並べる。first は遊び方によらない設定。holds は長押しの割合。
/// 手本は osu! の譜面専用で、AIは遊び方ごとに入れるものなので、osu! 以外で使えないときはルールで作る。
pub fn plan(
    first: &Options,
    mut sets: Vec<Set>,
    holds: Option<f64>,
    ready: impl Fn(Ruleset) -> bool,
) -> Vec<(Options, f64)> {
    sets.sort_by_key(|s| s.0); // 同じモデルを続けて使う
    let mut out: Vec<(Options, f64)> = vec![];
    for (mode, mut stars) in sets {
        stars.sort_by(f64::total_cmp);
        let ai = first.engine == Engine::Ai;
        let by_rule = mode != Mode::Std && !(ai && ready(Ruleset::of(mode)));
        for x in stars {
            // 同じ★をいくつも頼まれたら、別の譜面にする
            let same = out.iter().filter(|o| o.0.mode == mode && o.1 == x).count() as u64;
            let opt = Options {
                engine: if by_rule { Engine::Rule } else { first.engine },
                style: first.style.clone().filter(|_| mode == Mode::Std),
                seed: first.seed + 101 * same,
                mode,
                slider: holds.filter(|_| mode.keys().is_some()),
                // AIは量の指示を受け付けないので、代わりにルールで作るときも標準にする
                density: if ai && by_rule { 1.0 } else { first.density },
                careful: first.careful,
                clean: first.clean,
            };
            out.push((opt, x));
        }
    }
    out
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
    fn with_ai<T>(
        &mut self,
        rules: Ruleset,
        log: &dyn Fn(&str),
        mut run: impl FnMut(&mut Model) -> Result<T>,
    ) -> Result<T> {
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
                let n = rules.name();
                bail!(
                    "{n} 用のAIの準備がまだです。画面の「AIを使えるようにする」か、mapforge ai-setup {n} を実行してください"
                );
            }
            log("AIを起動しています");
            let mut m = Model::open(rules, device, log)?;
            m.stop = self.stop.clone();
            self.model = Some(m);
        }
        Ok(self.model.as_mut().unwrap())
    }

    /// 同じ遊び方・長押し設定の AI 譜面を複数まとめて作る（GPU では並列に計算して速くする）。
    pub fn make_many(
        &mut self,
        p: &Project,
        items: &[(Options, f64)],
        log: &dyn Fn(&str),
    ) -> Result<Vec<Made>> {
        if self.stop.load(Relaxed) {
            bail!("中止しました");
        }
        if items.len() == 1 {
            return Ok(vec![self.make(p, items[0].1, &items[0].0, log)?]);
        }
        let rules = Ruleset::of(items[0].0.mode);
        let mut known = std::mem::take(&mut self.known);
        let made = self
            .with_ai(rules, log, |m| ai::make_maps_knowing(m, &p.song, &p.listen, items, &mut known, log));
        self.known = known;
        made
    }

    pub fn make(&mut self, p: &Project, stars: f64, opt: &Options, log: &dyn Fn(&str)) -> Result<Made> {
        if self.stop.load(Relaxed) {
            bail!("中止しました");
        }
        if opt.engine == Engine::Ai {
            let mut known = std::mem::take(&mut self.known);
            let made = self.with_ai(Ruleset::of(opt.mode), log, |m| {
                ai::make_map_knowing(m, &p.song, &p.listen, stars, opt, Job::Whole, &mut known, log)
            });
            self.known = known;
            return made;
        }
        let made = generate::make_map(&p.song, stars, opt, log)?;
        ensure!(!made.beatmap.objects.is_empty(), "ノーツを1つも置けませんでした。★を変えてみてください");
        Ok(made)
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
            self.with_ai(Ruleset::of(opt.mode), log, |m| {
                let job = Job::Part { start, end, ask: old.ask, jump: ai::jump(&old.beatmap) };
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
    fn plans_every_mode() {
        use Engine::*;
        use Mode::*;
        let first = |engine| Options { engine, density: 1.3, careful: true, seed: 9, ..Default::default() };
        let show = |v: Vec<(Options, f64)>| -> Vec<_> {
            assert!(v.iter().all(|o| o.0.careful));
            v.into_iter().map(|(o, x)| (o.engine, o.mode, x, o.slider, o.density, o.seed)).collect()
        };
        let sets = || vec![(Mania(4), vec![3.0, 2.0]), (Std, vec![5.0, 5.0]), (Taiko, vec![1.5])];
        let got = show(plan(&first(Style), sets(), Some(0.3), |_| true));
        let want = [
            (Style, Std, 5.0, None, 1.3, 9),
            (Style, Std, 5.0, None, 1.3, 110),
            (Rule, Taiko, 1.5, None, 1.3, 9),
            (Rule, Mania(4), 2.0, Some(0.3), 1.3, 9),
            (Rule, Mania(4), 3.0, Some(0.3), 1.3, 9),
        ];
        assert_eq!(got, want);
        // AIは、入っている遊び方だけ。osu! の分は、ないことを伝えられるようにそのままにする
        let got = show(plan(&first(Ai), sets(), None, |r| r == Ruleset::Mania));
        let got: Vec<_> = got.iter().map(|g| (g.0, g.1, g.4)).collect();
        let (std, mania) = ((Ai, Std, 1.3), (Ai, Mania(4), 1.3));
        assert_eq!(got, [std, std, (Rule, Taiko, 1.0), mania, mania]);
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
        assert!(k.with_ai(Ruleset::Std, &|_| {}, |_| Err::<Made, _>(anyhow!("中止しました"))).is_err());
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
