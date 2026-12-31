//! 1曲ぶんの作業: 読み込み、3つの作り方の使い分け、.osz にまとめる所まで。

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use anyhow::{Result, bail};

use crate::ai::{self, Device, Job, Model};
use crate::generate::{self, Engine, Hints, Made, Options, Song, splice};
use crate::osufile::{Beatmap, pack_osz, safe_name};

#[derive(Clone)]
pub struct Project {
    pub song: Song,
    /// .osz に入れる音源の名前と中身
    pub audio: Arc<(String, Vec<u8>)>,
    /// AIに聴かせる音
    listen: Arc<Vec<f32>>,
}

impl Project {
    pub fn open(path: &Path, hints: Hints) -> Result<Self> {
        let (song, a) = Song::load(path, hints)?;
        Ok(Self { song, audio: Arc::new(a.for_osu(path)?), listen: Arc::new(ai::listen_track(&a)) })
    }

    /// (ファイル名, 中身)。同じ名前の難易度には番号を付けて区別する。
    pub fn package<'a>(&self, maps: impl IntoIterator<Item = &'a Made>) -> Result<(String, Vec<u8>)> {
        let mut out: Vec<Beatmap> = vec![];
        for m in maps {
            let mut b = m.beatmap.clone();
            (b.title, b.artist) = (self.song.title.clone(), self.song.artist.clone());
            b.audio_filename = self.audio.0.clone();
            let base = b.version.clone();
            let mut k = 2;
            while out.iter().any(|o| o.version == b.version) {
                b.version = format!("{base} {k}");
                k += 1;
            }
            out.push(b);
        }
        let name = safe_name(&format!("{} - {}", self.song.artist, self.song.title)) + ".osz";
        Ok((name, pack_osz(&out, (&self.audio.0, &self.audio.1))?))
    }
}

/// 譜面を作る係。AIモデルは最初に使うときに読み込み、使い回す。
#[derive(Default)]
pub struct Maker {
    pub device: Device,
    pub stop: Arc<AtomicBool>,
    model: Option<Model>,
}

impl Maker {
    pub fn new(device: Device, stop: Arc<AtomicBool>) -> Self {
        Self { device, stop, model: None }
    }

    /// GPU のメモリを空ける。
    pub fn rest(&mut self) {
        self.model = None;
    }

    fn model(&mut self, log: &dyn Fn(&str)) -> Result<&mut Model> {
        if self.model.is_none() {
            if !ai::setup::ready() {
                bail!(
                    "AIの準備がまだです。画面の「AIを使えるようにする」か、mapforge ai-setup を実行してください"
                );
            }
            log("AIを起動しています");
            let mut m = Model::open(&ai::setup::dir(), self.device, log)?;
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
            return ai::make_map(self.model(log)?, &p.song, &p.listen, stars, opt, Job::Whole, log);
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
        let new = if opt.engine == Engine::Ai {
            let job = Job::Part { start, end, ask: old.ask };
            ai::make_map(self.model(log)?, &p.song, &p.listen, old.target, opt, job, log)?
        } else {
            generate::make_map(&p.song, old.target, opt, log)?
        };
        splice(&p.song, old, &new, start, end)
    }
}
