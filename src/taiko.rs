//! osu!taiko の譜面をルールで作る。

use anyhow::{Result, bail};

use crate::generate::{Made, Options, Song};
use crate::osufile::Beatmap;

/// 譜面の設定（OD など）。bm には osu! 用の値が入っている。AIで作るときも使う。
pub fn settings(_bm: &mut Beatmap, _stars: f64) {}

pub fn make_map(_song: &Song, _stars: f64, _opt: &Options, _log: &dyn Fn(&str)) -> Result<Made> {
    bail!("taiko の譜面はまだ作れません");
}

/// この遊び方だけの検査。`check::problems` から呼ばれる。
pub fn problems(_bm: &Beatmap) -> Vec<String> {
    vec![]
}
