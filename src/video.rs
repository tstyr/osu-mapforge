//! オートプレイの動画を書き出す (danser)。

use std::path::Path;
use std::sync::atomic::AtomicBool;

use anyhow::{Result, bail};

/// 動画の道具が入っているか。
pub fn ready() -> bool {
    false
}

/// 動画の道具を取得する。途中で止めても、続きから進む。
pub fn setup(_stop: &AtomicBool, _log: &dyn Fn(&str)) -> Result<()> {
    bail!("動画の書き出しにはまだ対応していません")
}

/// .osz の中の難易度 version をオートで遊ぶ動画 (720p, mp4) を out に書く。
pub fn render(
    _osz: &[u8],
    _version: &str,
    _out: &Path,
    _stop: &AtomicBool,
    _log: &dyn Fn(&str),
) -> Result<()> {
    bail!("動画の書き出しにはまだ対応していません")
}
