//! 譜面の背景画像。

use anyhow::{Result, bail};

/// 画像を、osu! が読める形と手ごろな大きさに整える。戻り値は .osz の中の (名前, 中身)。
pub fn prepare(_raw: &[u8]) -> Result<(String, Vec<u8>)> {
    bail!("背景画像にはまだ対応していません")
}
