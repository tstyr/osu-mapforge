//! 手元だけに置くもの（AIモデル、手本、作業ファイル）の場所。

use std::path::{Path, PathBuf};

use anyhow::{Result, bail};

pub fn home() -> PathBuf {
    if let Some(p) = std::env::var_os("MAPFORGE_HOME") {
        return p.into();
    }
    // 開発中（target/… の下で動いているとき）はリポジトリの .local を使う
    if let Ok(exe) = std::env::current_exe() {
        for d in exe.ancestors().skip(1) {
            if d.file_name().is_some_and(|n| n == "target")
                && let Some(p) = d.parent().map(|r| r.join(".local")).filter(|p| p.is_dir())
            {
                return p;
            }
        }
    }
    let base = std::env::var_os("LOCALAPPDATA").map(PathBuf::from).or_else(|| {
        std::env::var_os("XDG_DATA_HOME")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|h| Path::new(&h).join(".local/share")))
    });
    base.unwrap_or_else(std::env::temp_dir).join("mapforge")
}

pub fn styles() -> PathBuf {
    home().join("styles")
}

pub fn style_file(name: &str) -> PathBuf {
    styles().join(format!("{name}.style.npz"))
}

/// 名前かパスから手本を探す。標準の手本をまだ作っていないときは None（配置をルールで補う）。
pub fn find_style(name: &str) -> Result<Option<PathBuf>> {
    let name = if name.is_empty() { "default" } else { name };
    for p in [style_file(name), PathBuf::from(name)] {
        if p.is_file() {
            return Ok(Some(p));
        }
    }
    if name != "default" {
        bail!("手本 '{name}' がありません。README の「手本を作る」を見てください");
    }
    Ok(None)
}

/// PCに入っている osu! の譜面フォルダ。
pub fn osu_songs() -> Option<PathBuf> {
    let d = PathBuf::from(std::env::var_os("LOCALAPPDATA")?).join("osu!").join("Songs");
    d.is_dir().then_some(d)
}
