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

/// osu! に入っている譜面から作る手本の名前
pub const FROM_OSU: &str = "osu!の譜面";

pub fn styles() -> PathBuf {
    home().join("styles")
}

pub fn style_file(name: &str) -> PathBuf {
    styles().join(format!("{name}.style.npz"))
}

/// 名前かパスから手本を探す。名前が空のときと、標準の手本をまだ作っていないときは None（配置をルールで補う）。
pub fn find_style(name: &str) -> Result<Option<PathBuf>> {
    if name.is_empty() {
        return Ok(None);
    }
    // 標準の手本がなければ、osu! の譜面から覚えたものを使う
    let spare = if name == "default" { FROM_OSU } else { name };
    for p in [style_file(name), style_file(spare), PathBuf::from(name)] {
        if p.is_file() {
            return Ok(Some(p));
        }
    }
    if name != "default" {
        bail!("手本 '{name}' がありません。README の「手本を作る」を見てください");
    }
    Ok(None)
}

/// osu! の設定ファイル（lazer、stable の順）。ユーザー名を知るためだけに読む。
pub fn osu_settings() -> Vec<PathBuf> {
    let at = |key: &str, rest: &str| std::env::var_os(key).map(|d| PathBuf::from(d).join(rest));
    let stable = at("LOCALAPPDATA", "osu!").and_then(|d| std::fs::read_dir(d).ok()).into_iter().flatten();
    let stable = stable.flatten().map(|e| e.path()).filter(|p| {
        let name = p.file_name().unwrap_or_default().to_string_lossy();
        name.starts_with("osu!.") && name.ends_with(".cfg") && name != "osu!.cfg"
    });
    at("APPDATA", "osu/game.ini").into_iter().chain(stable).collect()
}

/// PCに入っている osu! の譜面の置き場所（stable の Songs と、lazer の files）。
pub fn osu_songs() -> Vec<PathBuf> {
    let at = |key: &str, rest: &str| std::env::var_os(key).map(|d| PathBuf::from(d).join(rest));
    let all = [at("LOCALAPPDATA", "osu!/Songs"), at("APPDATA", "osu/files")];
    all.into_iter().flatten().filter(|d| d.is_dir()).collect()
}
