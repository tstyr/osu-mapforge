//! 読み込んだ曲と作った譜面を、手元に残す。1曲につき1フォルダ（元の音声、背景、song.json）。

use std::fs::{self, File};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, SystemTime};

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::analysis::Tempo;
use crate::generate::{Hints, Made, Options};
use crate::osufile::{Mode, safe_name};
use crate::paths;
use crate::project::Project;

/// 3: osu! 以外の譜面がある。前の版では読めないので、そのときだけ上げる
const VERSION: u32 = 3;
/// 譜面を作らなかった曲は、新しいものだけ残す
const KEEP_EMPTY: usize = 5;
const INDEX: &str = "song.json";

/// 作った譜面と、そのときの設定。
#[derive(Clone, Serialize, Deserialize)]
pub struct Entry {
    pub id: u32,
    pub made: Made,
    /// 手本の中身は持たず、名前だけを覚える
    pub opt: Options,
    pub style: String,
}

#[derive(Serialize, Deserialize)]
struct Saved<M> {
    version: u32,
    title: String,
    artist: String,
    title_ascii: String,
    artist_ascii: String,
    tempo: Tempo,
    div: usize,
    start: f64,
    end: f64,
    kiai: Vec<(f64, f64)>,
    background: Option<String>,
    maps: M,
}

fn root() -> PathBuf {
    paths::home().join("songs")
}

/// 曲の中身から決まる番号。同じ曲を入れ直すと、前の続きになる。
pub fn id_of(audio: &[u8]) -> String {
    Sha256::digest(audio)[..16].iter().map(|b| format!("{b:02x}")).collect()
}

/// id は URL からも来るので、フォルダの外を指せないようにする。
fn dir(id: &str) -> Result<PathBuf> {
    ensure!(
        id.len() == 32 && id.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)),
        "曲の番号が正しくありません"
    );
    Ok(root().join(id))
}

pub fn has(id: &str) -> bool {
    dir(id).is_ok_and(|d| d.join(INDEX).is_file())
}

/// 途中で止まっても、前の内容が壊れないように書く。
fn write(to: &Path, body: &[u8]) -> Result<()> {
    let tmp = to.with_extension("tmp");
    let mut f = File::create(&tmp)?;
    f.write_all(body)?;
    f.sync_all()?;
    drop(f);
    Ok(fs::rename(&tmp, to)?)
}

/// 元の音声ファイル
pub fn source_of(id: &str) -> Result<PathBuf> {
    source(&dir(id)?)
}

fn source(d: &Path) -> Result<PathBuf> {
    let all = fs::read_dir(d)?.flatten().map(|e| e.path());
    let mut all = all.filter(|p| p.file_stem().is_some_and(|s| s == "source"));
    all.next().context("元の音声がありません")
}

/// 新しい曲を解析して残す。name は元のファイル名。
pub fn create(id: &str, name: &str, audio: &[u8]) -> Result<Project> {
    let d = dir(id)?;
    let _ = fs::remove_dir_all(&d); // 前に途中で止まった残り
    fs::create_dir_all(&d).context("曲の保存先を作れませんでした")?;
    let run = || -> Result<Project> {
        let name = Path::new(name);
        let ext: String =
            name.extension().map_or(String::new(), |e| e.to_string_lossy().chars().take(8).collect());
        let src = d.join("source").with_extension(safe_name(&ext));
        fs::write(&src, audio).context("曲を保存できませんでした")?;
        let mut p = Project::open(&src, Hints::default())?;
        if p.song.title == "source" {
            p.song.title = name.file_stem().map_or("Untitled".into(), |s| s.to_string_lossy().into_owned());
            p.song.title_ascii = crate::roman::romanize(&p.song.title);
        }
        set_background(id, &p)?;
        save(id, &p, &[])?;
        Ok(p)
    };
    run().inspect_err(|_| {
        let _ = fs::remove_dir_all(&d);
    })
}

pub fn save(id: &str, p: &Project, maps: &[Entry]) -> Result<()> {
    let s = &p.song;
    let all = Saved {
        version: if maps.iter().any(|m| m.opt.mode != Mode::Std) { VERSION } else { 1 },
        title: s.title.clone(),
        artist: s.artist.clone(),
        title_ascii: s.title_ascii.clone(),
        artist_ascii: s.artist_ascii.clone(),
        tempo: s.tempo.clone(),
        div: s.div,
        start: s.start,
        end: s.end,
        kiai: s.kiai.clone(),
        background: p.background.as_ref().map(|b| b.0.clone()),
        maps,
    };
    write(&dir(id)?.join(INDEX), &serde_json::to_vec(&all)?)
        .context("作ったものを保存できませんでした。ディスクの空きを確かめてください")
}

/// いまの背景画像をファイルに残す。古いものは消す。
pub fn set_background(id: &str, p: &Project) -> Result<()> {
    let d = dir(id)?;
    for f in fs::read_dir(&d)?.flatten().map(|e| e.path()) {
        if f.file_stem().is_some_and(|s| s == "background") {
            let _ = fs::remove_file(f);
        }
    }
    if let Some(b) = &p.background {
        write(&d.join(safe_name(&b.0)), &b.1).context("背景画像を保存できませんでした")?;
    }
    Ok(())
}

/// v0.4.0 までは、遊び方を mania の鍵数だけで表していた。今の書き方に直す。
fn name_modes(saved: &mut Value) {
    let maps = saved.get_mut("maps").and_then(Value::as_array_mut).into_iter().flatten();
    for opt in maps.filter_map(|m| m.get_mut("opt")?.as_object_mut()) {
        if let Some(k) = opt.get("keys").and_then(Value::as_u64) {
            opt.insert("mode".into(), format!("{k}k").into());
        }
    }
}

pub fn load(id: &str) -> Result<(Project, Vec<Entry>)> {
    let d = dir(id)?;
    let raw = fs::read(d.join(INDEX))?;
    // 新しい版の中身は読めないかもしれないので、版だけを先に見る
    let mut old = serde_json::from_slice::<Value>(&raw).unwrap_or_default();
    let version = old["version"].as_u64();
    ensure!(
        version.is_none_or(|v| v <= VERSION as u64),
        "この曲は新しい版の mapforge で作ったものです。mapforge を更新してください"
    );
    name_modes(&mut old);
    let s: Saved<Vec<Entry>> = serde_json::from_value(old)
        .context("前に保存した内容を読めませんでした。「前の続き」の × で消すと、作り直せます")?;
    let mut maps = s.maps;
    for m in &mut maps {
        // v0.3.0 までは、難易度名とタグに作り方を入れていた
        let b = &mut m.made.beatmap;
        b.version = b.version.strip_prefix("AI ").unwrap_or(&b.version).into();
        b.tags.clear();
    }
    let mut p = Project::open(&source(&d)?, Hints::default())?;
    let song = &mut p.song;
    (song.title, song.artist) = (s.title, s.artist);
    (song.title_ascii, song.artist_ascii) = (s.title_ascii, s.artist_ascii);
    (song.tempo, song.div, song.start, song.end, song.kiai) = (s.tempo, s.div, s.start, s.end, s.kiai);
    p.background = s.background.and_then(|n| {
        let body = fs::read(d.join(safe_name(&n))).ok()?;
        Some(Arc::new((n, body)))
    });
    Ok((p, maps))
}

#[derive(Deserialize)]
struct Brief {
    made: BriefMade,
}

#[derive(Deserialize)]
struct BriefMade {
    stars: f64,
}

type Found = (SystemTime, String, Option<Saved<Vec<Brief>>>);

/// 残してある曲。最近さわった順。
fn all() -> Vec<Found> {
    let mut v: Vec<_> = fs::read_dir(root())
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            let id = e.file_name().to_str()?.to_string();
            let index = dir(&id).ok()?.join(INDEX);
            let time = fs::metadata(&index).or_else(|_| e.metadata()).ok()?.modified().ok()?;
            let saved = fs::read(index).ok().and_then(|b| serde_json::from_slice(&b).ok());
            Some((time, id, saved))
        })
        .collect();
    v.sort_by_key(|a| std::cmp::Reverse(a.0));
    v
}

pub fn list() -> Vec<Value> {
    let brief = |(_, id, s): Found| {
        // 読めないものも、消せるように見せる
        let Some(s) = s else {
            return has(&id).then(|| json!({ "id": id, "title": "読めない曲", "artist": "保存した内容が壊れています", "stars": [] }));
        };
        let stars: Vec<f64> = s.maps.iter().map(|m| m.made.stars).collect();
        Some(json!({ "id": id, "title": s.title, "artist": s.artist, "stars": stars }))
    };
    all().into_iter().filter_map(brief).collect()
}

pub fn remove(id: &str) -> Result<()> {
    Ok(fs::remove_dir_all(dir(id)?)?)
}

/// 譜面のない古い曲と、読み込みの途中で止まった残りを片付ける。
pub fn tidy() {
    let mut empty = 0;
    for (time, id, saved) in all() {
        let old = match saved {
            Some(s) if s.maps.is_empty() => {
                empty += 1;
                empty > KEEP_EMPTY
            }
            Some(_) => false,
            // 読めない song.json は、新しい版のものかもしれないので消さない
            None => !has(&id) && time.elapsed().is_ok_and(|t| t > Duration::from_secs(86400)),
        };
        if old {
            let _ = remove(&id);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generate::Engine;
    use crate::osufile::{Beatmap, HitObject, TimingPoint};

    #[test]
    fn ids_stay_inside_the_folder() {
        assert!(dir(&id_of(b"x")).is_ok());
        for bad in
            ["", "..", "../../x", "ABCDEF0123456789ABCDEF0123456789", "0123456789abcdef0123456789abcde/"]
        {
            assert!(dir(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn entries_come_back_exactly() {
        let mut bm = Beatmap { version: "難しい".into(), ..Default::default() };
        bm.timing.push(TimingPoint::red(1234.0, 60000.0 / 206.123, 4));
        let mut o = HitObject::circle(1234, 100, 200);
        (o.length, o.edge_samples) = (0.1 + 0.2, vec![(1, 2)]);
        bm.objects.push(o);
        let made =
            Made { beatmap: bm, stars: 4.1 / 3.0, target: 4.7, issues: vec![], borrowed: 0.3, ask: 5.1 };
        let opt = Options { engine: Engine::Ai, seed: (1 << 40) - 1, ..Default::default() };
        let old = Entry { id: 7, made, opt, style: "default".into() };
        let new: Entry = serde_json::from_slice(&serde_json::to_vec(&old).unwrap()).unwrap();
        assert!(new.made.beatmap == old.made.beatmap);
        assert_eq!((new.made.stars, new.made.ask), (old.made.stars, old.made.ask));
        assert_eq!((new.opt.seed, new.opt.engine, &*new.style), (old.opt.seed, Engine::Ai, "default"));
    }

    #[test]
    fn old_mania_maps_keep_their_keys() {
        let opt = |keys| json!({ "opt": { "engine": "Rule", "seed": 5, "keys": keys } });
        let mut v = json!({ "maps": [opt(Some(7)), opt(None), 3] });
        name_modes(&mut v);
        let mode = |i: usize| serde_json::from_value::<Options>(v["maps"][i]["opt"].clone()).unwrap().mode;
        assert_eq!((mode(0), mode(1)), (Mode::Mania(7), Mode::Std));
        name_modes(&mut Value::Null); // 壊れた保存
    }
}
