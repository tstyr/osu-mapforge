//! オートプレイの動画を書き出す。描画と圧縮は danser-go と、それに付いてくる ffmpeg に任せる。

use std::collections::VecDeque;
use std::fs::{self, File};
use std::io::{self, Cursor, Read, Seek};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::mpsc::{RecvTimeoutError, Sender, channel};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use md5::{Digest, Md5};
use serde_json::{Value, json};

use crate::ai::setup::{Remote, download};
use crate::osufile::safe_name;
use crate::paths::home;

const DANSER: Remote = Remote {
    url: "https://github.com/Wieku/danser-go/releases/download/0.12.1/danser-0.12.1-win.zip",
    size: 34_491_404,
    sha256: "68b9529ac7a745283d59d26d7fa7178d8b7cccd50d070746791c397b7594da71",
};
const WORKS_HERE: bool = cfg!(all(windows, target_arch = "x86_64"));
const ONLY_WINDOWS: &str = "動画の書き出しは 64bit の Windows だけに対応しています";
/// 作業場所の中での、スキンのフォルダ名
const SKIN: &str = "skin";
const STOPPED: &str = "中止しました";
/// これだけ何も進まなければ、固まったとみなす
const QUIET: Duration = Duration::from_secs(180);

/// 圧縮のしかた。GPUの圧縮より遅いが、同じ画質で半分ほどの大きさになり、どのPCでも同じように動く。
/// 20秒の見本で、VMAF は約95（GPUの h264_nvenc で同じ画質にすると約1.4倍の大きさ）。
const ENCODER: &str = "libx264";
const QUALITY: &str = r#"{"RateControl":"crf","CRF":23,"Profile":"high","Preset":"medium","AdditionalOptions":"-tune animation -threads 6"}"#;

fn dir() -> PathBuf {
    let d = home().join("danser");
    std::path::absolute(&d).unwrap_or(d)
}

fn app() -> PathBuf {
    dir().join("app")
}

/// 動画の道具が入っているか。
pub fn ready() -> bool {
    let app = app();
    WORKS_HERE
        && fs::read_to_string(app.join("ready")).is_ok_and(|s| s == DANSER.sha256)
        && ["danser-cli.exe", "ffmpeg/ffmpeg.exe"].iter().all(|f| app.join(f).is_file())
}

/// 道具と作業場所は1つずつしかないので、使う間は鍵を取る（終了すれば自動で外れる）。
fn lock() -> Result<File> {
    let f = File::create(dir().join("lock"))?;
    ensure!(f.try_lock().is_ok(), "動画の道具は、ほかの mapforge が使っています");
    Ok(f)
}

/// 動画の道具を取得する。途中で止めても、続きから進む。
pub fn setup(stop: &AtomicBool, log: &dyn Fn(&str)) -> Result<()> {
    ensure!(WORKS_HERE, ONLY_WINDOWS);
    if ready() {
        log("動画の道具はもう使えます");
        return Ok(());
    }
    let dir = dir();
    fs::create_dir_all(&dir)?;
    let _lock = lock()?;
    let (zip, tmp) = (dir.join("danser.zip"), dir.join("app.tmp"));
    download(&DANSER, &zip, "動画の道具", stop, log)?;
    log("動画の道具を展開しています");
    clear(&tmp)?;
    unzip(File::open(&zip)?, &tmp, &|_| true).inspect_err(|_| {
        let _ = fs::remove_file(&zip); // 次は取り直す
    })?;
    fs::write(tmp.join("ready"), DANSER.sha256)?;
    clear(&app())?;
    patient(|| fs::rename(&tmp, app())).context("動画の道具を置けません")?;
    let _ = fs::remove_file(&zip);
    log("動画の準備ができました");
    Ok(())
}

/// .osz の中の難易度名。
/// danser は osu!standard しか描けない
pub const STD_ONLY: &str = "動画にできるのは osu!standard の譜面だけです";

pub fn versions(osz: &[u8]) -> Result<Vec<String>> {
    Ok(maps(osz)?.iter().filter_map(|m| version_of(m)).collect())
}

fn skins() -> PathBuf {
    home().join("skin")
}

fn skin_file() -> Option<PathBuf> {
    let all = fs::read_dir(skins()).ok()?.flatten().map(|e| e.path());
    all.into_iter().find(|p| p.extension().is_some_and(|e| e == "osk"))
}

/// 動画に使うスキンの名前。None なら danser に付いてくるもの。
pub fn skin_name() -> Option<String> {
    Some(skin_file()?.file_stem()?.to_string_lossy().into_owned())
}

/// 動画に使うスキン (.osk) を覚える。None なら元に戻す。
pub fn set_skin(new: Option<(&str, &[u8])>) -> Result<()> {
    if let Some((_, osk)) = new {
        check_skin(osk)?;
    }
    clear(&skins())?;
    if let Some((name, osk)) = new {
        fs::create_dir_all(skins())?;
        let name = name.strip_suffix(".osk").unwrap_or(name);
        fs::write(skins().join(format!("{}.osk", safe_name(name))), osk)?;
    }
    Ok(())
}

pub fn skin() -> Result<Option<Vec<u8>>> {
    skin_file().map(|f| fs::read(&f).context("スキンを読めません")).transpose()
}

/// スキン (.osk) からヒットサウンド1種を取り出す。kind は normal / whistle / finish / clap。
pub fn skin_sound(kind: &str) -> Result<Option<(&'static str, Vec<u8>)>> {
    if !matches!(kind, "normal" | "whistle" | "finish" | "clap") {
        return Ok(None);
    }
    let Some(path) = skin_file() else { return Ok(None) };
    let data = fs::read(&path).context("スキンを読めません")?;
    extract_skin_sound(&data, kind)
}

fn extract_skin_sound(osk: &[u8], kind: &str) -> Result<Option<(&'static str, Vec<u8>)>> {
    let mut z = zip::ZipArchive::new(Cursor::new(osk)).context("スキン (.osk) を開けません")?;
    let want: Vec<(String, &'static str)> = ["normal", "soft", "drum"]
        .into_iter()
        .flat_map(|set| {
            [("ogg", "audio/ogg"), ("wav", "audio/wav"), ("mp3", "audio/mpeg")]
                .into_iter()
                .map(move |(ext, mime)| (format!("{set}-hit{kind}.{ext}"), mime))
        })
        .collect();
    let names: Vec<String> = z.file_names().flatten().map(|n| n.into_owned()).collect();
    for (target, mime) in want {
        for name in &names {
            let base = name.rsplit(['/', '\\']).next().unwrap_or(name).to_ascii_lowercase();
            if base == target {
                let mut f = z.by_name(name)?;
                if f.size() <= 44 || f.size() > 5_000_000 {
                    continue;
                }
                let mut buf = Vec::with_capacity(f.size() as usize);
                f.read_to_end(&mut buf)?;
                return Ok(Some((mime, buf)));
            }
        }
    }
    Ok(None)
}

fn check_skin(osk: &[u8]) -> Result<()> {
    let z = zip::ZipArchive::new(Cursor::new(osk)).context("スキン (.osk) を開けません")?;
    let mut names = z.file_names().flatten().map(|n| n.to_lowercase());
    ensure!(
        names.any(|n| n.ends_with("skin.ini") || n.ends_with("hitcircle.png") || n.ends_with("cursor.png")),
        "スキン (.osk) ではないようです"
    );
    Ok(())
}

/// to に展開する。1段深いフォルダに入っているものは、引き上げる。
fn put_skin(osk: &[u8], to: &Path) -> Result<()> {
    check_skin(osk)?;
    let tmp = to.with_extension("tmp");
    // 使えない名前のものは、描画に要らないので飛ばす
    unzip(Cursor::new(osk), &tmp, &|n| safe_path(n).is_some())?;
    let inner = fs::read_dir(&tmp)?.flatten().map(|e| e.path()).find(|p| p.join("skin.ini").is_file());
    let from = inner.filter(|_| !tmp.join("skin.ini").is_file()).unwrap_or(tmp);
    Ok(patient(|| fs::rename(&from, to))?)
}

/// .osz の中の難易度 version をオートで遊ぶ動画 (720p, mp4) を out に書く。
/// skin は .osk の中身。None なら danser に付いてくるもの。
pub fn render(
    osz: &[u8],
    version: &str,
    skin: Option<&[u8]>,
    out: &Path,
    stop: &AtomicBool,
    log: &dyn Fn(&str),
) -> Result<()> {
    ensure!(WORKS_HERE, ONLY_WINDOWS);
    ensure!(ready(), "動画の道具がまだ入っていません");
    log("動画の準備をしています");
    let map = choose(maps(osz)?, version)?;
    let _lock = lock()?;
    let work = Work::new(dir().join("work"))?;
    let set = work.0.join("songs/map");
    unzip(Cursor::new(osz), &set, &|name| !is_map(name))?;
    // 元の名前は長すぎたり記号だらけだったりするので、使わない
    fs::write(set.join("map.osu"), &map)?;
    let md5 = format!("{:x}", Md5::digest(&map));
    let parsed = crate::osufile::parse(&String::from_utf8_lossy(&map));
    ensure!(parsed.mode == 0, STD_ONLY);
    let image = parsed.background;
    let bare = image.is_empty() || image.contains("..") || !set.join(image).is_file();

    if let Some(s) = skin {
        put_skin(s, &work.0.join("skins").join(SKIN))?;
    }
    let settings = settings(&work.0, bare, skin.is_some()).to_string();
    let video = shoot(&work.0, &md5, &settings, stop, log)?;
    ensure!(!stop.load(Relaxed), STOPPED);
    deliver(&video, out)
}

/// danser を1回動かす。
fn shoot(work: &Path, md5: &str, settings: &str, stop: &AtomicBool, log: &dyn Fn(&str)) -> Result<PathBuf> {
    let (mut opening, mut drawing, mut missing) = (false, false, false);
    let mut told = (None, Instant::now());
    let mut run = || -> Result<PathBuf> {
        let app = app();
        // 前の曲の記録が残っていると取り違えるので、毎回まっさらから
        for f in ["danser.db", "danser.db-journal", "danser.db-wal", "danser.db-shm"] {
            let _ = fs::remove_file(app.join(f));
        }
        fs::create_dir_all(app.join("settings"))?;
        fs::write(app.join("settings/mapforge.json"), settings)?;
        let video = work.join("out/video.mp4");
        let _ = fs::remove_file(&video);
        let mut cmd = Command::new(app.join("danser-cli.exe"));
        cmd.current_dir(&app).args(["-settings=mapforge", "-noupdatecheck", "-mods=AT", "-skip"]).args([
            "-preciseprogress",
            &format!("-md5={md5}"),
            "-out=video",
        ]);
        let ran = watch(cmd, QUIET, stop, &mut |line| {
            opening |= line.contains("Initializing SDL");
            drawing |= line.contains("OpenGL initialized!");
            missing |= line.contains("Beatmap not found");
            if line.contains("Finishing rendering") {
                log("動画をまとめています");
            }
            if let Some(p) = percent(line)
                && told.0 != Some(p)
                && (told.0.is_none() || told.1.elapsed() > Duration::from_millis(500))
            {
                told = (Some(p), Instant::now());
                log(&format!("動画を書き出し中 {p}%"));
            }
        })?;
        ensure!(!missing, "danser がこの譜面を読めませんでした");
        ensure!(ran.ok && video.is_file(), "動画を書き出せませんでした: {}", ran.why());
        let mut probe = Command::new(app.join("ffmpeg/ffprobe.exe"));
        probe.args(["-v", "error", "-show_entries", "stream=codec_type,duration", "-of", "csv=p=0"]);
        probe.arg(&video);
        let seen = watch(probe, Duration::from_secs(60), stop, &mut |_| {})?;
        ensure!(complete(&seen.tail), "書き出した動画が途中で切れています: {}", seen.why());
        Ok(video)
    };
    let made = run();
    made.map_err(|e| {
        if !opening || drawing || missing || stop.load(Relaxed) {
            e
        } else {
            e.context(
                "描画 (OpenGL) を始められませんでした。GPUのドライバーを更新するか、\
                 リモート接続やサービスではなく、PCの画面から起動してください",
            )
        }
    })
}

/// 書いていない項目は danser の初期値になる。
/// bare: 背景のない譜面。danser に付いてくる絵は作者名の表記が要るので、真っ黒にして見せない。
fn settings(work: &Path, bare: bool, skinned: bool) -> Value {
    let dim = if bare { json!({ "Intro": 1, "Normal": 1, "Breaks": 1 }) } else { json!({ "Normal": 0.8 }) };
    let at = |d: &str| work.join(d).to_string_lossy().into_owned();
    json!({
        // 初期値は osu! 本体のフォルダなので、必ず上書きする
        "General": {
            "OsuSongsDir": at("songs"),
            "OsuSkinsDir": at("skins"),
            "OsuReplaysDir": at("replays"),
            "DiscordPresenceOn": false,
        },
        "Skin": {
            "CurrentSkin": if skinned { SKIN } else { "default" },
            "UseColorsFromSkin": skinned,
            "Cursor": { "UseSkinCursor": skinned },
        },
        "Audio": { "GeneralVolume": 1, "MusicVolume": 1, "SampleVolume": 0.6 },
        // HideOthers がないと、ランキングを osu! のサーバーへ聞きに行く
        "Gameplay": { "ScoreBoard": { "Show": false, "HideOthers": true } },
        "Playfield": {
            "LeadInTime": 2,
            "LeadInHold": 0.5,
            "FadeOutTime": 3,
            "SeizureWarning": { "Enabled": false },
            "Logo": { "Enabled": false },
            "Background": { "Dim": dim },
        },
        "CursorDance": { "Movers": [{ "Mover": "linear" }] },
        "Recording": {
            "FrameWidth": 1280,
            "FrameHeight": 720,
            "FPS": 60,
            "Encoder": ENCODER,
            ENCODER: serde_json::from_str::<Value>(QUALITY).expect("決まった文字列"),
            "OutputDir": at("out"),
            "Container": "mp4",
        },
    })
}

/// `… Progress: 42%, Speed: …` の 42
fn percent(line: &str) -> Option<u32> {
    line.split_once("Progress: ")?.1.split_once('%')?.0.parse().ok()
}

/// ffprobe の答えに映像と音があり、長さがそろっているか。
fn complete(lines: &VecDeque<String>) -> bool {
    let len = |kind: &str| {
        lines.iter().find_map(|l| l.strip_prefix(kind)?.strip_prefix(',')?.trim().parse::<f64>().ok())
    };
    matches!((len("video"), len("audio")), (Some(v), Some(a)) if v > 0.5 && (v - a).abs() < 2.0)
}

/// できた動画を置く。書きかけが out の名前で見えることはない。
fn deliver(video: &Path, out: &Path) -> Result<()> {
    if let Some(d) = out.parent() {
        fs::create_dir_all(d)?;
    }
    if fs::rename(video, out).is_ok() {
        return Ok(());
    }
    // 別のドライブへは rename できない
    let tmp = out.with_extension("mp4.part");
    let put = fs::copy(video, &tmp).and_then(|_| fs::rename(&tmp, out));
    put.inspect_err(|_| {
        let _ = fs::remove_file(&tmp);
    })
    .with_context(|| format!("{} に書けません（動画を開いていたら閉じてください）", out.display()))
}

// ---- .osz ---------------------------------------------------------------

fn is_map(name: &str) -> bool {
    name.to_lowercase().ends_with(".osu")
}

fn maps(osz: &[u8]) -> Result<Vec<Vec<u8>>> {
    const MAX: u64 = 10 << 20;
    let mut z = zip::ZipArchive::new(Cursor::new(osz)).context(".osz を開けません")?;
    let mut out = vec![];
    for i in 0..z.len() {
        let f = z.by_index(i)?;
        if is_map(&f.name()?) {
            let mut raw = vec![];
            f.take(MAX).read_to_end(&mut raw)?;
            out.push(raw);
        }
    }
    Ok(out)
}

fn version_of(map: &[u8]) -> Option<String> {
    let text = String::from_utf8_lossy(map);
    text.lines().find_map(|l| l.trim_start().strip_prefix("Version:")).map(|v| v.trim().to_string())
}

fn choose(maps: Vec<Vec<u8>>, version: &str) -> Result<Vec<u8>> {
    let want = version.replace(['\r', '\n'], " ");
    let all: Vec<String> = maps.iter().filter_map(|m| version_of(m)).collect();
    maps.into_iter()
        .find(|m| version_of(m).is_some_and(|v| v == want.trim()))
        .with_context(|| format!("難易度「{version}」がありません（あるのは {}）", all.join(" / ")))
}

/// zip の中の名前を、フォルダの外へ出ない相対パスにする。
fn safe_path(name: &str) -> Option<PathBuf> {
    let bad = |c: char| c < ' ' || r#"<>:"|?*"#.contains(c);
    let parts: Vec<&str> = name.split(['/', '\\']).collect();
    // 「..」も、Windows が黙って削る末尾の点や空白も、ここで断る
    let ok = |p: &&str| !p.is_empty() && !p.contains(bad) && !p.ends_with(['.', ' ']);
    parts.iter().all(ok).then(|| parts.iter().collect())
}

fn unzip(src: impl Read + Seek, to: &Path, want: &dyn Fn(&str) -> bool) -> Result<()> {
    const MAX: u64 = 1 << 30;
    let mut left = MAX;
    let mut z = zip::ZipArchive::new(src)?;
    for i in 0..z.len() {
        let f = z.by_index(i)?;
        let name = f.name()?.to_string();
        if f.is_dir() || !want(&name) {
            continue;
        }
        let path = safe_path(&name).with_context(|| format!("zip の中に使えない名前があります: {name}"))?;
        let path = to.join(path);
        fs::create_dir_all(path.parent().unwrap_or(to))?;
        left -= io::copy(&mut f.take(left), &mut File::create(&path)?)?;
        ensure!(left > 0, "zip の中身が大きすぎます");
    }
    Ok(())
}

// ---- 後始末 -------------------------------------------------------------

/// 作業場所。使い終わったら（途中で失敗しても）消える。
struct Work(PathBuf);

impl Work {
    fn new(dir: PathBuf) -> Result<Self> {
        clear(&dir)?;
        let w = Self(dir);
        for d in ["songs/map", "skins", "replays", "out"] {
            fs::create_dir_all(w.0.join(d))?;
        }
        Ok(w)
    }
}

impl Drop for Work {
    fn drop(&mut self) {
        let _ = clear(&self.0);
    }
}

fn clear(dir: &Path) -> Result<()> {
    patient(|| match fs::remove_dir_all(dir) {
        Err(e) if e.kind() != io::ErrorKind::NotFound => Err(e),
        _ => Ok(()),
    })
    .with_context(|| format!("{} を消せません", dir.display()))
}

/// 終了直後のプロセスやウイルス対策ソフトが、少しの間ファイルを離さないことがある。
fn patient(mut f: impl FnMut() -> io::Result<()>) -> io::Result<()> {
    for _ in 0..50 {
        if f().is_ok() {
            return Ok(());
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    f()
}

// ---- 子プロセス -----------------------------------------------------------

struct Ran {
    ok: bool,
    tail: VecDeque<String>,
}

impl Ran {
    fn why(&self) -> String {
        reason(&self.tail)
    }
}

/// danser の出力から、失敗の理由になりそうな所だけを抜き出す。
fn reason(tail: &VecDeque<String>) -> String {
    // 行頭の「2027/01/01 11:38:50 」を除く
    let bare = |l: &str| match l.split_at_checked(20) {
        Some((d, rest)) if d.as_bytes()[4] == b'/' && d.ends_with(' ') => rest.to_string(),
        _ => l.to_string(),
    };
    let lines: Vec<String> = tail.iter().filter(|l| percent(l).is_none()).map(|l| bare(l)).collect();
    let (from, note) = match lines.iter().position(|l| l.starts_with("panic:")) {
        // 直前に ffmpeg の言い分があれば、それも
        Some(i) => (i - lines[..i].iter().rev().take(4).filter(|l| l.starts_with('[')).count(), ""),
        None => (lines.len().saturating_sub(5), "（理由は不明）"),
    };
    let text = lines[from..].join(" / ");
    if text.is_empty() { note.into() } else { text.chars().take(800).collect() }
}

/// 窓を出さずに動かし、終わるのを待つ。stop が立つか quiet の間なにも進まなければ、孫まで止める。
fn watch(mut cmd: Command, quiet: Duration, stop: &AtomicBool, each: &mut dyn FnMut(&str)) -> Result<Ran> {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const NO_WINDOW: u32 = 0x0800_0000;
        // 優先度は下げない。PCが忙しいと順番がまったく回ってこず、何分も止まってしまう
        cmd.creation_flags(NO_WINDOW);
    }
    let job = job::Job::new()?;
    let name = cmd.get_program().to_string_lossy().into_owned();
    let mut child =
        cmd.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().with_context(
            || format!("{name} を起動できません（ウイルス対策ソフトが止めているかもしれません）"),
        )?;
    let held = job.hold(&child);
    let (tx, rx) = channel();
    pump(child.stdout.take(), tx.clone());
    pump(child.stderr.take(), tx);

    let (mut tail, mut frame, mut panicked) = (VecDeque::new(), String::new(), false);
    let (mut moved, mut ended) = (Instant::now(), None);
    let run = || -> Result<bool> {
        held?;
        loop {
            ensure!(!stop.load(Relaxed), STOPPED);
            match rx.recv_timeout(Duration::from_millis(100)) {
                // ffmpeg は、何も届かなくても同じ枚数を言い続ける
                Ok(l) if l.starts_with("frame=") => {
                    let n = l[6..].split_whitespace().next().unwrap_or("").to_string();
                    if n != frame {
                        (frame, moved) = (n, Instant::now());
                    }
                }
                Ok(l) => {
                    moved = Instant::now();
                    each(&l);
                    // panic の後ろは長い呼び出し履歴だけ
                    if !panicked {
                        panicked = l.contains(" panic: ");
                        tail.push_back(l);
                        if tail.len() > 40 {
                            tail.pop_front();
                        }
                    }
                }
                Err(RecvTimeoutError::Timeout) => {}
                // 子も孫も出力を閉じた
                Err(RecvTimeoutError::Disconnected) => {
                    if let Some(s) = child.try_wait()? {
                        return Ok(s.success());
                    }
                    std::thread::sleep(Duration::from_millis(50));
                }
            }
            match &ended {
                None => ended = child.try_wait()?.map(|s| (s, Instant::now())),
                // 本体が終わったのに孫が残っている
                Some((s, at)) if at.elapsed() > Duration::from_secs(5) => return Ok(s.success()),
                _ => {}
            }
            if moved.elapsed() > quiet {
                bail!("{}秒のあいだ進まないので、止めました: {}", quiet.as_secs(), reason(&tail));
            }
        }
    };
    let ok = run();
    if ok.is_err() {
        job.kill(&mut child);
        let _ = child.wait();
        // 孫が終わると出力が閉じる
        let until = Instant::now() + Duration::from_secs(5);
        while Instant::now() < until
            && !matches!(rx.recv_timeout(Duration::from_millis(100)), Err(RecvTimeoutError::Disconnected))
        {
        }
    }
    Ok(Ran { ok: ok?, tail })
}

/// 出力を1行ずつ送る。ffmpeg の進み具合は \r 区切りで来る。
fn pump(from: Option<impl Read + Send + 'static>, to: Sender<String>) {
    let Some(mut from) = from else { return };
    std::thread::spawn(move || {
        let (mut buf, mut line) = ([0; 4096], vec![]);
        let say = |line: &mut Vec<u8>| {
            let s = String::from_utf8_lossy(line).trim_end().to_string();
            line.clear();
            s.is_empty() || to.send(s).is_ok()
        };
        while let Ok(n @ 1..) = from.read(&mut buf) {
            for b in &buf[..n] {
                if !matches!(b, b'\r' | b'\n') {
                    line.push(*b);
                } else if !say(&mut line) {
                    return;
                }
            }
        }
        say(&mut line);
    });
}

/// 子と孫をまとめて止める仕組み。こちらが強制終了されても、Windows が道連れにする。
#[cfg(windows)]
mod job {
    use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};

    use windows::Win32::Foundation::HANDLE;
    use windows::Win32::System::JobObjects::*;
    use windows::core::PCWSTR;

    use super::{Child, Result};

    pub struct Job(OwnedHandle);

    impl Job {
        pub fn new() -> Result<Self> {
            let mut limit = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
            limit.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            // SAFETY: 作ったばかりのハンドルで、limit は型どおりの大きさを渡している
            unsafe {
                let h = CreateJobObjectW(None, PCWSTR::null())?;
                let job = Self(OwnedHandle::from_raw_handle(h.0 as _));
                SetInformationJobObject(
                    h,
                    JobObjectExtendedLimitInformation,
                    &raw const limit as _,
                    size_of_val(&limit) as u32,
                )?;
                Ok(job)
            }
        }

        fn raw(&self) -> HANDLE {
            HANDLE(self.0.as_raw_handle() as _)
        }

        pub fn hold(&self, child: &Child) -> Result<()> {
            // SAFETY: どちらのハンドルも生きている
            unsafe { AssignProcessToJobObject(self.raw(), HANDLE(child.as_raw_handle() as _))? };
            Ok(())
        }

        pub fn kill(&self, child: &mut Child) {
            // SAFETY: ハンドルは生きている
            let _ = unsafe { TerminateJobObject(self.raw(), 1) };
            let _ = child.kill(); // job に入れ損ねたとき
        }
    }
}

#[cfg(not(windows))]
mod job {
    use super::{Child, Result};

    pub struct Job;

    impl Job {
        pub fn new() -> Result<Self> {
            Ok(Self)
        }

        pub fn hold(&self, _: &Child) -> Result<()> {
            Ok(())
        }

        pub fn kill(&self, child: &mut Child) {
            let _ = child.kill();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fresh(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("mapforge-video-{name}-{}", std::process::id()));
        clear(&d).unwrap();
        fs::create_dir_all(&d).unwrap();
        d
    }

    fn zip_of(files: &[(&str, &str)]) -> Vec<u8> {
        use std::io::Write;
        let mut z = zip::ZipWriter::new(Cursor::new(vec![]));
        for (name, body) in files {
            z.start_file(*name, zip::write::SimpleFileOptions::default()).unwrap();
            z.write_all(body.as_bytes()).unwrap();
        }
        z.finish().unwrap().into_inner()
    }

    #[test]
    fn picks_the_asked_difficulty() {
        let osz = zip_of(&[
            ("a.osu", "[Metadata]\r\nTitle:x\r\nVersion:AI Hard\r\n"),
            ("audio.ogg", "Version:音"),
            ("b.OSU", "[Metadata]\nVersion: 夜: \"3\" \n"),
        ]);
        assert_eq!(versions(&osz).unwrap(), ["AI Hard", "夜: \"3\""]);
        let got = choose(maps(&osz).unwrap(), "夜: \"3\"").unwrap();
        assert!(String::from_utf8(got).unwrap().contains("夜"));
        let e = choose(maps(&osz).unwrap(), "Hard").unwrap_err().to_string();
        assert!(e.contains("「Hard」がありません") && e.contains("AI Hard / 夜"), "{e}");
        assert!(versions(b"not a zip").is_err());
    }

    #[test]
    fn settings_stay_inside_the_work_folder() {
        let work = Path::new("作業 場所");
        let v = settings(work, false, true);
        for d in ["OsuSongsDir", "OsuSkinsDir", "OsuReplaysDir"] {
            assert!(v["General"][d].as_str().unwrap().starts_with("作業 場所"), "{d}");
        }
        assert!(v["Recording"]["OutputDir"].as_str().unwrap().starts_with("作業 場所"));
        assert_eq!(v["Recording"]["Encoder"], ENCODER);
        assert_eq!(v["Recording"][ENCODER]["RateControl"], "crf");
        assert_eq!(v["Skin"]["CurrentSkin"], SKIN);
        let dim = |bare| settings(work, bare, false)["Playfield"]["Background"]["Dim"].clone();
        assert!(dim(true)["Intro"] == 1 && dim(false)["Normal"] == 0.8);
    }

    #[test]
    fn skins_are_unpacked_flat() {
        let dir = fresh("skin");
        for (i, top) in ["", "My Skin/"].iter().enumerate() {
            let (ini, font) = (format!("{top}skin.ini"), format!("{top}Numbers/a-0.png"));
            let osk = zip_of(&[(&ini, "x"), (&font, "y"), ("../evil.png", "z"), ("bad .", "z")]);
            let to = dir.join(format!("s{i}"));
            put_skin(&osk, &to).unwrap();
            assert!(to.join("skin.ini").is_file() && to.join("Numbers/a-0.png").is_file());
        }
        assert!(!dir.join("evil.png").exists());
        assert!(check_skin(&zip_of(&[("a.osu", "x")])).is_err() && check_skin(b"x").is_err());
        clear(&dir).unwrap();
    }

    #[test]
    fn reads_the_progress() {
        assert_eq!(percent("2027/01/01 11:33:49 Progress: 42%, Speed: 1.66x, ETA: 20s"), Some(42));
        assert_eq!(percent("frame= 2122 fps=497 q=17.0 bitrate=5030.3kbits/s"), None);
        assert_eq!(percent("Progress: ?%"), None);
    }

    #[test]
    fn notices_a_broken_video() {
        let ok = |s: &str| complete(&s.lines().map(String::from).collect());
        assert!(ok("video,35.366667\naudio,35.356000"));
        assert!(!ok("video,12.0\naudio,35.356000"));
        assert!(!ok("video,35.366667"));
        assert!(!ok("video,N/A\naudio,1.0"));
        assert!(!ok(""));
    }

    #[test]
    fn explains_a_failure() {
        let why = |s: &[&str]| reason(&s.iter().map(|s| s.to_string()).collect());
        let got = why(&[
            "2027/01/01 11:38:50 Starting encoding!",
            "[h264_amf @ 00] DLL amfrt64.dll failed to open",
            "2027/01/01 11:38:50 Progress: 1%, Speed: 8.64x, ETA: 4s",
            "2027/01/01 11:38:50 panic: ffmpeg finished abruptly!",
        ]);
        assert!(got.contains("amfrt64.dll") && got.ends_with("panic: ffmpeg finished abruptly!"), "{got}");
        assert!(!got.contains("Starting"), "{got}");
        assert_eq!(
            why(&["日本語だけの行が、時刻なしで来ても壊れない"]),
            "日本語だけの行が、時刻なしで来ても壊れない"
        );
        assert_eq!(why(&[]), "（理由は不明）");
    }

    #[test]
    fn a_zip_cannot_write_outside() {
        for bad in ["../x", "a/../../x", "/x", "\\x", "C:/x", "C:x", "a/..\\x", "x:stream", "x.", "a//b", ""]
        {
            assert!(safe_path(bad).is_none(), "{bad}");
        }
        assert_eq!(safe_path("sb/夜 空.png"), Some(Path::new("sb").join("夜 空.png")));

        let dir = fresh("zip");
        let good = zip_of(&[("sub/audio.ogg", "x"), ("m.osu", "y")]);
        unzip(Cursor::new(good), &dir, &|n| !is_map(n)).unwrap();
        assert!(dir.join("sub/audio.ogg").is_file() && !dir.join("m.osu").exists());
        assert!(unzip(Cursor::new(zip_of(&[("../evil.txt", "x")])), &dir, &|_| true).is_err());
        assert!(!dir.with_file_name("evil.txt").exists());
        clear(&dir).unwrap();
    }

    #[test]
    fn delivers_over_an_old_video() {
        let dir = fresh("deliver");
        let (made, out) = (dir.join("made"), dir.join("新しい フォルダ/a.mp4"));
        for body in ["1", "2"] {
            fs::write(&made, body).unwrap();
            deliver(&made, &out).unwrap();
            assert_eq!(fs::read_to_string(&out).unwrap(), body);
        }
        clear(&dir).unwrap();
    }

    /// 道具を入れた環境で、MAPFORGE_VIDEO に .osz を渡したときだけ: 途中でやめるとすぐ戻り、何も残らない。
    #[test]
    fn a_real_render_can_be_stopped() {
        let Some(osz) = std::env::var_os("MAPFORGE_VIDEO") else {
            return;
        };
        let osz = fs::read(osz).unwrap();
        let version = versions(&osz).unwrap().remove(0);
        let (dir, stop) = (fresh("real"), AtomicBool::new(false));
        let at = std::cell::Cell::new(None);
        let e = render(&osz, &version, None, &dir.join("x.mp4"), &stop, &|s| {
            if at.get().is_none() && s.ends_with('%') && !s.ends_with(" 0%") {
                at.set(Some(Instant::now()));
                stop.store(true, Relaxed);
            }
        });
        let took = at.get().expect("描画が始まらない").elapsed();
        assert_eq!(e.unwrap_err().to_string(), STOPPED);
        assert!(took < Duration::from_secs(3), "{took:?}");
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 0);
        assert!(!super::dir().join("work").exists());
        println!("{took:?} で止まりました");
        clear(&dir).unwrap();
    }

    #[cfg(windows)]
    fn cmd(script: &str) -> Command {
        use std::os::windows::process::CommandExt;
        let mut c = Command::new("cmd");
        c.raw_arg(format!("/d /c {script}"));
        c
    }

    /// 孫 (ping) が dir の beat に書き続ける。止まったかどうかは、そのファイルを消せるかで分かる。
    #[cfg(windows)]
    fn with_grandchild(dir: &Path) -> Command {
        let mut c = cmd("echo Progress: 5%& ping -n 60 127.0.0.1 > beat");
        c.current_dir(dir);
        c
    }

    #[cfg(windows)]
    #[test]
    fn stopping_takes_the_grandchildren_too() {
        let (dir, stop) = (fresh("stop"), AtomicBool::new(false));
        let t = Instant::now();
        let e = watch(with_grandchild(&dir), QUIET, &stop, &mut |l| {
            assert_eq!(percent(l), Some(5));
            std::thread::sleep(Duration::from_millis(500)); // 孫が動き出すのを待つ
            assert!(fs::remove_file(dir.join("beat")).is_err(), "孫が動いていない");
            stop.store(true, Relaxed);
        });
        assert_eq!(e.err().unwrap().to_string(), STOPPED);
        assert!(t.elapsed() < Duration::from_secs(5), "{:?}", t.elapsed());
        patient(|| fs::remove_file(dir.join("beat"))).unwrap();
        clear(&dir).unwrap();
    }

    #[cfg(windows)]
    #[test]
    fn a_silent_child_is_given_up() {
        let (dir, stop) = (fresh("quiet"), AtomicBool::new(false));
        let t = Instant::now();
        let e = watch(with_grandchild(&dir), Duration::from_secs(1), &stop, &mut |_| {});
        let e = e.err().unwrap().to_string();
        assert!(e.contains("進まない"), "{e}");
        assert!(t.elapsed() < Duration::from_secs(6), "{:?}", t.elapsed());
        clear(&dir).unwrap();
    }

    #[cfg(windows)]
    #[test]
    fn hears_both_outputs_and_the_exit_code() {
        let (stop, mut heard) = (AtomicBool::new(false), vec![]);
        let script = "echo one& echo two 1>&2& exit 3";
        let r = watch(cmd(script), QUIET, &stop, &mut |l| heard.push(l.to_string())).unwrap();
        heard.sort();
        assert!(!r.ok);
        assert_eq!(heard, ["one", "two"]);
    }

    #[test]
    fn reads_hitsounds_from_skin() {
        use std::io::Write;
        let mut buf = vec![];
        {
            let mut z = zip::ZipWriter::new(Cursor::new(&mut buf));
            let opt = zip::write::SimpleFileOptions::default();
            z.start_file("skin.ini", opt).unwrap();
            z.write_all(b"[General]").unwrap();
            // 44バイト以下の空 wav は飛ばし、次の ogg を選ぶ
            z.start_file("normal-hitclap.wav", opt).unwrap();
            z.write_all(&[0u8; 44]).unwrap();
            z.start_file("Sub/soft-hitclap.ogg", opt).unwrap();
            z.write_all(&[1u8; 128]).unwrap();
            z.finish().unwrap();
        }
        let (mime, got) = extract_skin_sound(&buf, "clap").unwrap().unwrap();
        assert_eq!(mime, "audio/ogg");
        assert_eq!(got.len(), 128);
        assert!(extract_skin_sound(&buf, "unknown").unwrap().is_none());
        assert!(extract_skin_sound(&buf, "finish").unwrap().is_none());
    }
}
