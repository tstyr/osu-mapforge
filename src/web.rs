//! ブラウザの画面。自分のPCの中だけで動く (127.0.0.1)。

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::mpsc::{RecvTimeoutError, Sender, channel};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, SystemTime};

use anyhow::{Context, Result, anyhow, ensure};
use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, Multipart, Path as Url, Request, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use rayon::prelude::*;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::ai::{self, Device};
use crate::check;
use crate::generate::{Engine, Hints, Made, Options};
use crate::osufile::{Kind, curve_path, safe_name};
use crate::paths;
use crate::project::{Maker, Project};
use crate::style::{self, Style};

const MAX_UPLOAD: usize = 300 << 20;
/// 手本づくりで一度に読む譜面の上限
pub const MAX_LEARN: usize = 600;
/// 開いたままにしておく曲の数
const KEEP: usize = 6;
/// これだけ使われなければ、AIモデルを片付けて GPU を空ける
const IDLE: Duration = Duration::from_secs(120);

struct Session {
    id: String,
    project: RwLock<Project>,
    /// 作った譜面と、そのときの設定
    maps: Mutex<Vec<(Made, Options)>>,
}

struct Progress {
    text: String,
    result: Option<Result<Value>>,
}

type Work = Box<dyn FnOnce(&mut Maker, &dyn Fn(&str)) -> Result<Value> + Send>;

struct App {
    sessions: Mutex<VecDeque<Arc<Session>>>,
    jobs: Arc<Mutex<HashMap<String, Progress>>>,
    queue: Sender<(String, Work)>,
    stop: Arc<AtomicBool>,
    device: Device,
}

type Shared = State<Arc<App>>;

/// 利用者に見せるエラー。
struct Fail(StatusCode, String);

impl IntoResponse for Fail {
    fn into_response(self) -> Response {
        (self.0, Json(json!({ "error": self.1 }))).into_response()
    }
}

impl From<anyhow::Error> for Fail {
    fn from(e: anyhow::Error) -> Self {
        Fail(StatusCode::BAD_REQUEST, format!("{e:#}"))
    }
}

type Reply = Result<Json<Value>, Fail>;

fn new_id() -> String {
    format!("{:032x}", fastrand::u128(..))
}

impl App {
    fn new(device: Device) -> Arc<Self> {
        let (queue, rx) = channel::<(String, Work)>();
        let jobs: Arc<Mutex<HashMap<String, Progress>>> = Arc::default();
        let stop: Arc<AtomicBool> = Arc::default();
        let (table, flag) = (jobs.clone(), stop.clone());
        // GPU と CPU を取り合わないよう、重い仕事は1つずつ順に行う
        std::thread::spawn(move || {
            let mut maker = Maker::new(device, flag.clone());
            loop {
                let (id, work) = match rx.recv_timeout(IDLE) {
                    Ok(x) => x,
                    Err(RecvTimeoutError::Timeout) => {
                        maker.rest();
                        continue;
                    }
                    Err(RecvTimeoutError::Disconnected) => return,
                };
                flag.store(false, Relaxed);
                let tell = |s: &str| {
                    if let Some(j) = table.lock().unwrap().get_mut(&id) {
                        j.text = s.to_string();
                    }
                };
                let run = std::panic::AssertUnwindSafe(|| work(&mut maker, &tell));
                let result = std::panic::catch_unwind(run).unwrap_or_else(|_| {
                    Err(anyhow!("予期しないエラーが起きました。黒い画面に詳しい内容が出ています"))
                });
                if let Some(j) = table.lock().unwrap().get_mut(&id) {
                    j.result = Some(result);
                }
            }
        });
        Arc::new(Self { sessions: Mutex::default(), jobs, queue, stop, device })
    }

    fn start(&self, work: impl FnOnce(&mut Maker, &dyn Fn(&str)) -> Result<Value> + Send + 'static) -> Reply {
        let id = new_id();
        let first = Progress { text: "順番を待っています".into(), result: None };
        self.jobs.lock().unwrap().insert(id.clone(), first);
        self.queue.send((id.clone(), Box::new(work))).map_err(|_| anyhow!("処理係が止まっています"))?;
        Ok(Json(json!({ "job": id })))
    }

    fn session(&self, id: &str) -> Result<Arc<Session>, Fail> {
        let all = self.sessions.lock().unwrap();
        all.iter().find(|s| s.id == id).cloned().ok_or_else(|| {
            Fail(StatusCode::NOT_FOUND, "曲が見つかりません。もう一度読み込んでください".into())
        })
    }
}

/// 他のサイトから、この画面の API を叩かれないようにする。
fn is_local(q: &Request) -> bool {
    let head = |k| q.headers().get(k).and_then(|v| v.to_str().ok());
    let host = head(header::HOST).unwrap_or("");
    let name = host.rsplit_once(':').map_or(host, |h| h.0);
    let origin = head(header::ORIGIN).map(|o| o.split_once("://").map_or(o, |o| o.1));
    matches!(name, "127.0.0.1" | "localhost") && origin.is_none_or(|o| o == host)
}

async fn local_only(q: Request, next: Next) -> Response {
    if !is_local(&q) {
        return StatusCode::FORBIDDEN.into_response();
    }
    let mut r = next.run(q).await;
    r.headers_mut().insert(header::CACHE_CONTROL, header::HeaderValue::from_static("no-store"));
    r
}

fn app(device: Device) -> Router {
    let file = |kind: &'static str, body: &'static str| {
        get(move || async move { ([(header::CONTENT_TYPE, kind)], body) })
    };
    Router::new()
        .route("/", file("text/html; charset=utf-8", include_str!("../assets/ui/index.html")))
        .route("/app.css", file("text/css; charset=utf-8", include_str!("../assets/ui/app.css")))
        .route("/app.js", file("text/javascript; charset=utf-8", include_str!("../assets/ui/app.js")))
        .route("/api/status", get(status))
        .route("/api/stop", post(stop))
        .route("/api/ai", post(ai_setup))
        .route("/api/job/{id}", get(job))
        .route("/api/song", post(upload))
        .route("/api/song/{id}/audio", get(audio))
        .route("/api/song/{id}/tempo", post(tempo))
        .route("/api/song/{id}/make", post(make))
        .route("/api/song/{id}/redo", post(redo))
        .route("/api/song/{id}/osz", post(osz))
        .route("/api/style", post(learn))
        .route("/api/style/songs", post(learn_songs))
        .layer(DefaultBodyLimit::max(MAX_UPLOAD))
        .layer(middleware::from_fn(local_only))
        .with_state(App::new(device))
}

async fn status(State(app): Shared) -> Json<Value> {
    let gpus = ai::gpu::list();
    let gpu = match app.device {
        Device::Auto => ai::gpu::best(&gpus),
        Device::Gpu(id) => gpus.iter().find(|g| g.id == id),
        Device::Cpu => None,
    };
    Json(json!({
        "ai": ai::setup::ready(),
        "gpu": gpu.map(|g| &g.name),
        "styles": style_names(),
        "songs": !paths::osu_songs().is_empty(),
    }))
}

async fn stop(State(app): Shared) -> Json<Value> {
    app.stop.store(true, Relaxed);
    Json(json!({}))
}

async fn ai_setup(State(app): Shared) -> Reply {
    app.start(|maker, tell| ai::setup::setup(&maker.stop, tell).map(|_| json!({})))
}

async fn job(State(app): Shared, Url(id): Url<String>) -> Reply {
    let mut jobs = app.jobs.lock().unwrap();
    let Some(j) = jobs.get_mut(&id) else {
        return Err(Fail(StatusCode::NOT_FOUND, "処理が見つかりません".into()));
    };
    let text = j.text.clone();
    let done = j.result.take();
    if done.is_some() {
        jobs.remove(&id);
    }
    Ok(Json(match done {
        None => json!({ "text": text, "done": false }),
        Some(Ok(v)) => json!({ "text": text, "done": true, "result": v }),
        Some(Err(e)) => json!({ "text": text, "done": true, "error": format!("{e:#}") }),
    }))
}

/// X-Filename は encodeURIComponent された名前。
fn unquote(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = vec![];
    let mut i = 0;
    while i < b.len() {
        let code = (b[i] == b'%')
            .then(|| s.get(i + 1..i + 3).and_then(|h| u8::from_str_radix(h, 16).ok()))
            .flatten();
        out.push(code.unwrap_or(b[i]));
        i += if code.is_some() { 3 } else { 1 };
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// 終わると消える作業フォルダ。
struct Temp(PathBuf);

impl Temp {
    fn new() -> Result<Self> {
        let d = std::env::temp_dir().join(format!("mapforge-{}", new_id()));
        std::fs::create_dir_all(&d)?;
        Ok(Self(d))
    }
}

impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

async fn upload(State(app): Shared, head: HeaderMap, body: Bytes) -> Reply {
    let name = head.get("x-filename").and_then(|v| v.to_str().ok()).map_or("song".into(), unquote);
    let me = app.clone();
    app.start(move |_, tell| {
        tell("曲を聴いて、BPMと拍を調べています");
        let dir = Temp::new()?;
        let ext: String = Path::new(&name)
            .extension()
            .map(|e| e.to_string_lossy().chars().take(8).collect())
            .unwrap_or_default();
        let src = dir.0.join("source").with_extension(safe_name(&ext));
        std::fs::write(&src, &body)?;
        drop(body);
        let mut project = Project::open(&src, Hints::default())?;
        if project.song.title == "source" {
            project.song.title =
                Path::new(&name).file_stem().map_or("Untitled".into(), |s| s.to_string_lossy().into_owned());
        }
        let s = Session { id: new_id(), project: RwLock::new(project), maps: Mutex::default() };
        let view = song_json(&s);
        let mut all = me.sessions.lock().unwrap();
        all.push_back(Arc::new(s));
        if all.len() > KEEP {
            all.pop_front();
        }
        Ok(view)
    })
}

fn round(x: f64, digits: i32) -> f64 {
    let k = 10f64.powi(digits);
    (x * k).round() / k
}

fn song_json(s: &Session) -> Value {
    let p = s.project.read().unwrap();
    let song = &p.song;
    let (loud, n) = (&song.features.loud, 1200);
    let wave: Vec<f32> = (0..n)
        .map(|i| {
            let (a, b) = (i * loud.len() / n, (i + 1) * loud.len() / n);
            loud[a..b.max(a + 1)].iter().fold(f32::MIN, |m, v| m.max(*v))
        })
        .map(|db| 10f32.powf(db / 20.0))
        .collect();
    let top = wave.iter().fold(1e-9f32, |m, v| m.max(*v));
    json!({
        "id": s.id, "title": song.title, "artist": song.artist, "duration": song.features.duration * 1000.0,
        "bpm": round(song.tempo.bpm(), 3), "offset": (song.tempo.segments[0].time * 1000.0).round(), "div": song.div,
        "segments": song.tempo.segments.iter().map(|g| [g.time * 1000.0, g.beat_length * 1000.0]).collect::<Vec<_>>(),
        "steady": song.tempo.steady,
        "kiai": song.kiai.iter().map(|k| [k.0 * 1000.0, k.1 * 1000.0]).collect::<Vec<_>>(),
        "wave": wave.iter().map(|v| round((v / top) as f64, 3)).collect::<Vec<_>>(),
    })
}

fn map_json(m: &Made) -> Result<Value> {
    let b = &m.beatmap;
    let object = |o: &crate::osufile::HitObject| {
        let mut d =
            json!({ "t": o.time, "x": o.x, "y": o.y, "e": o.end(), "nc": o.new_combo, "h": o.hitsound });
        match o.kind {
            Kind::Slider => {
                d["p"] = curve_path(o, 8.0).iter().map(|p| json!([round(p.0, 1), round(p.1, 1)])).collect();
                d["s"] = o.slides.into();
                d["eh"] = json!(o.edge_sounds);
            }
            Kind::Spinner => d["spin"] = true.into(),
            Kind::Circle => {}
        }
        d
    };
    Ok(json!({
        "name": b.version, "stars": round(m.stars, 2), "target": m.target, "pp": check::max_pp(b)?.round(),
        "ar": b.ar, "od": b.od, "cs": b.cs, "issues": m.issues, "borrowed": round(m.borrowed, 2),
        "objects": b.objects.iter().map(object).collect::<Vec<_>>(),
    }))
}

async fn audio(State(app): Shared, Url(id): Url<String>) -> Result<Response, Fail> {
    let s = app.session(&id)?;
    let p = s.project.read().unwrap();
    let kind = if p.audio.0.ends_with(".mp3") { "audio/mpeg" } else { "audio/ogg" };
    Ok(([(header::CONTENT_TYPE, kind)], p.audio.1.clone()).into_response())
}

fn within(x: f64, lo: f64, hi: f64, name: &str) -> Result<f64> {
    ensure!((lo..=hi).contains(&x), "{name}は {lo}〜{hi} の範囲で入れてください");
    Ok(x)
}

#[derive(Deserialize)]
struct TempoForm {
    bpm: Option<f64>,
    offset: Option<f64>,
    div: Option<usize>,
}

async fn tempo(State(app): Shared, Url(id): Url<String>, Json(q): Json<TempoForm>) -> Reply {
    let s = app.session(&id)?;
    let hints = Hints {
        bpm: q.bpm.map(|x| within(x, 30.0, 400.0, "BPM")).transpose()?,
        offset_ms: q.offset.map(|x| within(x, -5000.0, 1e7, "1拍目")).transpose()?,
        div: q.div.filter(|d| matches!(d, 3 | 4)),
    };
    // 解析は1秒近くかかることがあるので、画面の応答を止めない所で行う
    let work = move || -> Result<Value> {
        let song = s.project.read().unwrap().song.clone().with_tempo(hints);
        s.project.write().unwrap().song = song;
        Ok(song_json(&s))
    };
    Ok(Json(tokio::task::spawn_blocking(work).await.context("拍を直せませんでした")??))
}

#[derive(Deserialize)]
struct MakeForm {
    engine: String,
    stars: Vec<f64>,
    #[serde(default)]
    style: String,
    density: Option<f64>,
    #[serde(flatten)]
    names: Names,
}

#[derive(Deserialize)]
struct Names {
    title: Option<String>,
    artist: Option<String>,
}

impl Names {
    /// 画面で書き換えた曲名などを反映する。空なら元のまま。
    fn apply(self, p: &mut Project) {
        for (to, from) in [(&mut p.song.title, self.title), (&mut p.song.artist, self.artist)] {
            let v: String = from.unwrap_or_default().trim().chars().take(200).collect();
            if !v.is_empty() {
                *to = v;
            }
        }
    }
}

async fn make(State(app): Shared, Url(id): Url<String>, Json(q): Json<MakeForm>) -> Reply {
    let s = app.session(&id)?;
    let engine = match q.engine.as_str() {
        "rule" => Engine::Rule,
        "ai" => Engine::Ai,
        _ => Engine::Style,
    };
    let mut stars = q.stars;
    stars.truncate(8);
    stars.iter().try_for_each(|x| within(*x, 1.0, 9.0, "★").map(|_| ()))?;
    if stars.is_empty() {
        return Err(anyhow!("難易度を1つ以上選んでください").into());
    }
    stars.sort_by(f64::total_cmp);
    let density = within(q.density.unwrap_or(1.0), 0.5, 1.6, "ノーツの量")?;
    q.names.apply(&mut s.project.write().unwrap());
    app.start(move |maker, tell| {
        let style = if engine == Engine::Style { load_style(&q.style)? } else { None };
        let opt = Options { engine, style, seed: fastrand::u64(..1 << 40), density, ..Default::default() };
        // 何分もかかるので、鍵を持ち続けないよう写しを使う（音声などは共有される）
        let p = s.project.read().unwrap().clone();
        let mut out = vec![];
        for (i, x) in stars.iter().enumerate() {
            let head = format!("★{x} を作っています（{}/{}）", i + 1, stars.len());
            tell(&head);
            match maker.make(&p, *x, &opt, &|t| tell(&format!("{head} {t}"))) {
                Ok(m) => out.push((m, opt.clone())),
                // 途中でやめたときは、できた分だけ残す
                Err(_) if maker.stop.load(Relaxed) && !out.is_empty() => break,
                Err(e) => return Err(e),
            }
        }
        let view = out.iter().map(|m| map_json(&m.0)).collect::<Result<Vec<_>>>()?;
        *s.maps.lock().unwrap() = out;
        Ok(view.into())
    })
}

#[derive(Deserialize)]
struct RedoForm {
    index: usize,
    start: f64,
    end: f64,
}

async fn redo(State(app): Shared, Url(id): Url<String>, Json(q): Json<RedoForm>) -> Reply {
    let s = app.session(&id)?;
    if q.end - q.start < 500.0 {
        return Err(anyhow!("0.5秒以上の範囲を選んでください").into());
    }
    app.start(move |maker, tell| {
        tell("選んだ範囲を作り直しています");
        let (old, mut opt) =
            s.maps.lock().unwrap().get(q.index).cloned().context("先に譜面を作ってください")?;
        opt.seed = fastrand::u64(..1 << 40);
        let p = s.project.read().unwrap().clone();
        let new = maker.redo(&p, &old, &opt, (q.start as i32, q.end as i32), tell)?;
        let view = map_json(&new)?;
        if let Some(m) = s.maps.lock().unwrap().get_mut(q.index) {
            m.0 = new;
        }
        Ok(view)
    })
}

async fn osz(State(app): Shared, Url(id): Url<String>, Json(names): Json<Names>) -> Result<Response, Fail> {
    let s = app.session(&id)?;
    let maps = s.maps.lock().unwrap();
    if maps.is_empty() {
        return Err(anyhow!("先に譜面を作ってください").into());
    }
    names.apply(&mut s.project.write().unwrap());
    let (name, bytes) = s.project.read().unwrap().package(maps.iter().map(|m| &m.0))?;
    let quoted: String = name
        .bytes()
        .map(|b| if b.is_ascii_alphanumeric() { (b as char).to_string() } else { format!("%{b:02X}") })
        .collect();
    let head = [
        (header::CONTENT_TYPE, "application/octet-stream".to_string()),
        (header::CONTENT_DISPOSITION, format!("attachment; filename=\"map.osz\"; filename*=UTF-8''{quoted}")),
    ];
    Ok((head, bytes).into_response())
}

fn style_names() -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(paths::styles())
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| Some(e.file_name().to_str()?.strip_suffix(".style.npz")?.to_string()))
        .collect();
    v.sort();
    v
}

/// 手本を読む。直前に使ったものは覚えておく。
fn load_style(name: &str) -> Result<Option<Arc<Style>>> {
    type Last = Option<(PathBuf, SystemTime, Arc<Style>)>;
    static LAST: Mutex<Last> = Mutex::new(None);
    let name = if name.is_empty() { String::new() } else { safe_name(name) };
    let Some(path) = paths::find_style(&name)? else { return Ok(None) };
    let stamp = std::fs::metadata(&path)?.modified()?;
    let mut last = LAST.lock().unwrap();
    if let Some((p, t, s)) = &*last
        && *p == path
        && *t == stamp
    {
        return Ok(Some(s.clone()));
    }
    let s = Arc::new(Style::load(&path)?);
    *last = Some((path, stamp, s.clone()));
    Ok(Some(s))
}

/// 譜面を集めて手本を作り、保存する。
pub fn learn_from(from: &[PathBuf], name: &str, log: &dyn Fn(&str)) -> Result<Style> {
    log("譜面を集めています");
    let maps = style::collect(from, MAX_LEARN, log);
    log(&format!("{}譜面の形を覚えています", maps.len()));
    let rated: Vec<_> =
        maps.into_par_iter().filter_map(|m| Some((check::stars_of_any(&m).ok()?, m))).collect();
    let made = Style::build(&rated)?;
    made.save(&paths::style_file(name))?;
    Ok(made)
}

async fn learn(State(app): Shared, mut form: Multipart) -> Reply {
    let bad = |_| anyhow!("ファイルを受け取れませんでした");
    let dir = Temp::new()?;
    let (mut name, mut n) = (String::new(), 0);
    while let Some(f) = form.next_field().await.map_err(bad)? {
        if f.name() == Some("name") {
            name = f.text().await.map_err(bad)?.trim().to_string();
            continue;
        }
        let ext = f.file_name().and_then(|n| n.rsplit_once('.')).map(|x| x.1.to_lowercase());
        let Some(ext) = ext.filter(|e| matches!(e.as_str(), "osz" | "osu")) else { continue };
        std::fs::write(dir.0.join(format!("{n}.{ext}")), f.bytes().await.map_err(bad)?)
            .map_err(anyhow::Error::from)?;
        n += 1;
    }
    if name.is_empty() || safe_name(&name) == "default" {
        return Err(anyhow!("手本の名前を入れてください（default 以外）").into());
    }
    let name = safe_name(&name);
    app.start(move |_, tell| {
        let made = learn_from(std::slice::from_ref(&dir.0), &name, tell)?;
        Ok(json!({ "name": name, "maps": made.maps(), "styles": style_names() }))
    })
}

async fn learn_songs(State(app): Shared) -> Reply {
    app.start(|_, tell| {
        let made = learn_from(&paths::osu_songs(), paths::FROM_OSU, tell)?;
        Ok(json!({ "name": paths::FROM_OSU, "maps": made.maps(), "styles": style_names() }))
    })
}

pub fn serve(port: u16, open: bool, device: Device) -> Result<()> {
    let url = format!("http://127.0.0.1:{port}/");
    let show = |url: &str| {
        if open {
            open_browser(url);
        }
    };
    tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build()?.block_on(async {
        let listener = match tokio::net::TcpListener::bind(("127.0.0.1", port)).await {
            Ok(l) => l,
            Err(e) if e.kind() == std::io::ErrorKind::AddrInUse && open => {
                println!("すでに開いているので、その画面を表示します: {url}");
                show(&url);
                return Ok(());
            }
            Err(e) => {
                return Err(e).with_context(|| format!("{url} を開けません（--port で番号を変えられます）"));
            }
        };
        println!("{url} で開いています。この黒い画面を閉じると終了します");
        show(&url);
        axum::serve(listener, app(device)).await?;
        Ok(())
    })
}

fn open_browser(url: &str) {
    let mut c = if cfg!(windows) {
        let mut c = std::process::Command::new("rundll32");
        c.arg("url.dll,FileProtocolHandler");
        c
    } else {
        std::process::Command::new(if cfg!(target_os = "macos") { "open" } else { "xdg-open" })
    };
    if c.arg(url).spawn().is_err() {
        println!("ブラウザで {url} を開いてください");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_survive_the_header() {
        assert_eq!(unquote("%E6%9B%B2%20a%2.mp3"), "曲 a%2.mp3");
        assert_eq!(unquote("100%"), "100%");
    }
}
