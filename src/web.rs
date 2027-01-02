//! ブラウザの画面。同じ Wi-Fi や Tailscale などの別端末からも開ける。

use std::collections::{HashMap, VecDeque};
use std::net::{IpAddr, SocketAddr, UdpSocket};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::mpsc::{RecvTimeoutError, Sender, channel};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, SystemTime};

use anyhow::{Context, Result, anyhow, ensure};
use axum::body::Bytes;
use axum::extract::{ConnectInfo, DefaultBodyLimit, Multipart, Path as Url, Request, State};
use axum::http::{HeaderMap, Method, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use rayon::prelude::*;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::ai::{self, Device, Ruleset};
use crate::check;
use crate::generate::{Engine, Hints, Options};
use crate::osufile::{Kind, Mode, curve_path, safe_name};
use crate::paths;
use crate::project::{self, Maker, Project, plan};
use crate::rc;
use crate::roman::romanize;
use crate::store::{self, Entry};
use crate::style::{self, Style};
use crate::video;

const MAX_UPLOAD: usize = 300 << 20;
/// 手本づくりで一度に読む譜面の上限
pub const MAX_LEARN: usize = 600;
/// 1曲に入れられる譜面の数
pub const MAX_MAPS: usize = 60;
/// 開いたままにしておく曲の数。閉じても、手元に残したものから開き直せる
const KEEP: usize = 6;
/// これだけ使われなければ、AIモデルを片付けて GPU を空ける
const IDLE: Duration = Duration::from_secs(120);

struct Session {
    id: String,
    /// 両方に鍵をかけるときは maps が先
    project: RwLock<Project>,
    maps: Mutex<Vec<Entry>>,
}

impl Session {
    fn save(&self, maps: &[Entry]) -> Result<()> {
        store::save(&self.id, &self.project.read().unwrap(), maps)
    }
}

struct Progress {
    text: String,
    song_id: Option<String>,
    result: Option<Result<Value>>,
}

type Work = Box<dyn FnOnce(&mut Maker, &dyn Fn(&str)) -> Result<Value> + Send>;

struct App {
    sessions: Mutex<VecDeque<Arc<Session>>>,
    /// 手元に残した曲を、二重に開かないための鍵
    opening: tokio::sync::Mutex<()>,
    jobs: Arc<Mutex<HashMap<String, Progress>>>,
    active: Arc<Mutex<Option<String>>>,
    queue: Sender<(String, Work)>,
    stop: Arc<AtomicBool>,
    device: Device,
    urls: Vec<String>,
    /// 最後に書き出した動画の (番号, ファイル名)
    video: Mutex<Option<(String, String)>>,
}

/// 書き出した動画の置き場所。次の動画で上書きする。
fn video_file() -> PathBuf {
    paths::home().join("video.mp4")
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
    fn new(device: Device, urls: Vec<String>) -> Arc<Self> {
        let (queue, rx) = channel::<(String, Work)>();
        let jobs: Arc<Mutex<HashMap<String, Progress>>> = Arc::default();
        let active: Arc<Mutex<Option<String>>> = Arc::default();
        let stop: Arc<AtomicBool> = Arc::default();
        let (table, active_slot, flag) = (jobs.clone(), active.clone(), stop.clone());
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
                *active_slot.lock().unwrap() = Some(id.clone());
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
                *active_slot.lock().unwrap() = None;
            }
        });
        Arc::new(Self {
            sessions: Mutex::default(),
            opening: Default::default(),
            jobs,
            active,
            queue,
            stop,
            device,
            urls,
            video: Mutex::default(),
        })
    }

    fn start(&self, work: impl FnOnce(&mut Maker, &dyn Fn(&str)) -> Result<Value> + Send + 'static) -> Reply {
        self.start_for(None, work)
    }

    fn start_for(
        &self,
        song_id: Option<String>,
        work: impl FnOnce(&mut Maker, &dyn Fn(&str)) -> Result<Value> + Send + 'static,
    ) -> Reply {
        let id = new_id();
        let first = Progress { text: "順番を待っています".into(), song_id, result: None };
        self.jobs.lock().unwrap().insert(id.clone(), first);
        self.queue.send((id.clone(), Box::new(work))).map_err(|_| anyhow!("処理係が止まっています"))?;
        Ok(Json(json!({ "job": id })))
    }

    fn active_json(&self) -> Value {
        let active_id = self.active.lock().unwrap().clone();
        let Some(id) = active_id else { return Value::Null };
        let jobs = self.jobs.lock().unwrap();
        let Some(j) = jobs.get(&id) else { return Value::Null };
        let queued = jobs
            .iter()
            .filter(|(k, v)| **k != id && v.result.is_none() && v.text == "順番を待っています")
            .count();
        json!({ "job": id, "song": j.song_id, "text": j.text, "queued": queued })
    }

    /// AI を使わない処理（曲の読み込みなど）は、生成中の処理に待たせずすぐ始める。
    fn start_bg(
        &self,
        text: &str,
        work: impl FnOnce(&dyn Fn(&str)) -> Result<Value> + Send + 'static,
    ) -> Reply {
        let id = new_id();
        self.jobs
            .lock()
            .unwrap()
            .insert(id.clone(), Progress { text: text.into(), song_id: None, result: None });
        let (table, job_id) = (self.jobs.clone(), id.clone());
        tokio::task::spawn_blocking(move || {
            let tell = |s: &str| {
                if let Some(j) = table.lock().unwrap().get_mut(&job_id) {
                    j.text = s.to_string();
                }
            };
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| work(&tell)))
                .unwrap_or_else(|_| Err(anyhow!("予期しないエラーが起きました")));
            if let Some(j) = table.lock().unwrap().get_mut(&job_id) {
                j.result = Some(result);
            }
        });
        Ok(Json(json!({ "job": id })))
    }

    fn opened(&self, id: &str) -> Option<Arc<Session>> {
        self.sessions.lock().unwrap().iter().find(|s| s.id == id).cloned()
    }

    /// 開いた曲に加える。すでに開いていれば、そちらを使う。
    fn add(&self, id: &str, (project, maps): (Project, Vec<Entry>)) -> Arc<Session> {
        let mut all = self.sessions.lock().unwrap();
        if let Some(s) = all.iter().find(|s| s.id == id) {
            return s.clone();
        }
        let s = Arc::new(Session { id: id.into(), project: RwLock::new(project), maps: Mutex::new(maps) });
        all.push_back(s.clone());
        // 作業中の曲は閉じない
        if all.len() > KEEP
            && let Some(i) = all.iter().position(|s| Arc::strong_count(s) == 1)
        {
            all.remove(i);
        }
        s
    }

    /// 曲を取り出す。閉じていれば（mapforge を起動し直した後など）、残したものから開く。
    async fn session(self: &Arc<Self>, id: &str) -> Result<Arc<Session>, Fail> {
        if let Some(s) = self.opened(id) {
            return Ok(s);
        }
        let _one = self.opening.lock().await;
        if let Some(s) = self.opened(id) {
            return Ok(s);
        }
        if !store::has(id) {
            return Err(Fail(StatusCode::NOT_FOUND, "曲が見つかりません。もう一度読み込んでください".into()));
        }
        let (me, id) = (self.clone(), id.to_string());
        Ok(aside(move || Ok(me.add(&id, store::load(&id)?))).await?)
    }
}

/// 時間のかかる処理を、画面の応答を止めない所で行う。
async fn aside<T: Send + 'static>(work: impl FnOnce() -> Result<T> + Send + 'static) -> Result<T> {
    tokio::task::spawn_blocking(work).await.context("予期しないエラーが起きました")?
}

fn strip_ipv4_mapped(ip: IpAddr) -> IpAddr {
    match ip {
        IpAddr::V6(v6) => v6.to_ipv4_mapped().map_or(IpAddr::V6(v6), IpAddr::V4),
        v4 => v4,
    }
}

fn is_private_or_tailscale(ip: IpAddr) -> bool {
    match strip_ipv4_mapped(ip) {
        IpAddr::V4(v4) => {
            v4.is_loopback()
                || v4.is_private()
                || v4.is_link_local()
                || (v4.octets()[0] == 100 && (64..=127).contains(&v4.octets()[1]))
        }
        IpAddr::V6(v6) => {
            v6.is_loopback() || (v6.segments()[0] & 0xfe00) == 0xfc00 || (v6.segments()[0] & 0xffc0) == 0xfe80
        }
    }
}

fn host_name(host: &str) -> &str {
    let h = if host.starts_with('[') {
        host.split_once(']').map_or(host, |(a, _)| a.trim_start_matches('['))
    } else {
        host.rsplit_once(':').map_or(host, |(a, _)| a)
    };
    h.trim()
}

fn is_allowed_host(name: &str, local_only: bool) -> bool {
    let lower = name.to_ascii_lowercase();
    if local_only {
        return matches!(lower.as_str(), "127.0.0.1" | "localhost" | "::1");
    }
    if lower == "localhost" {
        return true;
    }
    if let Ok(ip) = lower.parse::<IpAddr>() {
        return is_private_or_tailscale(ip);
    }
    !lower.is_empty()
        && (!lower.contains('.')
            || [".local", ".lan", ".home", ".home.arpa", ".ts.net", ".internal"]
                .iter()
                .any(|s| lower.ends_with(s)))
}

/// 他のサイトからの悪用や、LAN / Tailscale 外からのアクセスを防ぐ。
fn is_allowed(local_only: bool, q: &Request) -> bool {
    if let Some(ConnectInfo(addr)) = q.extensions().get::<ConnectInfo<SocketAddr>>() {
        let ip = strip_ipv4_mapped(addr.ip());
        if local_only {
            if !ip.is_loopback() {
                return false;
            }
        } else if !is_private_or_tailscale(ip) {
            return false;
        }
    } else if !cfg!(test) {
        return false;
    }
    let head = |k: header::HeaderName| q.headers().get(k).and_then(|v| v.to_str().ok());
    if (q.uri().path().starts_with("/api/") || q.method() != Method::GET)
        && q.headers()
            .get("sec-fetch-site")
            .and_then(|v| v.to_str().ok())
            .is_some_and(|v| v.eq_ignore_ascii_case("cross-site"))
    {
        return false;
    }
    let host = head(header::HOST).unwrap_or("");
    if !is_allowed_host(host_name(host), local_only) {
        return false;
    }
    let origin = head(header::ORIGIN).map(|o| o.split_once("://").map_or(o, |o| o.1));
    origin.is_none_or(|o| o.eq_ignore_ascii_case(host))
}

async fn guard(State(local): State<bool>, q: Request, next: Next) -> Response {
    if !is_allowed(local, &q) {
        return StatusCode::FORBIDDEN.into_response();
    }
    let mut r = next.run(q).await;
    r.headers_mut().insert(header::CACHE_CONTROL, header::HeaderValue::from_static("no-store"));
    r
}

fn app(device: Device, local: bool, urls: Vec<String>) -> Router {
    let file = |kind: &'static str, body: &'static str| {
        get(move || async move { ([(header::CONTENT_TYPE, kind)], body) })
    };
    Router::new()
        .route("/", file("text/html; charset=utf-8", include_str!("../assets/ui/index.html")))
        .route("/app.css", file("text/css; charset=utf-8", include_str!("../assets/ui/app.css")))
        .route("/app.js", file("text/javascript; charset=utf-8", include_str!("../assets/ui/app.js")))
        .route("/api/status", get(status))
        .route("/api/active", get(active))
        .route("/api/stop", post(stop))
        .route("/api/ai", post(ai_setup))
        .route("/api/job/{id}", get(job))
        .route("/api/songs", get(songs))
        .route("/api/song", post(upload))
        .route("/api/song/{id}", get(reopen).delete(forget))
        .route("/api/song/{id}/audio", get(audio))
        .route("/api/song/{id}/tempo", post(tempo))
        .route("/api/song/{id}/names", post(rename))
        .route("/api/song/{id}/background", get(background).post(set_background).delete(no_background))
        .route("/api/song/{id}/make", post(make))
        .route("/api/song/{id}/map/{map}", delete(drop_map))
        .route("/api/song/{id}/map/{map}/remake", post(remake_one))
        .route("/api/song/{id}/redo", post(redo))
        .route("/api/song/{id}/check", get(check_song))
        .route("/api/song/{id}/fix", post(fix_song))
        .route("/api/song/{id}/osz", post(osz))
        .route("/api/song/{id}/video/{map}", post(make_video))
        .route("/api/video/{token}", get(get_video))
        .route("/api/creator", post(set_creator))
        .route("/api/song/{id}/level", post(set_level))
        .route("/api/skin", post(set_skin).delete(no_skin))
        .route("/api/skin/hit/{kind}", get(skin_hit))
        .route("/api/style", post(learn))
        .route("/api/style/songs", post(learn_songs))
        .layer(DefaultBodyLimit::max(MAX_UPLOAD))
        .layer(middleware::from_fn_with_state(local, guard))
        .with_state(App::new(device, urls))
}

async fn status(State(app): Shared) -> Json<Value> {
    let gpus = ai::gpu::list();
    let gpu = match app.device {
        Device::Auto => ai::gpu::best(&gpus),
        Device::Gpu(id) => gpus.iter().find(|g| g.id == id),
        Device::Cpu => None,
    };
    Json(json!({
        "ai": Ruleset::ALL.map(|r| (r.name(), ai::setup::ready(r))).into_iter().collect::<HashMap<_, _>>(),
        "gpu": gpu.map(|g| &g.name),
        "styles": style_names(),
        "video": video::ready(),
        "skin": video::skin_name(),
        "creator": project::creator(),
        "songs": !paths::osu_songs().is_empty(),
        "urls": &app.urls,
        "active": app.active_json(),
    }))
}

async fn active(State(app): Shared) -> Json<Value> {
    Json(json!({ "active": app.active_json() }))
}

async fn stop(State(app): Shared) -> Json<Value> {
    app.stop.store(true, Relaxed);
    Json(json!({}))
}

#[derive(Deserialize)]
struct AiForm {
    /// どの遊び方のAIを入れるか
    rules: Vec<Ruleset>,
}

async fn ai_setup(State(app): Shared, Json(q): Json<AiForm>) -> Reply {
    app.start(move |maker, tell| {
        for r in q.rules {
            ai::setup::setup(r, &maker.stop, &|t| tell(&format!("{}: {t}", r.name())))?;
        }
        Ok(json!({}))
    })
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

/// 送られてきたファイルの名前。
fn file_name(head: &HeaderMap, or: &str) -> String {
    head.get("x-filename").and_then(|v| v.to_str().ok()).map_or(or.into(), unquote)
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
    let name = file_name(&head, "song");
    let me = app.clone();
    app.start_bg("曲を読み込んでいます", move |tell| {
        let id = store::id_of(&body);
        if store::has(&id) {
            tell("前に作ったものを開いています");
            let s = match me.opened(&id) {
                Some(s) => s,
                None => me.add(&id, store::load(&id)?),
            };
            return view(&s);
        }
        tell("曲を聴いて、BPMと拍を調べています");
        let p = store::create(&id, &name, &body)?;
        drop(body);
        store::tidy();
        view(&me.add(&id, (p, vec![])))
    })
}

async fn songs() -> Reply {
    Ok(Json(aside(|| Ok(store::list().into())).await?))
}

async fn reopen(State(app): Shared, Url(id): Url<String>) -> Reply {
    let s = app.session(&id).await?;
    Ok(Json(aside(move || view(&s)).await?))
}

/// 曲と譜面を、手元から消す。
async fn forget(State(app): Shared, Url(id): Url<String>) -> Reply {
    let mut all = app.sessions.lock().unwrap();
    if let Some(i) = all.iter().position(|s| s.id == id) {
        if Arc::strong_count(&all[i]) > 1 {
            return Err(anyhow!("この曲は作業中です。終わってから消してください").into());
        }
        all.remove(i);
    }
    store::remove(&id)?;
    Ok(Json(json!({})))
}

fn round(x: f64, digits: i32) -> f64 {
    let k = 10f64.powi(digits);
    (x * k).round() / k
}

/// 画面に見せる、曲と譜面の全部。
fn view(s: &Session) -> Result<Value> {
    let song = song_json(s);
    let maps = s.maps.lock().unwrap();
    let keys: Vec<(Mode, f64, &str)> =
        maps.iter().map(|e| (e.opt.mode, e.made.stars, e.made.beatmap.version.as_str())).collect();
    let names = crate::osufile::unique_versions(&keys);
    let maps = maps.iter().zip(names).map(|(e, name)| map_json(e, &name)).collect::<Result<Vec<_>>>()?;
    Ok(json!({ "song": song, "maps": maps }))
}

fn song_json(s: &Session) -> Value {
    let maps = s.maps.lock().unwrap();
    let p = s.project.read().unwrap();
    // 拍を変える前に作った譜面
    let stale = maps.iter().any(|m| !p.fits(&m.made.beatmap));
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
        "id": s.id, "title": song.title, "artist": song.artist,
        "title_ascii": song.title_ascii, "artist_ascii": song.artist_ascii,
        "background": p.background.is_some(), "stale": stale, "duration": song.features.duration * 1000.0,
        "bpm": round(song.tempo.bpm(), 3), "offset": (song.tempo.segments[0].time * 1000.0).round(), "div": song.div,
        "segments": song.tempo.segments.iter().map(|g| [g.time * 1000.0, g.beat_length * 1000.0]).collect::<Vec<_>>(),
        "steady": song.tempo.steady,
        "kiai": song.kiai.iter().map(|k| [k.0 * 1000.0, k.1 * 1000.0]).collect::<Vec<_>>(),
        "louder": round(p.louder, 1), "levels": project::levels_volume(),
        "wave": wave.iter().map(|v| round((v / top) as f64, 3)).collect::<Vec<_>>(),
    })
}

fn map_json(e: &Entry, name: &str) -> Result<Value> {
    let m = &e.made;
    let b = &m.beatmap;
    let object = |o: &crate::osufile::HitObject| {
        let mut d =
            json!({ "t": o.time, "x": o.x, "y": o.y, "e": o.end(), "nc": o.new_combo, "h": o.hitsound });
        match o.kind {
            Kind::Slider => {
                d["p"] = curve_path(o, 8.0).iter().map(|p| json!([round(p.0, 1), round(p.1, 1)])).collect();
                d["s"] = o.slides.into();
                d["eh"] = json!(o.edge_sounds);
                // catch の粒の間隔
                d["b"] = json!(b.red_at(o.time as f64).beat_length / b.tick_rate.max(0.1));
            }
            Kind::Spinner => d["spin"] = true.into(),
            Kind::Hold => d["hold"] = true.into(),
            Kind::Circle => {}
        }
        if let Some(k) = b.keys() {
            d["c"] = o.column(k).into();
        }
        d
    };
    Ok(json!({
        "id": e.id, "how": match e.opt.engine { Engine::Rule => "ルール", Engine::Style => "手本", Engine::Ai => "AI" },
        "name": name, "stars": round(m.stars, 2), "target": m.target, "pp": check::max_pp(b)?.round(),
        "ar": b.ar, "od": b.od, "cs": b.cs, "mode": e.opt.mode, "keys": b.keys(), "issues": m.issues, "borrowed": round(m.borrowed, 2),
        "objects": b.objects.iter().map(object).collect::<Vec<_>>(),
    }))
}

async fn audio(State(app): Shared, Url(id): Url<String>) -> Result<Response, Fail> {
    let s = app.session(&id).await?;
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
    let s = app.session(&id).await?;
    let hints = Hints {
        bpm: q.bpm.map(|x| within(x, 30.0, 400.0, "BPM")).transpose()?,
        offset_ms: q.offset.map(|x| within(x, -5000.0, 1e7, "1拍目")).transpose()?,
        div: q.div.filter(|d| matches!(d, 3 | 4)),
    };
    // 解析は1秒近くかかることがあるので、画面の応答を止めない所で行う
    let work = move || -> Result<Value> {
        let song = s.project.read().unwrap().song.clone().with_tempo(hints);
        {
            let mut p = s.project.write().unwrap();
            (p.song.tempo, p.song.div) = (song.tempo, song.div);
            (p.song.start, p.song.end, p.song.kiai) = (song.start, song.end, song.kiai);
        }
        s.save(&s.maps.lock().unwrap())?;
        Ok(song_json(&s))
    };
    Ok(Json(aside(work).await?))
}

#[derive(Deserialize)]
struct SetForm {
    mode: Mode,
    stars: Vec<f64>,
}

#[derive(Deserialize)]
struct MakeForm {
    engine: String,
    sets: Vec<SetForm>,
    #[serde(default)]
    style: String,
    density: Option<f64>,
    /// osu!mania の長押しの割合
    holds: Option<f64>,
    #[serde(default)]
    careful: bool,
    #[serde(default)]
    clean: bool,
    /// いまある譜面を、新しいものと入れ替える
    #[serde(default)]
    replace: bool,
}

#[derive(Deserialize)]
struct Names {
    title: String,
    artist: String,
    title_ascii: String,
    artist_ascii: String,
}

/// 画面で書き換えた名前を反映する。英字の欄は、手で直していなければ名前に合わせて付け直す。
fn set_name(name: &mut String, latin: &mut String, new: &str, new_latin: &str) {
    let clean = |s: &str| -> String {
        s.chars().filter(|c| !c.is_control()).take(200).collect::<String>().trim().into()
    };
    let by_hand = new_latin != *latin || *latin != romanize(name);
    let (new, typed) = (clean(new), clean(new_latin));
    if !new.is_empty() {
        *name = new;
    }
    // 英字以外を入れられたときは、読めるところをローマ字にする
    *latin = match typed.is_ascii() {
        true if by_hand && !typed.is_empty() => typed,
        false => romanize(&typed),
        _ => romanize(name),
    };
}

async fn rename(State(app): Shared, Url(id): Url<String>, Json(q): Json<Names>) -> Reply {
    let s = app.session(&id).await?;
    let work = move || {
        let maps = s.maps.lock().unwrap();
        let n = {
            let song = &mut s.project.write().unwrap().song;
            set_name(&mut song.title, &mut song.title_ascii, &q.title, &q.title_ascii);
            set_name(&mut song.artist, &mut song.artist_ascii, &q.artist, &q.artist_ascii);
            json!({ "title": song.title, "artist": song.artist,
                "title_ascii": song.title_ascii, "artist_ascii": song.artist_ascii })
        };
        s.save(&maps)?;
        Ok(n)
    };
    Ok(Json(aside(work).await?))
}

async fn background(State(app): Shared, Url(id): Url<String>) -> Result<Response, Fail> {
    let s = app.session(&id).await?;
    let b = s.project.read().unwrap().background.clone().context("背景画像はありません")?;
    let kind = if b.0.ends_with(".png") { "image/png" } else { "image/jpeg" };
    Ok(([(header::CONTENT_TYPE, kind)], b.1.clone()).into_response())
}

async fn change_background(app: Arc<App>, id: String, image: Option<Bytes>) -> Reply {
    let s = app.session(&id).await?;
    let work = move || {
        let new = image.map(|b| crate::background::prepare(&b)).transpose()?.map(Arc::new);
        let maps = s.maps.lock().unwrap();
        s.project.write().unwrap().background = new;
        store::set_background(&s.id, &s.project.read().unwrap())?;
        s.save(&maps)?;
        Ok(json!({}))
    };
    Ok(Json(aside(work).await?))
}

async fn set_background(State(app): Shared, Url(id): Url<String>, body: Bytes) -> Reply {
    change_background(app, id, Some(body)).await
}

async fn no_background(State(app): Shared, Url(id): Url<String>) -> Reply {
    change_background(app, id, None).await
}

async fn make(State(app): Shared, Url(id): Url<String>, Json(q): Json<MakeForm>) -> Reply {
    let s = app.session(&id).await?;
    let engine = match q.engine.as_str() {
        "rule" => Engine::Rule,
        "ai" => Engine::Ai,
        _ => Engine::Style,
    };
    let all = || q.sets.iter().flat_map(|s| &s.stars);
    all().try_for_each(|x| within(*x, 1.0, 9.0, "★").map(|_| ()))?;
    let total = all().count();
    if total == 0 {
        return Err(anyhow!("難易度を1つ以上入れてください").into());
    }
    // 拍を変える前の譜面は、新しく作ると除かれる
    let kept = {
        let (maps, p) = (s.maps.lock().unwrap(), s.project.read().unwrap());
        maps.iter().filter(|m| !q.replace && p.fits(&m.made.beatmap)).count()
    };
    let room = MAX_MAPS.saturating_sub(kept);
    if total > room {
        return Err(anyhow!(
            "1曲に入れられる譜面は{MAX_MAPS}個までです（今回は{total}個、空きは{room}個）。難易度を減らすか、いらないものを消してください"
        )
        .into());
    }
    let holds = q.holds.map(|h| within(h, 0.0, 1.0, "長押しの量")).transpose()?;
    let first = Options {
        engine,
        seed: fastrand::u64(..1 << 40),
        density: within(q.density.unwrap_or(1.0), 0.5, 1.6, "ノーツの量")?,
        careful: q.careful,
        clean: q.clean,
        ..Default::default()
    };
    let sets = q.sets.into_iter().map(|s| (s.mode, s.stars)).collect();
    let todo = plan(&first, sets, holds, ai::setup::ready);
    app.start_for(Some(id), move |maker, tell| {
        // 何分もかかるので、鍵を持ち続けないよう写しを使う（音声などは共有される）
        let p = s.project.read().unwrap().clone();
        let (mut added, mut trouble, mut unsaved) = (vec![], vec![], None);
        let mut failed = None; // 1つ作れなかった遊び方は、残りも飛ばす
        let mut done = 0usize;
        let mut iter = todo.into_iter().peekable();
        while let Some((opt, x)) = iter.next() {
            if failed == Some(opt.mode) {
                done += 1;
                continue;
            }
            // 同じ遊び方・長押し設定の AI 譜面はまとめてGPUで計算して速くする
            let mut batch = vec![(opt, x)];
            if batch[0].0.engine == Engine::Ai {
                while batch.len() < ai::model::MAX_BATCH
                    && iter.peek().is_some_and(|(o, _)| {
                        o.engine == Engine::Ai
                            && o.mode == batch[0].0.mode
                            && o.slider == batch[0].0.slider
                            && o.clean == batch[0].0.clean
                    })
                {
                    batch.push(iter.next().unwrap());
                }
            }
            let batch_n = batch.len();
            let first = &batch[0].0;
            let loaded = if first.engine == Engine::Style {
                let s = q.style.clone();
                (load_style(&s)?, s)
            } else {
                (None, String::new())
            };
            let batch: Vec<(Options, f64)> =
                batch.into_iter().map(|(o, s)| (Options { style: loaded.0.clone(), ..o }, s)).collect();
            let what = if batch_n == 1 {
                format!("{} ★{}", batch[0].0.mode.label(), batch[0].1)
            } else {
                let stars = batch.iter().map(|b| format!("★{}", b.1)).collect::<Vec<_>>().join(" / ");
                format!("{} {stars}", batch[0].0.mode.label())
            };
            let head = if batch_n == 1 {
                format!("{what} を作っています（{}/{total}）", done + 1)
            } else {
                format!("{what} を作っています（{}〜{}/{total}）", done + 1, done + batch_n)
            };
            tell(&head);
            let mades = match maker.make_many(&p, &batch, &|t| tell(&format!("{head} {t}"))) {
                Ok(ms) => ms,
                // 途中で終わったときは、できた分を残す
                Err(_) if maker.stop.load(Relaxed) && !added.is_empty() => break,
                Err(e) if !added.is_empty() => {
                    trouble.push(format!("{what} は作れませんでした: {e:#}"));
                    // ルールなら、その★だけの事情かもしれない
                    failed = (batch[0].0.engine == Engine::Ai).then_some(batch[0].0.mode).or(failed);
                    done += batch_n;
                    continue;
                }
                Err(e) => return Err(e),
            };
            done += batch_n;
            let mut maps = s.maps.lock().unwrap();
            if added.is_empty() {
                // 拍が違う譜面は1つのセットに混ぜられない
                maps.retain(|m| !q.replace && p.fits(&m.made.beatmap));
            }
            for (made, (opt, _)) in mades.into_iter().zip(batch) {
                let mut id = fastrand::u32(..);
                while maps.iter().any(|m| m.id == id) {
                    id = fastrand::u32(..);
                }
                added.push(id);
                maps.push(Entry { id, made, opt: Options { style: None, ..opt }, style: loaded.1.clone() });
            }
            maps.sort_by(|a, b| a.opt.mode.cmp(&b.opt.mode).then(a.made.stars.total_cmp(&b.made.stars)));
            // 何分もかけたものを失わないよう、できあがるたびに残す
            unsaved = s.save(&maps).err().map(|e| format!("{e:#}"));
        }
        trouble.extend(unsaved);
        let trouble = (!trouble.is_empty()).then(|| trouble.join("\n"));
        let mut v = view(&s)?;
        (v["added"], v["trouble"]) = (json!(added), json!(trouble));
        Ok(v)
    })
}

async fn drop_map(State(app): Shared, Url((id, map)): Url<(String, u32)>) -> Reply {
    let s = app.session(&id).await?;
    let work = move || {
        {
            let mut maps = s.maps.lock().unwrap();
            maps.retain(|m| m.id != map);
            s.save(&maps)?;
        }
        view(&s)
    };
    Ok(Json(aside(work).await?))
}

async fn remake_one(State(app): Shared, Url((id, map)): Url<(String, u32)>) -> Reply {
    let s = app.session(&id).await?;
    app.start_for(Some(id), move |maker, tell| {
        let e = {
            let maps = s.maps.lock().unwrap();
            maps.iter().find(|m| m.id == map).context("その譜面はもうありません")?.clone()
        };
        let mut opt = Options { seed: fastrand::u64(..1 << 40), ..e.opt.clone() };
        if opt.engine == Engine::Style {
            opt.style = load_style(&e.style)?;
        }
        let head = format!("{} ★{:.2} を作り直しています", opt.mode.label(), e.made.target);
        tell(&head);
        let p = s.project.read().unwrap().clone();
        let made = maker.make(&p, e.made.target, &opt, &|t| tell(&format!("{head} {t}")))?;
        {
            let mut maps = s.maps.lock().unwrap();
            let i = maps.iter().position(|m| m.id == map).context("その譜面はもうありません")?;
            maps[i].made = made;
            maps[i].opt.seed = opt.seed;
            maps.sort_by(|a, b| a.opt.mode.cmp(&b.opt.mode).then(a.made.stars.total_cmp(&b.made.stars)));
            s.save(&maps)?;
        }
        let mut v = view(&s)?;
        v["added"] = json!([map]);
        Ok(v)
    })
}

#[derive(Deserialize)]
struct RedoForm {
    map: u32,
    start: f64,
    end: f64,
}

async fn redo(State(app): Shared, Url(id): Url<String>, Json(q): Json<RedoForm>) -> Reply {
    let s = app.session(&id).await?;
    if q.end - q.start < 500.0 {
        return Err(anyhow!("0.5秒以上の範囲を選んでください").into());
    }
    app.start_for(Some(id), move |maker, tell| {
        tell("選んだ範囲を作り直しています");
        let find =
            |maps: &[Entry]| maps.iter().position(|m| m.id == q.map).context("その譜面はもうありません");
        let mut e = {
            let maps = s.maps.lock().unwrap();
            maps[find(&maps)?].clone()
        };
        let mut opt = Options { seed: fastrand::u64(..1 << 40), ..e.opt.clone() };
        if opt.engine == Engine::Style {
            opt.style = load_style(&e.style)?;
        }
        let p = s.project.read().unwrap().clone();
        e.made = maker.redo(&p, &e.made, &opt, (q.start as i32, q.end as i32), tell)?;
        let mut maps = s.maps.lock().unwrap();
        let i = find(&maps)?;
        maps[i] = e;
        let keys: Vec<(Mode, f64, &str)> =
            maps.iter().map(|m| (m.opt.mode, m.made.stars, m.made.beatmap.version.as_str())).collect();
        let names = crate::osufile::unique_versions(&keys);
        let view = map_json(&maps[i], &names[i])?;
        s.save(&maps)?;
        Ok(view)
    })
}

async fn make_video(State(app): Shared, Url((id, map)): Url<(String, u32)>) -> Reply {
    let s = app.session(&id).await?;
    let me = app.clone();
    app.start_for(Some(id), move |maker, tell| {
        let (name, version, osz) = {
            let maps = s.maps.lock().unwrap();
            let m = maps.iter().find(|m| m.id == map).context("その譜面はもうありません")?;
            ensure!(m.opt.mode == Mode::Std, video::STD_ONLY);
            let (name, osz) = s.project.read().unwrap().package([&m.made])?;
            (name, m.made.beatmap.version.clone(), osz)
        };
        if !video::ready() {
            video::setup(&maker.stop, tell)?;
        }
        maker.rest(); // 動画づくりに GPU のメモリを空ける
        *me.video.lock().unwrap() = None;
        let skin = video::skin()?;
        video::render(&osz, &version, skin.as_deref(), &video_file(), &maker.stop, tell)?;
        let token = new_id();
        let name = name.trim_end_matches(".osz");
        *me.video.lock().unwrap() = Some((token.clone(), format!("{name} [{}].mp4", safe_name(&version))));
        Ok(json!({ "video": token }))
    })
}

#[derive(Deserialize)]
struct Creator {
    name: String,
}

#[derive(Deserialize)]
struct Level {
    on: bool,
}

/// 音量をそろえるかどうかを変え、この曲の音源も作り直す。
async fn set_level(State(app): Shared, Url(id): Url<String>, Json(q): Json<Level>) -> Reply {
    let s = app.session(&id).await?;
    let work = move || {
        let mut p = s.project.read().unwrap().clone();
        p.set_level(&store::source_of(&s.id)?, q.on)?;
        project::set_levels_volume(q.on)?;
        {
            let mut now = s.project.write().unwrap();
            (now.audio, now.louder) = (p.audio, p.louder);
        }
        Ok(song_json(&s))
    };
    Ok(Json(aside(work).await?))
}

/// 譜面の作者名を覚える。どの曲にも使う。
async fn set_creator(Json(q): Json<Creator>) -> Reply {
    let work = move || project::set_creator(&q.name).map(|_| json!({ "creator": project::creator() }));
    Ok(Json(aside(work).await?))
}

/// 動画に使うスキンを覚える。
async fn set_skin(head: HeaderMap, body: Bytes) -> Reply {
    let name = file_name(&head, "skin");
    Ok(Json(aside(move || video::set_skin(Some((&name, &body))).map(|_| json!({}))).await?))
}

async fn no_skin() -> Reply {
    Ok(Json(aside(|| video::set_skin(None).map(|_| json!({}))).await?))
}

async fn skin_hit(Url(kind): Url<String>) -> Result<Response, Fail> {
    let found = aside(move || video::skin_sound(&kind)).await?;
    let Some((mime, bytes)) = found else {
        return Err(Fail(StatusCode::NOT_FOUND, "ヒットサウンドがありません".into()));
    };
    Ok(([(header::CONTENT_TYPE, mime)], bytes).into_response())
}

async fn get_video(State(app): Shared, Url(token): Url<String>) -> Result<Response, Fail> {
    let found = app.video.lock().unwrap().clone().filter(|v| v.0 == token);
    let (_, name) = found.context("動画がもうありません。もう一度書き出してください")?;
    let body = aside(|| Ok(std::fs::read(video_file())?)).await?;
    Ok(download(&name, "video/mp4", body))
}

#[derive(Deserialize, Default)]
struct FixForm {
    #[serde(default)]
    map: Option<u32>,
}

fn build_rc_report(s: &Session) -> rc::Report {
    let maps = s.maps.lock().unwrap();
    let p = s.project.read().unwrap();
    let creator = project::creator();
    let ctx = rc::SetContext {
        title: &p.song.title,
        artist: &p.song.artist,
        title_ascii: &p.song.title_ascii,
        artist_ascii: &p.song.artist_ascii,
        creator: &creator,
        has_background: p.background.is_some(),
        audio_ms: p.song.features.duration * 1000.0,
        kiai_start_ms: p.song.kiai.first().map(|k| (k.0 * 1000.0).round() as i32),
    };
    let keys: Vec<(Mode, f64, &str)> =
        maps.iter().map(|e| (e.opt.mode, e.made.stars, e.made.beatmap.version.as_str())).collect();
    let names = crate::osufile::unique_versions(&keys);
    let items: Vec<(u32, &str, f64, &crate::osufile::Beatmap)> = maps
        .iter()
        .zip(names.iter())
        .map(|(e, name)| (e.id, name.as_str(), e.made.stars, &e.made.beatmap))
        .collect();
    let mut report = rc::check_set(&ctx, &items);
    for (e, m) in maps.iter().zip(&mut report.maps) {
        rc::push_loud_gap_findings(&e.made.beatmap, &p.song, &mut m.findings);
    }
    report
}

async fn check_song(State(app): Shared, Url(id): Url<String>) -> Reply {
    let s = app.session(&id).await?;
    let report = aside(move || Ok(build_rc_report(&s))).await?;
    Ok(Json(serde_json::to_value(report).map_err(anyhow::Error::from)?))
}

async fn fix_song(State(app): Shared, Url(id): Url<String>, body: Option<Json<FixForm>>) -> Reply {
    let s = app.session(&id).await?;
    let target_map = body.and_then(|Json(q)| q.map);
    let (actions, v, report) = aside(move || {
        let mut actions = Vec::new();
        {
            let mut maps = s.maps.lock().unwrap();
            let (audio_ms, preview_ms, song_snap, meta_changed) = {
                let mut p = s.project.write().unwrap();
                let audio_ms = p.song.features.duration * 1000.0;
                let kiai = p.song.kiai.first().map(|k| (k.0 * 1000.0).round() as i32);
                let fallback = (audio_ms * 0.35).round() as i32;
                let preview_ms = kiai.unwrap_or(fallback).clamp(0, audio_ms.max(0.0).round() as i32);
                let mut meta_changed = false;
                if target_map.is_none() {
                    let song = &mut p.song;
                    let fixed = rc::fix_ascii(
                        &song.title,
                        &song.artist,
                        &mut song.title_ascii,
                        &mut song.artist_ascii,
                    );
                    if !fixed.is_empty() {
                        meta_changed = true;
                        actions.extend(fixed);
                    }
                }
                (audio_ms, preview_ms, p.song.clone(), meta_changed)
            };
            let keys: Vec<(Mode, f64, &str)> =
                maps.iter().map(|e| (e.opt.mode, e.made.stars, e.made.beatmap.version.as_str())).collect();
            let names = crate::osufile::unique_versions(&keys);
            let mut any_map_changed = false;
            for (e, name) in maps.iter_mut().zip(names) {
                if target_map.is_some_and(|id| id != e.id) {
                    continue;
                }
                let filled = crate::ai::fill_loud_gaps_with_rules(&song_snap, &mut e.made, &e.opt);
                if !filled.is_empty() {
                    any_map_changed = true;
                    let desc: Vec<String> = filled
                        .iter()
                        .map(|(a, b)| format!("{:.1}〜{:.1}秒", *a as f64 / 1000.0, *b as f64 / 1000.0))
                        .collect();
                    actions.push(format!("{name}: 不自然な空白（{}）を曲に合わせて補充", desc.join(", ")));
                }
                let (changed, acts) =
                    rc::fix_map_with_stars(&mut e.made.beatmap, audio_ms, preview_ms, Some(e.made.stars));
                if changed || !filled.is_empty() {
                    any_map_changed = true;
                    e.made.issues = check::problems(&e.made.beatmap, audio_ms);
                    if let Ok(st) = check::stars(&e.made.beatmap) {
                        e.made.stars = st;
                    }
                    for a in acts {
                        actions.push(format!("{name}: {a}"));
                    }
                }
            }
            if meta_changed || any_map_changed {
                maps.sort_by(|a, b| a.opt.mode.cmp(&b.opt.mode).then(a.made.stars.total_cmp(&b.made.stars)));
                s.save(&maps)?;
            }
        }
        let v = view(&s)?;
        let report = build_rc_report(&s);
        Ok((actions, v, report))
    })
    .await?;
    Ok(Json(json!({ "actions": actions, "report": report, "view": v })))
}

async fn osz(State(app): Shared, Url(id): Url<String>) -> Result<Response, Fail> {
    let s = app.session(&id).await?;
    let work = move || {
        let maps = s.maps.lock().unwrap();
        ensure!(!maps.is_empty(), "先に譜面を作ってください");
        s.project.read().unwrap().package(maps.iter().map(|m| &m.made))
    };
    let (name, bytes) = aside(work).await?;
    Ok(download(&name, "application/octet-stream", bytes))
}

/// name という名前で保存させる。
fn download(name: &str, kind: &str, bytes: Vec<u8>) -> Response {
    let quoted: String = name
        .bytes()
        .map(|b| if b.is_ascii_alphanumeric() { (b as char).to_string() } else { format!("%{b:02X}") })
        .collect();
    let head = [
        (header::CONTENT_TYPE, kind.to_string()),
        (header::CONTENT_DISPOSITION, format!("attachment; filename*=UTF-8''{quoted}")),
    ];
    (head, bytes).into_response()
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

fn remote_urls(port: u16) -> Vec<String> {
    let mut ips = Vec::new();
    for probe in ["1.1.1.1:80", "192.168.0.1:80", "10.0.0.1:80", "172.16.0.1:80", "100.100.100.100:80"] {
        let Ok(sock) = UdpSocket::bind("0.0.0.0:0") else { continue };
        if sock.connect(probe).is_ok()
            && let Ok(addr) = sock.local_addr()
            && let IpAddr::V4(ip) = addr.ip()
            && !ip.is_loopback()
            && !ip.is_unspecified()
            && !ips.contains(&ip)
        {
            ips.push(ip);
        }
    }
    ips.into_iter().map(|ip| format!("http://{ip}:{port}/")).collect()
}

pub fn serve(port: u16, open: bool, local: bool, device: Device) -> Result<()> {
    let bind_ip = if local { "127.0.0.1" } else { "0.0.0.0" };
    let url = format!("http://127.0.0.1:{port}/");
    let urls = if local { vec![] } else { remote_urls(port) };
    let show = |url: &str| {
        if open {
            open_browser(url);
        }
    };
    tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build()?.block_on(async {
        let listener = match tokio::net::TcpListener::bind((bind_ip, port)).await {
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
        let _ = std::fs::remove_file(video_file());
        println!("{url} で開いています。この黒い画面を閉じると終了します");
        if !urls.is_empty() {
            println!("別端末から開く: {}", urls.join(" / "));
        }
        show(&url);
        axum::serve(listener, app(device, local, urls).into_make_service_with_connect_info::<SocketAddr>())
            .await?;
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

    #[test]
    fn latin_names_follow_until_edited_by_hand() {
        let (mut name, mut latin) = ("ねこ".to_string(), romanize("ねこ"));
        let auto = latin.clone();
        set_name(&mut name, &mut latin, "いぬ", &auto);
        assert_eq!((&*name, &*latin), ("いぬ", &*romanize("いぬ")));
        set_name(&mut name, &mut latin, "いぬ", "My Dog");
        set_name(&mut name, &mut latin, "ねこ", "My Dog");
        assert_eq!((&*name, &*latin), ("ねこ", "My Dog"));
        // 空にすると自動に戻る。名前は空にできない
        set_name(&mut name, &mut latin, " ", "");
        assert_eq!((&*name, &*latin), ("ねこ", &*romanize("ねこ")));
    }

    fn req_with(
        uri: &str,
        peer: &str,
        host: &str,
        origin: Option<&str>,
        fetch_site: Option<&str>,
    ) -> Request {
        let mut b = Request::builder().uri(uri).header(header::HOST, host);
        if let Some(o) = origin {
            b = b.header(header::ORIGIN, o);
        }
        if let Some(s) = fetch_site {
            b = b.header("sec-fetch-site", s);
        }
        let mut q = b.body(axum::body::Body::empty()).unwrap();
        q.extensions_mut().insert(ConnectInfo(peer.parse::<SocketAddr>().unwrap()));
        q
    }

    #[test]
    fn access_policy_checks_peer_host_origin_and_cross_site() {
        // LAN・Tailscale 端末から同じオリジンで開ける
        assert!(is_allowed(
            false,
            &req_with(
                "/api/status",
                "192.168.0.50:54321",
                "192.168.0.251:7270",
                Some("http://192.168.0.251:7270"),
                Some("same-origin")
            )
        ));
        assert!(is_allowed(
            false,
            &req_with("/api/songs", "100.84.10.2:1234", "100.84.163.62:7270", None, None)
        ));
        assert!(is_allowed(
            false,
            &req_with(
                "/api/status",
                "[::ffff:192.168.0.50]:54321",
                "my-pc.tail123.ts.net:7270",
                Some("http://my-pc.tail123.ts.net:7270"),
                None
            )
        ));
        assert!(is_allowed(false, &req_with("/", "127.0.0.1:5000", "[::1]:7270", None, Some("cross-site"))));
        // 外部 IP・DNS リバインディング・クロスサイト API 呼び出しは拒否
        assert!(!is_allowed(
            false,
            &req_with("/api/status", "8.8.8.8:1234", "192.168.0.251:7270", None, None)
        ));
        assert!(!is_allowed(
            false,
            &req_with("/api/status", "127.0.0.1:5000", "evil.com:7270", Some("http://evil.com:7270"), None)
        ));
        assert!(!is_allowed(
            false,
            &req_with("/api/songs", "192.168.0.50:5000", "192.168.0.251:7270", Some("http://evil.com"), None)
        ));
        assert!(!is_allowed(
            false,
            &req_with("/api/songs", "192.168.0.50:5000", "192.168.0.251:7270", None, Some("cross-site"))
        ));
        // --local 指定時はループバックのみ許可
        assert!(is_allowed(
            true,
            &req_with("/api/status", "127.0.0.1:5000", "127.0.0.1:7270", Some("http://127.0.0.1:7270"), None)
        ));
        assert!(!is_allowed(
            true,
            &req_with("/api/status", "192.168.0.50:5000", "192.168.0.251:7270", None, None)
        ));
        assert!(!is_allowed(
            true,
            &req_with("/api/status", "127.0.0.1:5000", "192.168.0.251:7270", None, None)
        ));
    }
}
