//! AIに必要なものを一度だけ取得する: 実行環境 (ONNX Runtime + DirectML) と、モデルの重み。

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use half::f16;
use serde::Deserialize;
use sha2::{Digest, Sha256};

use super::tokens::Ruleset;
use crate::paths::home;

pub const RUNTIME: &str = if cfg!(windows) { "onnxruntime.dll" } else { "libonnxruntime.so" };

/// DLL は Python 用の配布物に入っているものを使う（NuGet 版は 200MB を超えるため）
const WHEEL: Remote = Remote {
    url: "https://files.pythonhosted.org/packages/88/ea/33814eb0ec96775eda4c1d30b0d86e91d7d2cd0d84c66d3915aef0e06fa3/onnxruntime_directml-1.24.4-cp312-cp312-win_amd64.whl",
    size: 25_111_930,
    sha256: "f2ecb68b7b7b259d2ef3112ae760149f9b5a1e7c0fbb73d539da6250a648a614",
};
const STD_WEIGHTS: Remote = Remote {
    url: "https://huggingface.co/OliBomby/Mapperatorinator-v32/resolve/74f22583400d259bf424819e11027c17933efe54/gamemode=0/model.safetensors",
    size: 865_544_236,
    sha256: "dc60cf15609a1e93bf2280b360f00ba30b833c8e95d088db21babe44e1c4d6e9",
};
const MANIA_WEIGHTS: Remote = Remote {
    url: "https://huggingface.co/OliBomby/Mapperatorinator-v32/resolve/74f22583400d259bf424819e11027c17933efe54/gamemode=3/model.safetensors",
    size: 865_900_700,
    sha256: "3d5d1c2a01ad462bcc99bafaaf44174bc47be099724574b17cd68016be5a863f",
};
const TAIKO_WEIGHTS: Remote = Remote {
    url: "https://huggingface.co/OliBomby/Mapperatorinator-v32/resolve/74f22583400d259bf424819e11027c17933efe54/gamemode=1/model.safetensors",
    size: 865_900_700,
    sha256: "b7f9cfb711fe226327781c71c93f1df6ec071c39f98052bb69a4c644530aeceb",
};
/// catch 専用のものは配られていない。本家と同じく、全部の遊び方で学習したものを使う
const CATCH_WEIGHTS: Remote = Remote {
    url: "https://huggingface.co/OliBomby/Mapperatorinator-v32/resolve/74f22583400d259bf424819e11027c17933efe54/model.safetensors",
    size: 865_900_700,
    sha256: "a79fd39a72f2ae814b397f8b4c991fac0b5faa9fbaca3f8f0df91289b23b9707",
};
const FROM_WHEEL: [(&str, &str); 4] = [
    ("onnxruntime/capi/onnxruntime.dll", "onnxruntime.dll"),
    ("onnxruntime/capi/DirectML.dll", "DirectML.dll"),
    ("onnxruntime/LICENSE", "LICENSE.onnxruntime.txt"),
    ("onnxruntime/ThirdPartyNotices.txt", "ThirdPartyNotices.onnxruntime.txt"),
];
/// 1つのモデルを作る材料
struct Parts {
    weights: Remote,
    graphs: [(&'static str, &'static [u8]); 2],
    /// 重みの詰め直し方
    recipe: &'static str,
    /// できあがりの sha256 が recipe に書いてあるものと違うとき、その値
    sums: &'static [(&'static str, &'static str)],
}
const ENCODER: &[u8] = include_bytes!("../../assets/ai/encoder.onnx");
static STD: Parts = Parts {
    weights: STD_WEIGHTS,
    graphs: [("encoder.onnx", ENCODER), ("decoder.onnx", include_bytes!("../../assets/ai/decoder.onnx"))],
    recipe: include_str!("../../assets/ai/weights.json"),
    sums: &[],
};
// osu! 以外のモデルは、重みの値だけが違う
const FULL: Parts = Parts {
    weights: MANIA_WEIGHTS,
    graphs: [
        ("encoder.onnx", ENCODER),
        ("decoder.onnx", include_bytes!("../../assets/ai/mania/decoder.onnx")),
    ],
    recipe: include_str!("../../assets/ai/mania/weights.json"),
    sums: &[],
};
static MANIA: Parts = FULL;
static TAIKO: Parts = Parts {
    weights: TAIKO_WEIGHTS,
    sums: &[
        ("encoder.bin", "e8680cfb4a04de060ccea3818bb251fc97eb79b0b3d236d956c940ee3d9ff1a0"),
        ("decoder.bin", "e17ce21844bae2639044657e76555cba03df9563ce6dc9a8a05e73f37b1f2719"),
    ],
    ..FULL
};
static CATCH: Parts = Parts {
    weights: CATCH_WEIGHTS,
    sums: &[
        ("encoder.bin", "8c738c5cb12f65a89cd4a4f7f7bddb828da248817cf7754f84ea148ceb338d5e"),
        ("decoder.bin", "73d71c135d05758a296293ffb0ebc61f1becfa3d80ddb9e00b471b3a69ae56df"),
    ],
    ..FULL
};

impl Parts {
    fn targets(&self) -> Result<HashMap<String, Target>> {
        let mut all: HashMap<String, Target> = serde_json::from_str(self.recipe)?;
        for (name, sum) in self.sums {
            all.get_mut(*name).context("recipe にない名前")?.sha256 = sum.to_string();
        }
        Ok(all)
    }
}

fn parts(rules: Ruleset) -> &'static Parts {
    match rules {
        Ruleset::Std => &STD,
        Ruleset::Taiko => &TAIKO,
        Ruleset::Catch => &CATCH,
        Ruleset::Mania => &MANIA,
    }
}

pub(crate) struct Remote {
    pub(crate) url: &'static str,
    pub(crate) size: u64,
    pub(crate) sha256: &'static str,
}

#[derive(Deserialize)]
struct Target {
    size: u64,
    sha256: String,
    tensors: Vec<Piece>,
}

/// .bin の中の1区画。from を part=[i,n] で切って転置したもの、または計算で作る表。
#[derive(Deserialize)]
struct Piece {
    at: u64,
    len: usize,
    from: Option<String>,
    make: Option<String>,
    #[serde(default)]
    part: [usize; 2],
    #[serde(default)]
    t: bool,
    #[serde(default, rename = "as")]
    kind: String,
}

/// 実行環境を置く所
pub fn dir() -> PathBuf {
    home().join("ai")
}

/// モデルを置く所
pub fn model_dir(rules: Ruleset) -> PathBuf {
    match rules {
        Ruleset::Std => dir(),
        _ => dir().join(rules.name()),
    }
}

/// 中身の版。どれかが変わったら入れ直しになる。
fn stamp(rules: Ruleset) -> String {
    let mut h = Sha256::new();
    parts(rules).graphs.iter().for_each(|g| h.update(g.1));
    h.update(parts(rules).recipe);
    parts(rules).sums.iter().for_each(|s| h.update(s.1));
    h.update(WHEEL.sha256);
    hex(&h.finalize())
}

pub fn ready(rules: Ruleset) -> bool {
    use std::sync::LazyLock;
    static STAMPS: LazyLock<[String; 4]> = LazyLock::new(|| Ruleset::ALL.map(stamp));
    let want = &STAMPS[rules as usize];
    let dir = model_dir(rules);
    (dir.join("custom").is_file() || fs::read_to_string(dir.join("ready")).is_ok_and(|s| s == *want))
        && ["encoder.onnx", "decoder.onnx", "encoder.bin", "decoder.bin", "mel.bin"]
            .iter()
            .all(|f| dir.join(f).is_file())
        && FROM_WHEEL.iter().all(|f| self::dir().join(f.1).is_file())
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|v| format!("{v:02x}")).collect()
}

fn go_on(stop: &AtomicBool) -> Result<()> {
    ensure!(!stop.load(Relaxed), "中止しました。もう一度始めると、続きから進みます");
    Ok(())
}

/// 途中で止めても、もう一度呼べば続きから進む。
pub fn setup(rules: Ruleset, stop: &AtomicBool, log: &dyn Fn(&str)) -> Result<()> {
    if ready(rules) {
        log("AIはもう使えます");
        return Ok(());
    }
    if !cfg!(all(windows, target_arch = "x86_64")) {
        bail!("AIの自動導入は 64bit の Windows だけに対応しています");
    }
    let dir = dir();
    fs::create_dir_all(&dir)?;
    // 2つ同時に走ると互いのファイルを壊すので、鍵を取る（終了すれば自動で外れる）
    let lock = File::create(dir.join("lock"))?;
    ensure!(lock.try_lock().is_ok(), "AIの準備は、ほかの mapforge で進行中です");

    let wheel = dir.join("runtime.zip");
    // どの版から取り出したかを残し、版が変わったら入れ替える
    let from = dir.join("runtime");
    let same = fs::read_to_string(&from).is_ok_and(|s| s == WHEEL.sha256);
    if !same || !FROM_WHEEL.iter().all(|f| dir.join(f.1).is_file()) {
        download(&WHEEL, &wheel, "実行環境", stop, log)?;
        let mut z = zip::ZipArchive::new(File::open(&wheel)?)?;
        for (from, to) in FROM_WHEEL {
            write_then_rename(&dir.join(to), |w| Ok(std::io::copy(&mut z.by_name(from)?, w).map(|_| ())?))?;
        }
        drop(z);
        fs::write(&from, WHEEL.sha256)?;
        fs::remove_file(&wheel)?;
    }
    let (dir, parts) = (model_dir(rules), parts(rules));
    fs::create_dir_all(&dir)?;
    for (name, bytes) in parts.graphs {
        fs::write(dir.join(name), bytes)?;
    }
    let targets = parts.targets()?;
    let good = |name: &str, t: &Target| hash(&dir.join(name)).is_ok_and(|h| h == t.sha256);
    let missing: Vec<_> = targets.iter().filter(|(n, t)| !good(n, t)).collect();
    if !missing.is_empty() {
        let raw = dir.join("model.safetensors");
        download(&parts.weights, &raw, "モデル", stop, log)?;
        log("モデルを変換しています");
        for (name, t) in missing {
            go_on(stop)?;
            convert(&raw, &dir.join(name), t)?;
            ensure!(good(name, t), "{name} の変換結果が想定と違います");
        }
        fs::remove_file(&raw)?;
    }
    fs::write(dir.join("ready"), stamp(rules))?;
    log("AIの準備ができました");
    Ok(())
}

fn write_then_rename(to: &Path, fill: impl FnOnce(&mut BufWriter<File>) -> Result<()>) -> Result<()> {
    let tmp = to.with_extension("tmp");
    let run = || -> Result<()> {
        let mut w = BufWriter::with_capacity(1 << 20, File::create(&tmp)?);
        fill(&mut w)?;
        w.into_inner()?.sync_all()?;
        Ok(fs::rename(&tmp, to)?)
    };
    run().inspect_err(|_| {
        let _ = fs::remove_file(&tmp);
    })
}

fn hash(p: &Path) -> Result<String> {
    let (mut f, mut h, mut buf) = (File::open(p)?, Sha256::new(), vec![0; 1 << 20]);
    loop {
        match f.read(&mut buf)? {
            0 => return Ok(hex(&h.finalize())),
            n => h.update(&buf[..n]),
        }
    }
}

pub(crate) fn download(
    r: &Remote,
    to: &Path,
    what: &str,
    stop: &AtomicBool,
    log: &dyn Fn(&str),
) -> Result<()> {
    download_with(r, to, what, stop, Duration::from_secs(30), log)
}

/// quiet: これだけ何も届かなければ、つなぎ直す
fn download_with(
    r: &Remote,
    to: &Path,
    what: &str,
    stop: &AtomicBool,
    quiet: Duration,
    log: &dyn Fn(&str),
) -> Result<()> {
    let part = to.with_extension("part");
    if fs::metadata(to).is_ok_and(|m| m.len() == r.size) {
        if hash(to)? == r.sha256 {
            return Ok(());
        }
        fs::remove_file(to)?; // 置いてある間に壊れた
    }
    let mb = |b: u64| b / 1_000_000;
    let mut fails = 0;
    loop {
        let have = fs::metadata(&part).map_or(0, |m| m.len());
        if have >= r.size {
            break;
        }
        let tell = |n| log(&format!("{what}をダウンロード中 {} / {}MB", mb(n), mb(r.size)));
        match fetch(r, &part, have, stop, quiet, &tell) {
            Ok(()) => {}
            Err(e) => {
                go_on(stop)?;
                let more = fs::metadata(&part).map_or(0, |m| m.len()) > have;
                fails = if more { 1 } else { fails + 1 };
                if fails >= 4 {
                    return Err(e.context(format!(
                        "{what}をダウンロードできません（もう一度実行すると続きから始まります）"
                    )));
                }
                log(&format!("{what}の接続が切れました。つなぎ直しています"));
                for _ in 0..10 << fails {
                    std::thread::sleep(Duration::from_millis(200));
                    go_on(stop)?;
                }
            }
        }
    }
    if hash(&part)? != r.sha256 {
        fs::remove_file(&part)?;
        bail!("{what}のファイルが壊れていました。もう一度実行してください");
    }
    Ok(fs::rename(&part, to)?)
}

fn fetch(
    r: &Remote,
    part: &Path,
    have: u64,
    stop: &AtomicBool,
    quiet: Duration,
    tell: &dyn Fn(u64),
) -> Result<()> {
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .user_agent("mapforge")
        .timeout_resolve(Some(Duration::from_secs(20)))
        .timeout_connect(Some(Duration::from_secs(20)))
        .timeout_recv_response(Some(Duration::from_secs(60)))
        .timeout_per_read(Some(quiet)) // 本体の途中で通信が止まったとき
        .build()
        .into();
    let mut q = agent.get(r.url);
    if have > 0 {
        q = q.header("Range", format!("bytes={have}-"));
    }
    let res = q.call()?;
    let resumed = res.status() == 206;
    let mut f = File::options().create(true).append(resumed).write(true).truncate(!resumed).open(part)?;
    let mut n = if resumed { have } else { 0 };
    let mut body = res.into_body().into_with_config().limit(r.size - n + 1).reader();
    let (mut buf, mut told) = (vec![0; 1 << 18], n);
    tell(n);
    loop {
        go_on(stop)?;
        let k = body.read(&mut buf)?;
        if k == 0 {
            break;
        }
        f.write_all(&buf[..k])?;
        n += k as u64;
        if n - told >= r.size / 50 {
            told = n;
            tell(n);
        }
    }
    ensure!(n >= r.size, "接続が途中で切れました");
    Ok(())
}

#[derive(Deserialize)]
struct Entry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

/// safetensors の重みを、書き出した ONNX が読む並びに詰め直す。
fn convert(raw: &Path, to: &Path, target: &Target) -> Result<()> {
    let mut f = BufReader::new(File::open(raw)?);
    let mut len = [0; 8];
    f.read_exact(&mut len)?;
    let mut head = vec![0; u64::from_le_bytes(len) as usize];
    f.read_exact(&mut head)?;
    let mut index: HashMap<String, serde_json::Value> = serde_json::from_slice(&head)?;
    index.remove("__metadata__");
    let base = 8 + head.len() as u64;
    write_then_rename(to, |w| {
        let mut at = 0;
        for p in &target.tensors {
            ensure!(p.at >= at, "重みの表が並んでいません");
            std::io::copy(&mut std::io::repeat(0).take(p.at - at), w)?;
            let bytes = match (&p.from, p.make.as_deref()) {
                (Some(key), _) => {
                    let e = index.get(key).with_context(|| format!("モデルに {key} がありません"))?;
                    let e = Entry::deserialize(e)?;
                    ensure!(e.dtype == "F32", "{key} の型が {} です", e.dtype);
                    let mut b = vec![0; (e.data_offsets[1] - e.data_offsets[0]) as usize];
                    f.seek(SeekFrom::Start(base + e.data_offsets[0]))?;
                    f.read_exact(&mut b)?;
                    let v: Vec<f32> = b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
                    cut(&v, &e.shape, p)
                }
                (_, Some(make)) => table(make, p.len)?,
                _ => bail!("重みの表が壊れています"),
            };
            ensure!(bytes.len() == p.len, "重みの大きさが違います: {:?}", p.from);
            w.write_all(&bytes)?;
            at = p.at + p.len as u64;
        }
        std::io::copy(&mut std::io::repeat(0).take(target.size - at), w)?;
        Ok(())
    })
}

fn cut(v: &[f32], shape: &[usize], p: &Piece) -> Vec<u8> {
    let n = v.len() / p.part[1].max(1);
    let v = &v[p.part[0] * n..][..n];
    let turned: Vec<f32>;
    let v = if p.t {
        let cols = shape[1];
        turned = (0..cols).flat_map(|c| v.iter().skip(c).step_by(cols).copied()).collect();
        &turned
    } else {
        v
    };
    match p.kind.as_str() {
        "f16" => v.iter().flat_map(|x| f16::from_f32(*x).to_le_bytes()).collect(),
        _ => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
    }
}

/// 学習した値ではなく式で決まる表（回転位置の sin / cos と、ただの連番）
fn table(kind: &str, len: usize) -> Result<Vec<u8>> {
    let wave = |f: fn(f64) -> f64| -> Vec<u8> {
        (0..len / 2)
            .flat_map(|k| {
                let (row, i) = (k / 32, k % 32);
                nearest(f(row as f64 * (1.0 / 10000f64.powf(i as f64 / 32.0)))).to_le_bytes()
            })
            .collect()
    };
    Ok(match kind {
        "cos" => wave(f64::cos),
        "sin" => wave(f64::sin),
        "count" => (0..len as i64 / 8).flat_map(|i| i.to_le_bytes()).collect(),
        _ => bail!("知らない表: {kind}"),
    })
}

/// f16 へ直接丸める（f16::from_f64 は f32 を経由するので、2回丸めた値になることがある）。
fn nearest(x: f64) -> f16 {
    let step = 2f64.powi((x.abs().log2().floor() as i32).max(-14) - 10);
    f16::from_f64((x / step).round_ties_even() * step)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 途中で黙り込むサーバーを相手に: やめると言えばすぐ戻り、続きから再開できる。
    #[test]
    fn a_stalled_download_can_be_stopped() {
        use std::net::TcpListener;
        let server = TcpListener::bind("127.0.0.1:0").unwrap();
        let url: &'static str = format!("http://{}/", server.local_addr().unwrap()).leak();
        std::thread::spawn(move || {
            let mut open = vec![];
            for s in server.incoming() {
                let mut s = s.unwrap();
                let _ = s.read(&mut [0; 2048]);
                let _ = s.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 1000\r\n\r\n0123456789");
                open.push(s); // つないだまま、残りを送らない
            }
        });
        let dir = std::env::temp_dir().join(format!("mapforge-dl-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let r = Remote { url, size: 1000, sha256: "" };
        let stop = std::sync::Arc::new(AtomicBool::new(false));
        let flag = stop.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(300));
            flag.store(true, Relaxed);
        });
        fs::write(dir.join("x"), [0; 1000]).unwrap(); // 大きさだけ合う壊れたものは、取り直す
        let t = std::time::Instant::now();
        let e = download_with(&r, &dir.join("x"), "試験", &stop, Duration::from_millis(500), &|_| {});
        assert!(e.unwrap_err().to_string().contains("中止しました"));
        assert!(t.elapsed() < Duration::from_secs(3), "{:?}", t.elapsed());
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn cuts_and_turns() {
        let v: Vec<f32> = (0..12).map(|x| x as f32).collect();
        let p = Piece { at: 0, len: 0, from: None, make: None, part: [1, 2], t: true, kind: "f32".into() };
        let b = cut(&v, &[4, 3], &p);
        let got: Vec<f32> = b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
        assert_eq!(got, [6.0, 9.0, 7.0, 10.0, 8.0, 11.0]);
    }

    /// 手元に元の重みがあるときだけ: 変換結果が書き出し時の記録と一致するか。
    #[test]
    fn converts_the_real_weights() {
        let Some(raw) = std::env::var_os("MAPFORGE_WEIGHTS") else {
            return;
        };
        // 何の重みかは中身で見分ける
        let sum = hash(Path::new(&raw)).unwrap();
        let rules = Ruleset::ALL.into_iter().find(|r| parts(*r).weights.sha256 == sum).unwrap();
        for (name, t) in &parts(rules).targets().unwrap() {
            let to = std::env::temp_dir().join(format!("mapforge-{}-{name}", std::process::id()));
            convert(Path::new(&raw), &to, t).unwrap();
            assert_eq!(hash(&to).unwrap(), t.sha256, "{name}");
            fs::remove_file(&to).unwrap();
        }
    }
}
