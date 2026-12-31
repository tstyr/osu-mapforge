//! ONNX Runtime でモデルを動かす。GPU は DirectML、なければ CPU。

use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, anyhow, bail};
use half::f16;
use ort::ep;
use ort::memory::{AllocationDevice, Allocator, AllocatorType, MemoryInfo, MemoryType};
use ort::session::{IoBinding, Session};
use ort::value::Tensor;

use super::decode::{MAX_TOKENS, Rules, WINDOW};
use super::gpu::{self, Gpu};
use super::mel::{BANDS, FRAMES, Mel};
use super::tokens::VOCAB;

const LAYERS: usize = 12;
/// GPU で使う大きさの段階: (一度に読む前置きの長さ, 覚えておける単語の数)。
/// DirectML は入力の長さが途中で変わると、以後ずっと毎回準備をやり直して倍以上遅くなる。
/// そこで長さを固定したものを段階ごとに用意し、窓に合う最小のものを使う。
const SIZES: [(usize, usize); 3] = [(512, 640), (1024, 1280), (MAX_TOKENS, MAX_TOKENS)];

/// `Model::probe` の正しい答え（CPU で計算）
const EXPECT: [f32; 10] = [-2.96, 2.25, 3.60, 1.58, 3.12, -2.40, 0.68, 2.13, 1.47, 2.14];

/// どこで動かすか
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Device {
    #[default]
    Auto,
    Gpu(i32),
    Cpu,
}

static ENV: Mutex<Option<ort::environment::Environment>> = Mutex::new(None);

fn environment(dir: &Path) -> Result<ort::environment::Environment> {
    let mut env = ENV.lock().unwrap();
    if env.is_none() {
        // Windows 付属の DirectML.dll は古い。先に自分の方を読み込んでおくと、そちらが使われる
        #[cfg(windows)]
        // SAFETY: 絶対パスの DLL を読むだけ。以後ずっと使うので解放しない
        unsafe {
            use windows::Win32::System::LibraryLoader::LoadLibraryW;
            let dll = std::path::absolute(dir.join("DirectML.dll"))?;
            LoadLibraryW(&windows::core::HSTRING::from(dll.as_os_str()))
                .context("DirectML.dll を読み込めません")?;
        }
        let made = ort::init_from(dir.join(super::setup::RUNTIME))
            .map_err(|e| anyhow!("ONNX Runtime を読み込めません: {e}"))?
            .with_telemetry(false)
            .build()?;
        *env = Some(made);
    }
    Ok(env.clone().unwrap())
}

fn session(dir: &Path, file: &str, gpu: Option<&Gpu>, fixed: &[(&str, usize)]) -> Result<Session> {
    let bad = |e: ort::Error<_>| anyhow!("{e}");
    let mut b = Session::builder(&environment(dir)?)?
        .with_log_level(ort::logging::LogLevel::Error)
        .map_err(bad)?
        .with_parallel_execution(false)
        .map_err(bad)?
        .with_memory_pattern(false)
        .map_err(bad)?;
    for (name, n) in fixed {
        b = b.with_dimension_override(name, *n as i64).map_err(bad)?;
    }
    if let Some(g) = gpu {
        let dml = ep::DirectML::default().with_device_id(g.id).build().error_on_failure();
        b = b.with_execution_providers([dml]).map_err(bad)?;
    }
    Ok(b.commit_from_file(dir.join(file))?)
}

fn cpu() -> Result<MemoryInfo<'static>> {
    Ok(MemoryInfo::new(AllocationDevice::CPU, 0, AllocatorType::Device, MemoryType::Default)?)
}

fn tensors(s: &Session, gpu: Option<&Gpu>, shape: &[usize]) -> Result<Vec<Tensor<f16>>> {
    let place = match gpu {
        Some(_) => {
            MemoryInfo::new(AllocationDevice::DIRECTML, 0, AllocatorType::Device, MemoryType::Default)?
        }
        None => cpu()?,
    };
    let from = Allocator::new(s, place)?;
    (0..LAYERS * 2).map(|_| Ok(Tensor::new(&from, shape.to_vec())?)).collect()
}

fn names(head: &str, a: &str, b: &str) -> impl Iterator<Item = String> {
    (0..LAYERS).flat_map(move |i| [format!("{head}_{a}{i}"), format!("{head}_{b}{i}")])
}

/// 前置きをまとめて読む側と、1語ずつ進む側。覚えた内容 (cache) は共有する。
struct Decoder {
    /// GPU では前置きをこの長さまで詰め物で延ばす。CPU では None（延ばすと遅くなるだけ）
    prompt: Option<usize>,
    cache: usize,
    many: (Session, IoBinding),
    one: (Session, IoBinding),
}

impl Decoder {
    fn new(dir: &Path, gpu: Option<&Gpu>, cross: &[Tensor<f16>], size: (usize, usize)) -> Result<Self> {
        let (prompt, cache) = size;
        let file = "decoder.onnx";
        let (many, one) = match gpu {
            Some(_) => (
                session(dir, file, gpu, &[("seq", prompt), ("cache", cache)])?,
                session(dir, file, gpu, &[("seq", 1), ("cache", cache)])?,
            ),
            None => (session(dir, file, None, &[])?, session(dir, file, None, &[("seq", 1)])?),
        };
        let mut past = tensors(&one, gpu, &[1, 12, cache, 64])?;
        let mut bind = |s: Session| -> Result<(Session, IoBinding)> {
            let mut io = s.create_binding()?;
            for (name, v) in names("cross", "k", "v").zip(cross) {
                io.bind_input(name, v)?;
            }
            // 同じ場所を入力と出力に割り当てて、書き足していく
            for ((i, o), v) in names("past", "k", "v").zip(names("present", "k", "v")).zip(&mut past) {
                io.bind_input(i, v)?;
                io.bind_output(o, v)?;
            }
            io.bind_output_to_device("logits", &cpu()?)?;
            Ok((s, io))
        };
        Ok(Self { prompt: gpu.map(|_| prompt), cache, many: bind(many)?, one: bind(one)? })
    }

    /// start 番目から始まる ids を読ませて、次の単語の得点を返す。
    fn read(&mut self, ids: &[i64], start: usize) -> Result<Vec<f32>> {
        let single = start > 0;
        assert!(!single || ids.len() == 1);
        let n = if single { 1 } else { self.prompt.unwrap_or(ids.len()) };
        let mut padded = ids.to_vec();
        padded.resize(n, 0);
        let last = ids.len() - 1;
        // GPU の1語ずつの側は、この値が変わるだけでも準備をやり直してしまうので上限で固定する
        let total = if single && self.prompt.is_some() { self.cache } else { start + n };
        let (s, io) = if single { &mut self.one } else { &mut self.many };
        let pos: Vec<i64> = (start as i64..(start + n) as i64).collect();
        io.bind_input("ids", &Tensor::from_array(([1, n], padded))?)?;
        io.bind_input("pos", &Tensor::from_array(([1, n], pos))?)?;
        io.bind_input("last", &Tensor::from_array(([1], vec![last as i64]))?)?;
        io.bind_input("past_len", &Tensor::from_array(([1], vec![(start + last) as i32]))?)?;
        io.bind_input("total_len", &Tensor::from_array(([1], vec![total as i32]))?)?;
        let out = s.run_binding(io)?;
        let logits = out["logits"].try_extract_tensor::<f32>()?.1;
        Ok(logits[..VOCAB].to_vec())
    }
}

pub struct Model {
    /// 立てると、次の窓に進む前にやめる
    pub stop: Arc<AtomicBool>,
    dir: std::path::PathBuf,
    gpu: Option<Gpu>,
    mel: Mel,
    encoder: (Session, IoBinding),
    cross: Vec<Tensor<f16>>,
    /// SIZES の各段階。必要になったときに作る
    decoders: [Option<Decoder>; SIZES.len()],
}

impl Model {
    pub fn open(dir: &Path, device: Device, log: &dyn Fn(&str)) -> Result<Self> {
        let all = gpu::list();
        let gpu = match device {
            Device::Cpu => None,
            Device::Auto => gpu::best(&all).cloned(),
            Device::Gpu(id) => match all.iter().find(|g| g.id == id) {
                Some(g) => Some(g.clone()),
                None => bail!("GPU {id} はありません（mapforge gpus で番号を確認できます）"),
            },
        };
        let Some(g) = gpu else {
            log("CPUで動かします（GPUより数倍遅くなります）");
            return Self::load(dir, None);
        };
        match Self::load(dir, Some(g.clone())).and_then(Self::checked) {
            Ok(m) => {
                log(&format!("GPUで動かします: {}", g.name));
                Ok(m)
            }
            Err(e) if device == Device::Auto => {
                log(&format!("{} では動かせないので、CPUに切り替えます（遅くなります）: {e:#}", g.name));
                Self::load(dir, None)
            }
            Err(e) => Err(e),
        }
    }

    fn load(dir: &Path, gpu: Option<Gpu>) -> Result<Self> {
        let g = gpu.as_ref();
        let mel = Mel::new(&std::fs::read(dir.join("mel.bin"))?)?;
        let s = session(dir, "encoder.onnx", g, &[])?;
        let mut cross = tensors(&s, g, &[1, 1024, 768])?;
        let mut io = s.create_binding()?;
        for (name, v) in names("cross", "k", "v").zip(&mut cross) {
            io.bind_output(name, v)?;
        }
        let m = Self {
            stop: Arc::default(),
            dir: dir.to_path_buf(),
            gpu,
            mel,
            encoder: (s, io),
            cross,
            decoders: Default::default(),
        };
        Ok(m)
    }

    /// 決まった入力の答えを、CPU で出しておいた値と比べる。GPU やドライバによっては、
    /// エラーを出さずに間違った値を返すことがあるので、譜面を作り始める前に見つける。
    fn checked(mut self) -> Result<Self> {
        let got = self.probe()?;
        let off = got.iter().zip(&EXPECT).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        // NaN のときも通さない
        if got.iter().any(|v| v.is_nan()) || off > 1.0 {
            bail!("計算結果が正しくありません（ずれ {off:.1}）。ドライバを更新すると直ることがあります");
        }
        Ok(self)
    }

    /// 一定間隔の打音を聴かせ、まとめ読みと1語読みの後の得点をいくつか抜き出す（平均との差）。
    fn probe(&mut self) -> Result<Vec<f32>> {
        let click = |i: usize| if i % 8000 < 400 { ((i % 40) as f32 / 20.0 - 1.0) * 0.8 } else { 0.0 };
        self.listen(&(0..WINDOW).map(click).collect::<Vec<_>>())?;
        let ids: Vec<i64> = (0..100).map(|i| i * 37 % 4000 + 5).collect();
        let d = self.decoder(ids.len())?;
        let mut out = vec![];
        for l in [d.read(&ids, 0)?, d.read(&[1234], ids.len())?] {
            let mean = l.iter().sum::<f32>() / l.len() as f32;
            out.extend(l.iter().skip(7).step_by(1000).map(|v| v - mean));
        }
        Ok(out)
    }

    /// 1秒に書ける単語の数。
    pub fn speed(&mut self) -> Result<f64> {
        let d = self.decoder(1)?;
        d.read(&[1], 0)?;
        let t = std::time::Instant::now();
        for i in 1..200 {
            d.read(&[1], i)?;
        }
        Ok(199.0 / t.elapsed().as_secs_f64())
    }

    pub fn device(&self) -> &str {
        self.gpu.as_ref().map_or("CPU", |g| &g.name)
    }

    /// 長さ n まで扱える最小の Decoder。
    fn decoder(&mut self, n: usize) -> Result<&mut Decoder> {
        // CPU では大きさで速さが変わらないので、いちばん大きいもの1つで済ませる
        let fits = |i: &usize| self.gpu.is_some() && n <= SIZES[*i].0;
        let i = (0..SIZES.len()).find(fits).unwrap_or(SIZES.len() - 1);
        let d = &mut self.decoders[i];
        if d.is_none() {
            let made = Decoder::new(&self.dir, self.gpu.as_ref(), &self.cross, SIZES[i]);
            *d = Some(made.context("モデルを置くメモリを確保できません")?);
        }
        Ok(d.as_mut().unwrap())
    }

    fn listen(&mut self, x: &[f32]) -> Result<()> {
        let (s, io) = &mut self.encoder;
        io.bind_input("mel", &Tensor::from_array(([1, BANDS, FRAMES], self.mel.run(x)))?)?;
        s.run_binding(io)?;
        io.synchronize_outputs()?; // 別のセッションが読む前に、書き終わるのを待つ
        Ok(())
    }

    /// 1つの窓の続きを書く。pick は得点から次の単語を選ぶ。
    pub fn write(
        &mut self,
        audio: &[f32],
        prompt: &[i64],
        rules: Rules,
        mut pick: impl FnMut(&mut [f32]) -> i64,
    ) -> Result<Vec<i64>> {
        let mut x = audio[..audio.len().min(WINDOW)].to_vec();
        x.resize(WINDOW, 0.0);
        self.listen(&x)?;
        let mut all = prompt.to_vec();
        let mut d = self.decoder(all.len())?;
        let mut logits = d.read(&all, 0)?;
        while all.len() < MAX_TOKENS {
            if logits[0].is_nan() {
                bail!("{} の計算が途中で壊れました。--cpu を付けると動くことがあります", self.device());
            }
            let t = pick(&mut logits);
            all.push(t);
            if rules.ends(t) {
                break;
            }
            logits = if all.len() <= d.cache {
                d.read(&[t], all.len() - 1)?
            } else {
                // 入りきらなくなったので、1つ大きいもので最初から読み直す
                d = self.decoder(all.len())?;
                d.read(&all, 0)?
            };
        }
        Ok(all.split_off(prompt.len()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// モデルを入れてある PC でだけ動く。GPU があればそちらも確かめる。EXPECT を作り直すときは表示された値を写す。
    #[test]
    fn gives_the_expected_answer() {
        if !super::super::setup::ready() {
            return;
        }
        let mut m = Model::load(&super::super::setup::dir(), None).unwrap();
        println!("{:.2?}", m.probe().unwrap());
        m.checked().unwrap();
        if let Some(g) = gpu::best(&gpu::list()) {
            let mut m = Model::load(&super::super::setup::dir(), Some(g.clone())).unwrap();
            println!("{:.2?} {}", m.probe().unwrap(), g.name);
            m.checked().unwrap();
        }
    }
}
