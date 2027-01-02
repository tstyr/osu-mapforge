//! ONNX Runtime でモデルを動かす。GPU は DirectML、なければ CPU。

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::{Context, Result, anyhow, bail};
use half::f16;
use ort::ep;
use ort::memory::{AllocationDevice, Allocator, AllocatorType, MemoryInfo, MemoryType};
use ort::session::{IoBinding, Session};
use ort::value::Tensor;

use super::decode::{MAX_TOKENS, Rules, WINDOW};
use super::gpu::{self, Gpu};
use super::mel::{BANDS, FRAMES, Mel};
use super::setup::{dir, model_dir};
use super::tokens::Ruleset;

const LAYERS: usize = 12;
const HEADS: usize = 12;
const HEAD_DIM: usize = 64;
const NEG_MASK: f16 = f16::from_f32_const(-1e4);
const ZERO_MASK: f16 = f16::from_f32_const(0.0);

/// GPU でまとめて計算する難易度の数の上限。メモリと速度のバランスから 3 までにする。
pub const MAX_BATCH: usize = 3;

/// GPU で使う大きさの段階: (一度に読む前置きの長さ, 覚えておける単語の数)。
/// DirectML は入力の長さが途中で変わると、以後ずっと毎回準備をやり直して倍以上遅くなる。
/// そこで長さを固定したものを段階ごとに用意し、窓に合う最小のものを使う。
const SIZES: [(usize, usize); 4] = [(512, 640), (1024, 1280), (1536, 1792), (MAX_TOKENS, MAX_TOKENS)];
/// バッチ推論用の段階。(512, 640) は1つ目の窓で必ずあふれるため省き、生成分の余裕を持たせる。
const BATCH_SIZES: [(usize, usize); 4] = [(896, 1152), (1024, 1408), (1536, 1920), (MAX_TOKENS, MAX_TOKENS)];

const GPU_ENCODER: &[u8] = include_bytes!("../../assets/ai/encoder_gpu.onnx");
const GPU_STD: &[u8] = include_bytes!("../../assets/ai/decoder_gpu.onnx");
const GPU_STD_PREFILL: &[u8] = include_bytes!("../../assets/ai/decoder_prefill.onnx");
const GPU_FULL: &[u8] = include_bytes!("../../assets/ai/mania/decoder_gpu.onnx");
const GPU_FULL_PREFILL: &[u8] = include_bytes!("../../assets/ai/mania/decoder_prefill.onnx");

/// 各段階を使う長さと、`Model::probe` の正しい答え（CPU で計算）
type Probes = [(usize, [f32; 10]); 3];
const STD_PROBES: Probes = [
    (100, [-2.96, 2.25, 3.60, 1.58, 3.12, -2.40, 0.68, 2.13, 1.47, 2.14]),
    (900, [-3.16, 2.81, 2.95, 3.64, 2.20, -3.38, 2.87, 2.19, 3.67, 3.84]),
    (1500, [-2.63, 1.97, 4.19, 3.07, 3.71, -1.79, -0.96, 2.91, 2.83, 4.10]),
];

const MANIA_PROBES: Probes = [
    (100, [-1.68, -0.21, 0.42, -0.23, -2.43, -0.42, -1.11, 0.32, -0.65, -1.98]),
    (900, [-0.34, -1.37, -0.16, -1.14, 2.93, -1.11, -0.37, -0.06, -0.32, 2.43]),
    (1500, [-0.61, -1.59, -0.30, -1.71, 1.49, 1.23, -0.97, -0.37, -2.53, -0.17]),
];

const TAIKO_PROBES: Probes = [
    (100, [-1.70, 2.18, -0.33, -1.49, 2.91, -1.31, 1.96, 0.18, -4.39, 0.72]),
    (900, [2.02, -0.79, -0.19, 0.04, 0.66, 1.48, 0.95, -0.19, 0.35, 0.27]),
    (1500, [0.91, 2.75, -0.51, -3.12, 3.09, -0.06, 1.94, -0.26, -0.38, 0.41]),
];

const CATCH_PROBES: Probes = [
    (100, [1.30, 0.65, -3.01, 0.71, -0.36, 1.08, 2.65, 1.94, 3.08, -1.41]),
    (900, [0.61, 2.46, 1.96, 2.14, 0.11, -0.25, 4.94, 4.30, 2.86, 0.53]),
    (1500, [0.23, 1.44, -0.57, 4.68, 1.94, -1.16, -0.02, 5.88, 4.29, 0.53]),
];

fn probes(rules: Ruleset) -> &'static Probes {
    match rules {
        Ruleset::Std => &STD_PROBES,
        Ruleset::Taiko => &TAIKO_PROBES,
        Ruleset::Catch => &CATCH_PROBES,
        Ruleset::Mania => &MANIA_PROBES,
    }
}

/// どこで動かすか
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Device {
    #[default]
    Auto,
    Gpu(i32),
    Cpu,
}

static ENV: Mutex<Option<ort::environment::Environment>> = Mutex::new(None);

/// Windows 付属の DirectML.dll は古い。先に自分の方を読み込んでおくと、そちらが使われる。
/// ONNX Runtime より前でないと効かないので、CPU で動かすときも読む（失敗しても CPU には影響しない）。
fn load_directml() -> Result<(), String> {
    #[cfg(windows)]
    {
        use windows::Win32::System::LibraryLoader::LoadLibraryW;
        let dll = std::path::absolute(dir().join("DirectML.dll")).map_err(|e| e.to_string())?;
        // SAFETY: 絶対パスの DLL を読むだけ。以後ずっと使うので解放しない
        unsafe { LoadLibraryW(&windows::core::HSTRING::from(dll.as_os_str())) }.map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn environment(gpu: bool) -> Result<ort::environment::Environment> {
    static DIRECTML: OnceLock<Result<(), String>> = OnceLock::new();
    let mut env = ENV.lock().unwrap();
    if let (true, Err(e)) = (gpu, DIRECTML.get_or_init(load_directml)) {
        bail!("DirectML.dll を読み込めません: {e}");
    }
    if env.is_none() {
        let made = ort::init_from(dir().join(super::setup::RUNTIME))
            .map_err(|e| {
                anyhow!(
                    "onnxruntime.dll を読み込めません。Visual C++ 再頒布可能パッケージ \
                     (https://aka.ms/vs/17/release/vc_redist.x64.exe) を入れると直ることがあります: {e}"
                )
            })?
            .with_telemetry(false)
            .build()?;
        *env = Some(made);
    }
    Ok(env.clone().unwrap())
}

fn ensure_graph(dir: &Path, name: &'static str, want: &[u8]) -> Result<&'static str> {
    let path = dir.join(name);
    if std::fs::read(&path).ok().as_deref() != Some(want) {
        let tmp = dir.join(format!("{name}.tmp"));
        std::fs::write(&tmp, want)?;
        std::fs::rename(&tmp, &path)?;
    }
    Ok(name)
}

fn ensure_gpu_graphs(dir: &Path, rules: Ruleset) -> Result<(&'static str, &'static str)> {
    let (step, prefill) = match rules {
        Ruleset::Std => (GPU_STD, GPU_STD_PREFILL),
        _ => (GPU_FULL, GPU_FULL_PREFILL),
    };
    Ok((ensure_graph(dir, "decoder_gpu.onnx", step)?, ensure_graph(dir, "decoder_prefill.onnx", prefill)?))
}

fn session(dir: &Path, file: &str, gpu: Option<&Gpu>, fixed: &[(&str, usize)]) -> Result<Session> {
    let bad = |e: ort::Error<_>| anyhow!("{e}");
    let mut b = Session::builder(&environment(gpu.is_some())?)?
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

/// GPU で毎回テンソルを作り直さずに使い回す固定・可変バッファ
struct GpuState {
    _pos_m: Tensor<i64>,
    _mask_m: Tensor<f16>,
    _widx_m: Tensor<i64>,
    _last_o: Tensor<i64>,
    ids_m: Tensor<i64>,
    last_m: Tensor<i64>,
    tok_o: Tensor<i64>,
    pos_o: Tensor<i64>,
    mask_o: Tensor<f16>,
    widx_o: Tensor<i64>,
    logits_m: Tensor<f32>,
    logits_o: Tensor<f32>,
    vocab: usize,
}

impl GpuState {
    fn new(
        many: &mut (Session, IoBinding),
        one: &mut (Session, IoBinding),
        batch: usize,
        prompt: usize,
        cache: usize,
        vocab: usize,
    ) -> Result<Self> {
        let cpu_alloc = Allocator::new(&one.0, cpu()?)?;
        let mut logits_m = Tensor::<f32>::new(&cpu_alloc, [batch, 1, vocab])?;
        let mut logits_o = Tensor::<f32>::new(&cpu_alloc, [batch, 1, vocab])?;
        many.1.bind_output("logits", &mut logits_m)?;
        one.1.bind_output("logits", &mut logits_o)?;

        let pos: Vec<i64> = (0..batch).flat_map(|_| 0..prompt as i64).collect();
        let mut mask = vec![NEG_MASK; batch * prompt * cache];
        for b in 0..batch {
            for i in 0..prompt {
                mask[(b * prompt + i) * cache..][..=i.min(cache - 1)].fill(ZERO_MASK);
            }
        }
        let mut widx = Vec::with_capacity(batch * HEADS * prompt * HEAD_DIM);
        for _ in 0..batch * HEADS {
            for i in 0..prompt {
                widx.extend(std::iter::repeat_n(i as i64, HEAD_DIM));
            }
        }
        let pos_m = Tensor::from_array(([batch, prompt], pos))?;
        let mask_m = Tensor::from_array(([batch, 1, prompt, cache], mask))?;
        let widx_m = Tensor::from_array(([batch, HEADS, prompt, HEAD_DIM], widx))?;
        many.1.bind_input("pos", &pos_m)?;
        many.1.bind_input("attn_mask", &mask_m)?;
        many.1.bind_input("write_idx", &widx_m)?;

        let last_o_vec: Vec<i64> = (0..batch).flat_map(|b| [b as i64, 0]).collect();
        let last_o = Tensor::from_array(([batch, 2], last_o_vec))?;
        one.1.bind_input("last", &last_o)?;

        Ok(Self {
            _pos_m: pos_m,
            _mask_m: mask_m,
            _widx_m: widx_m,
            _last_o: last_o,
            ids_m: Tensor::from_array(([batch, prompt], vec![0i64; batch * prompt]))?,
            last_m: Tensor::from_array(([batch, 2], vec![0i64; batch * 2]))?,
            tok_o: Tensor::from_array(([batch, 1], vec![0i64; batch]))?,
            pos_o: Tensor::from_array(([batch, 1], vec![0i64; batch]))?,
            mask_o: Tensor::from_array(([batch, 1, 1, cache], vec![NEG_MASK; batch * cache]))?,
            widx_o: Tensor::from_array(([batch, HEADS, 1, HEAD_DIM], vec![0i64; batch * HEADS * HEAD_DIM]))?,
            logits_m,
            logits_o,
            vocab,
        })
    }
}

/// 前置きをまとめて読む側と、1語ずつ進む側。覚えた内容 (cache) は共有する。
struct Decoder {
    batch: usize,
    /// GPU では前置きをこの長さまで詰め物で延ばし、1つの DmlFusedNode に融合されたグラフを使う。
    /// CPU では None（元の GroupQueryAttention を使う）。
    prompt: Option<usize>,
    cache: usize,
    many: (Session, IoBinding),
    one: (Session, IoBinding),
    gpu_state: Option<GpuState>,
}

impl Decoder {
    fn new(
        dir: &Path,
        rules: Ruleset,
        gpu: Option<&Gpu>,
        cross: &[Tensor<f16>],
        size: (usize, usize),
        batch: usize,
    ) -> Result<Self> {
        let (prompt, cache) = size;
        let (many, one) = match gpu {
            Some(_) => {
                let (step, prefill) = ensure_gpu_graphs(dir, rules)?;
                (
                    session(dir, prefill, gpu, &[("batch", batch), ("seq", prompt), ("cache", cache)])?,
                    session(dir, step, gpu, &[("batch", batch), ("seq", 1), ("cache", cache)])?,
                )
            }
            None => {
                assert_eq!(batch, 1);
                let file = "decoder.onnx";
                (session(dir, file, None, &[])?, session(dir, file, None, &[("seq", 1)])?)
            }
        };
        let mut past = tensors(&one, gpu, &[batch, HEADS, cache, HEAD_DIM])?;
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
            if gpu.is_none() {
                io.bind_output_to_device("logits", &cpu()?)?;
            }
            Ok((s, io))
        };
        let (mut many, mut one) = (bind(many)?, bind(one)?);
        let gpu_state = match gpu {
            Some(_) => Some(GpuState::new(&mut many, &mut one, batch, prompt, cache, rules.vocab().size)?),
            None => None,
        };
        Ok(Self { batch, prompt: gpu.map(|_| prompt), cache, many, one, gpu_state })
    }

    /// 1件の start 番目から始まる ids を読ませて、次の単語の得点を返す。
    fn read(&mut self, ids: &[i64], start: usize) -> Result<Vec<f32>> {
        assert_eq!(self.batch, 1);
        if self.prompt.is_some() {
            return Ok(self.read_gpu_slice(&[ids], &[start])?.to_vec());
        }
        let single = start > 0;
        assert!(!single || ids.len() == 1);
        let n = ids.len();
        let last = n - 1;
        let (s, io) = if single { &mut self.one } else { &mut self.many };
        let pos: Vec<i64> = (start as i64..(start + n) as i64).collect();
        io.bind_input("ids", &Tensor::from_array(([1, n], ids.to_vec()))?)?;
        io.bind_input("pos", &Tensor::from_array(([1, n], pos))?)?;
        io.bind_input("last", &Tensor::from_array(([1], vec![last as i64]))?)?;
        io.bind_input("past_len", &Tensor::from_array(([1], vec![(start + last) as i32]))?)?;
        io.bind_input("total_len", &Tensor::from_array(([1], vec![(start + n) as i32]))?)?;
        let out = s.run_binding(io)?;
        Ok(out["logits"].try_extract_tensor::<f32>()?.1.to_vec())
    }

    /// GPU 側で `batch` 件をまとめて読み、出力バッファへの直接スライスを返す。
    /// start が全部 0 なら前置き (`many`)、1つでも > 0 なら1語ずつ (`one`)。
    /// 終わった行は `ids = &[0], start = usize::MAX` を渡す。
    fn read_gpu_slice(&mut self, ids: &[&[i64]], starts: &[usize]) -> Result<&mut [f32]> {
        let b_n = self.batch;
        assert_eq!(ids.len(), b_n);
        assert_eq!(starts.len(), b_n);
        let n = self.prompt.unwrap();
        let cache = self.cache;
        let g = self.gpu_state.as_mut().unwrap();
        let single = starts.iter().any(|&s| s > 0);
        if !single {
            {
                let buf = g.ids_m.extract_tensor_mut().1;
                buf.fill(0);
                for (b, row) in ids.iter().enumerate() {
                    let len = row.len().min(n);
                    buf[b * n..b * n + len].copy_from_slice(&row[..len]);
                }
            }
            {
                let lbuf = g.last_m.extract_tensor_mut().1;
                for (b, row) in ids.iter().enumerate() {
                    lbuf[2 * b] = b as i64;
                    lbuf[2 * b + 1] = row.len().min(n).saturating_sub(1) as i64;
                }
            }
            let (s, io) = &mut self.many;
            io.bind_input("ids", &g.ids_m)?;
            io.bind_input("last", &g.last_m)?;
            let _ = s.run_binding(io)?;
            Ok(g.logits_m.extract_tensor_mut().1)
        } else {
            {
                let tbuf = g.tok_o.extract_tensor_mut().1;
                let pbuf = g.pos_o.extract_tensor_mut().1;
                let mbuf = g.mask_o.extract_tensor_mut().1;
                let wbuf = g.widx_o.extract_tensor_mut().1;
                for b in 0..b_n {
                    let rm = &mut mbuf[b * cache..(b + 1) * cache];
                    let rw = &mut wbuf[b * HEADS * HEAD_DIM..(b + 1) * HEADS * HEAD_DIM];
                    if starts[b] == usize::MAX {
                        // 終了した行は末尾の空き場所へ書き、先頭1つだけ見えるようにして NaN を防ぐ
                        tbuf[b] = 0;
                        pbuf[b] = 0;
                        rm.fill(NEG_MASK);
                        rm[0] = ZERO_MASK;
                        rw.fill((cache - 1) as i64);
                    } else {
                        let st = starts[b];
                        tbuf[b] = ids[b][0];
                        pbuf[b] = st as i64;
                        let keep = (st + 1).min(cache);
                        rm[..keep].fill(ZERO_MASK);
                        rm[keep..].fill(NEG_MASK);
                        rw.fill(st as i64);
                    }
                }
            }
            let (s, io) = &mut self.one;
            io.bind_input("ids", &g.tok_o)?;
            io.bind_input("pos", &g.pos_o)?;
            io.bind_input("attn_mask", &g.mask_o)?;
            io.bind_input("write_idx", &g.widx_o)?;
            let _ = s.run_binding(io)?;
            Ok(g.logits_o.extract_tensor_mut().1)
        }
    }
}

pub struct Model {
    /// 立てると、途中でもやめる
    pub stop: Arc<AtomicBool>,
    /// 動かしている最中に計算が失敗した。作り直すまで使わない方がよい
    pub broken: bool,
    pub rules: Ruleset,
    dir: std::path::PathBuf,
    gpu: Option<Gpu>,
    mel: Mel,
    encoder: (Session, IoBinding),
    cross: Vec<Tensor<f16>>,
    /// SIZES の各段階（batch = 1）。必要になったときに作る
    decoders: [Option<Decoder>; SIZES.len()],
    /// batch >= 2 の各段階。メモリを使いすぎないよう最大2つだけ保持する（tier 3 は単独で保持）。
    batch_size: usize,
    batch_decoders: Vec<(usize, Decoder)>,
    /// 答え合わせが済んだ段階
    checked: [bool; SIZES.len()],
    /// メモリが足りなかったことがある。以後は1段階だけを置く
    tight: bool,
}

impl Model {
    pub fn open(rules: Ruleset, device: Device, log: &dyn Fn(&str)) -> Result<Self> {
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
            return Self::load(rules, None);
        };
        match Self::load(rules, Some(g.clone())).and_then(|mut m| m.self_test(1).map(|_| m)) {
            Ok(m) => {
                log(&format!("GPUで動かします: {}", g.name));
                Ok(m)
            }
            Err(e) if device == Device::Auto => {
                log(&format!("{} では動かせないので、CPUに切り替えます（遅くなります）: {e:#}", g.name));
                Self::load(rules, None)
            }
            Err(e) => Err(e),
        }
    }

    fn load(rules: Ruleset, gpu: Option<Gpu>) -> Result<Self> {
        let dir = &model_dir(rules);
        let g = gpu.as_ref();
        let mel = Mel::new(&std::fs::read(dir.join("mel.bin"))?)?;
        let enc_file = match g {
            Some(_) => ensure_graph(dir, "encoder_gpu.onnx", GPU_ENCODER)?,
            None => "encoder.onnx",
        };
        let s = session(dir, enc_file, g, &[])?;
        let mut cross = if g.is_some() {
            let place =
                MemoryInfo::new(AllocationDevice::DIRECTML, 0, AllocatorType::Device, MemoryType::Default)?;
            let from = Allocator::new(&s, place)?;
            (0..LAYERS * 2)
                .map(|i| {
                    let shape =
                        if i % 2 == 0 { [1, HEADS, HEAD_DIM, 1024] } else { [1, HEADS, 1024, HEAD_DIM] };
                    Ok(Tensor::new(&from, shape.to_vec())?)
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            tensors(&s, g, &[1, 1024, 768])?
        };
        let mut io = s.create_binding()?;
        for (name, v) in names("cross", "k", "v").zip(&mut cross) {
            io.bind_output(name, v)?;
        }
        let m = Self {
            stop: Arc::default(),
            broken: false,
            rules,
            dir: dir.to_path_buf(),
            gpu,
            mel,
            encoder: (s, io),
            cross,
            decoders: Default::default(),
            batch_size: 0,
            batch_decoders: vec![],
            checked: Default::default(),
            tight: false,
        };
        Ok(m)
    }

    /// 決まった入力の答えを、CPU で出しておいた値と比べる。GPU やドライバによっては、
    /// エラーを出さずに間違った値を返すことがあるので、譜面を作り始める前に見つける。
    /// sizes は確かめる段階の数。戻り値は最大のずれ。
    pub fn self_test(&mut self, sizes: usize) -> Result<f32> {
        (0..sizes.min(3)).try_fold(0f32, |worst, i| Ok(worst.max(self.check(i)?)))
    }

    fn check(&mut self, i: usize) -> Result<f32> {
        let (n, base_want) = probes(self.rules)[i];
        let want: Vec<f32> = if self.gpu.is_some() && self.dir.join("custom").is_file() {
            Self::load(self.rules, None)?.probe(n)?
        } else {
            base_want.to_vec()
        };
        let mut worst = 0f32;
        for (a, b) in self.probe(n)?.iter().zip(want) {
            if a.is_nan() || (a - b).abs() > 1.0 {
                bail!(
                    "計算結果が正しくありません（{a:.2}、正しくは {b:.2}）。ドライバを更新すると直ることがあります"
                );
            }
            worst = worst.max((a - b).abs());
        }
        self.checked[i] = true;
        Ok(worst)
    }

    /// 一定間隔の打音と n 語を与え、まとめ読みと1語読みの後の得点をいくつか抜き出す（平均との差）。
    fn probe(&mut self, n: usize) -> Result<Vec<f32>> {
        let click = |i: usize| if i % 8000 < 400 { ((i % 40) as f32 / 20.0 - 1.0) * 0.8 } else { 0.0 };
        self.listen(&(0..WINDOW).map(click).collect::<Vec<_>>())?;
        let ids: Vec<i64> = (0..n as i64).map(|i| i * 37 % 4000 + 5).collect();
        let d = self.decoder(n)?;
        let mut out = vec![];
        for l in [d.read(&ids, 0)?, d.read(&[1234], n)?] {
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

    pub fn on_gpu(&self) -> bool {
        self.gpu.is_some()
    }

    pub fn device(&self) -> &str {
        self.gpu.as_ref().map_or("CPU", |g| &g.name)
    }

    /// 長さ n に使う段階。
    fn size_for(&self, n: usize) -> usize {
        // CPU では大きさで速さが変わらないので、いちばん大きいもの1つで済ませる
        let fits = |i: &usize| self.gpu.is_some() && n <= SIZES[*i].0;
        let i = (0..SIZES.len()).find(fits).unwrap_or(SIZES.len() - 1);
        // メモリが足りないときは、窓のたびに作り直さないよう、もうある大きいものを使う
        let had = (i..SIZES.len()).find(|j| self.tight && self.decoders[*j].is_some());
        had.unwrap_or(i)
    }

    /// batch >= 2 用の段階。生成分の余裕を持たせ、不要な段階の組み直しを避ける。
    fn size_for_batch(&self, n: usize, headroom: usize) -> usize {
        let need = n + headroom;
        (0..BATCH_SIZES.len())
            .find(|&i| n <= BATCH_SIZES[i].0 && need <= BATCH_SIZES[i].1)
            .or_else(|| (0..BATCH_SIZES.len()).find(|&i| n <= BATCH_SIZES[i].0))
            .unwrap_or(BATCH_SIZES.len() - 1)
    }

    /// 長さ n まで扱える最小の Decoder (batch = 1)。
    fn decoder(&mut self, n: usize) -> Result<&mut Decoder> {
        let i = self.size_for(n);
        if self.decoders[i].is_none() {
            // バッチ側と両方置くとVRAMが足りなくなるので、先に片付ける
            self.batch_decoders.clear();
            if self.tight || i == SIZES.len() - 1 {
                self.decoders = Default::default();
            }
            let new = || Decoder::new(&self.dir, self.rules, self.gpu.as_ref(), &self.cross, SIZES[i], 1);
            let made = new().or_else(|_| {
                // メモリが足りないのかもしれない。ほかの段階を片付けてもう一度
                self.tight = true;
                self.batch_decoders.clear();
                self.decoders = Default::default();
                new()
            });
            self.decoders[i] = Some(made.context("モデルを置くメモリを確保できません")?);
        }
        Ok(self.decoders[i].as_mut().unwrap())
    }

    fn batch_decoder(&mut self, tier: usize, batch: usize) -> Result<&mut Decoder> {
        if self.batch_size != batch {
            self.batch_decoders.clear();
            self.batch_size = batch;
        }
        // VRAM を食うので batch = 1 側とは同時に持たない
        self.decoders = Default::default();
        if let Some(pos) = self.batch_decoders.iter().position(|(t, _)| *t == tier) {
            let entry = self.batch_decoders.remove(pos);
            self.batch_decoders.push(entry);
            return Ok(&mut self.batch_decoders.last_mut().unwrap().1);
        }
        // 最大段階 (2560) や tight 時だけ単独で置き、通常は2つまで同時に保持して再ビルドを防ぐ
        let solo = BATCH_SIZES.len() - 1;
        let keep = if self.tight || tier == solo { 0 } else { 1 };
        while self.batch_decoders.len() > keep {
            self.batch_decoders.remove(0);
        }
        if self.batch_decoders.iter().any(|(t, _)| *t == solo) {
            self.batch_decoders.clear();
        }
        let new =
            || Decoder::new(&self.dir, self.rules, self.gpu.as_ref(), &self.cross, BATCH_SIZES[tier], batch);
        let made = new()
            .or_else(|_| {
                self.tight = true;
                self.batch_decoders.clear();
                new()
            })
            .context("モデルを置くメモリを確保できません")?;
        self.batch_decoders.push((tier, made));
        Ok(&mut self.batch_decoders.last_mut().unwrap().1)
    }

    fn listen(&mut self, x: &[f32]) -> Result<()> {
        let (s, io) = &mut self.encoder;
        io.bind_input("mel", &Tensor::from_array(([1, BANDS, FRAMES], self.mel.run(x)))?)?;
        s.run_binding(io)?;
        io.synchronize_outputs()?; // 別のセッションが読む前に、書き終わるのを待つ
        Ok(())
    }

    /// 音 x を聴いた状態で、長さ n に使う Decoder を返す。heard は、もう x を聴かせてあるか。
    /// 初めて使う段階は、先に答え合わせをする。
    fn ready(&mut self, n: usize, x: &[f32], mut heard: bool) -> Result<&mut Decoder> {
        let i = self.size_for(n);
        if self.on_gpu() && !self.checked[i] && i < 3 {
            self.check(i)?;
            heard = false; // 答え合わせでは別の音を聴かせている
        }
        if !heard {
            self.listen(x)?;
        }
        self.decoder(n)
    }

    /// 1つの窓の続きを書く。pick は得点から次の単語を選ぶ。
    pub fn write(
        &mut self,
        audio: &[f32],
        prompt: &[i64],
        rules: Rules,
        pick: impl FnMut(&mut [f32]) -> i64,
    ) -> Result<Vec<i64>> {
        let got = self.write_on(audio, prompt, rules, pick);
        self.broken |= got.is_err() && !self.stop.load(Relaxed);
        got
    }

    /// 同じ音・同じ窓の続きを、複数まとめて書く（GPU かつ 2〜MAX_BATCH 件のときにまとめて計算）。
    pub fn write_batch(
        &mut self,
        audio: &[f32],
        prompts: &[&[i64]],
        rules: Rules,
        mut pick: impl FnMut(usize, &mut [f32]) -> i64,
    ) -> Result<Vec<Vec<i64>>> {
        if !self.on_gpu() || prompts.len() <= 1 || prompts.len() > MAX_BATCH {
            return prompts
                .iter()
                .enumerate()
                .map(|(i, p)| self.write(audio, p, rules, |l| pick(i, l)))
                .collect();
        }
        let got = self.write_batch_on(audio, prompts, rules, pick);
        self.broken |= got.is_err() && !self.stop.load(Relaxed);
        got
    }

    fn write_batch_on(
        &mut self,
        audio: &[f32],
        prompts: &[&[i64]],
        rules: Rules,
        mut pick: impl FnMut(usize, &mut [f32]) -> i64,
    ) -> Result<Vec<Vec<i64>>> {
        let b_n = prompts.len();
        let mut x = audio[..audio.len().min(WINDOW)].to_vec();
        x.resize(WINDOW, 0.0);
        let stop = self.stop.clone();
        let mut all: Vec<Vec<i64>> = prompts.iter().map(|p| p.to_vec()).collect();
        let mut done = vec![false; b_n];

        let dev = self.device().to_string();
        let max_len = all.iter().map(Vec::len).max().unwrap_or(0);
        let headroom = if rules.first { 750 } else { 220 };
        let mut tier = self.size_for_batch(max_len, headroom);
        self.listen(&x)?;
        let mut d = self.batch_decoder(tier, b_n)?;
        let vocab = d.gpu_state.as_ref().unwrap().vocab;
        let mut cur_cache = d.cache;
        let refs: Vec<&[i64]> = all.iter().map(Vec::as_slice).collect();
        let starts = vec![0usize; b_n];
        let mut logits = d.read_gpu_slice(&refs, &starts)?;

        while (0..b_n).any(|b| !done[b] && all[b].len() < MAX_TOKENS) {
            if stop.load(Relaxed) {
                bail!("中止しました");
            }
            let mut need_bump = false;
            for b in 0..b_n {
                if done[b] {
                    continue;
                }
                let row = &mut logits[b * vocab..(b + 1) * vocab];
                if row.iter().any(|v| v.is_nan()) {
                    bail!("{dev} の計算が途中で壊れました");
                }
                let t = pick(b, row);
                all[b].push(t);
                if rules.ends(t) || all[b].len() >= MAX_TOKENS {
                    done[b] = true;
                } else if all[b].len() > cur_cache {
                    need_bump = true;
                }
            }
            if done.iter().all(|&f| f) {
                break;
            }
            if need_bump {
                let next_max =
                    all.iter().zip(&done).filter(|&(_, &f)| !f).map(|(v, _)| v.len()).max().unwrap();
                tier = self.size_for_batch(next_max, 220);
                d = self.batch_decoder(tier, b_n)?;
                cur_cache = d.cache;
                let refs: Vec<&[i64]> =
                    (0..b_n).map(|b| if done[b] { &[0i64][..] } else { all[b].as_slice() }).collect();
                logits = d.read_gpu_slice(&refs, &vec![0usize; b_n])?;
            } else {
                let mut toks = [0i64; MAX_BATCH];
                let mut next_starts = [0usize; MAX_BATCH];
                for b in 0..b_n {
                    toks[b] = *all[b].last().unwrap();
                    next_starts[b] = if done[b] { usize::MAX } else { all[b].len() - 1 };
                }
                let refs: Vec<&[i64]> = toks[..b_n].iter().map(std::slice::from_ref).collect();
                logits = d.read_gpu_slice(&refs, &next_starts[..b_n])?;
            }
        }
        Ok(all.into_iter().zip(prompts).map(|(mut v, p)| v.split_off(p.len())).collect())
    }

    fn write_on(
        &mut self,
        audio: &[f32],
        prompt: &[i64],
        rules: Rules,
        mut pick: impl FnMut(&mut [f32]) -> i64,
    ) -> Result<Vec<i64>> {
        let mut x = audio[..audio.len().min(WINDOW)].to_vec();
        x.resize(WINDOW, 0.0);
        let stop = self.stop.clone();
        let mut all = prompt.to_vec();
        let mut d = self.ready(all.len(), &x, false)?;
        let mut logits = d.read(&all, 0)?;
        while all.len() < MAX_TOKENS {
            if stop.load(Relaxed) {
                bail!("中止しました");
            }
            if logits.iter().any(|v| v.is_nan()) {
                bail!("{} の計算が途中で壊れました", self.device());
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
                d = self.ready(all.len(), &x, true)?;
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
        for rules in Ruleset::ALL {
            if super::super::setup::ready(rules) {
                answers(rules);
            }
        }
    }

    fn answers(rules: Ruleset) {
        let mut m = Model::load(rules, None).unwrap();
        for (n, _) in probes(rules) {
            println!("{n} {:.2?}", m.probe(*n).unwrap());
        }
        println!("CPU のずれ {}", m.self_test(9).unwrap());
        let all = gpu::list();
        let Some(g) = gpu::best(&all) else { return };
        let mut m = Model::load(rules, Some(g.clone())).unwrap();
        println!("{} のずれ {}", g.name, m.self_test(9).unwrap());

        // 1語ずつ進めて段階の境目まで来たときの得点は、次の段階でまとめて読んだ得点と同じはず
        let ids: Vec<i64> = (0..700).map(|i| i * 37 % 1000 + 1500).collect();
        let (mut n, mut seen) = (500, vec![]);
        let rules = Rules { first: true, last: true };
        m.write(&[], &ids[..n], rules, |l| {
            seen.push(l.to_vec());
            n += 1;
            if n < 650 { ids[n - 1] } else { crate::ai::tokens::EOS }
        })
        .unwrap();
        let small = SIZES[0].1;
        let whole = m.decoder(small).unwrap().read(&ids[..small], 0).unwrap();
        let off = seen[small - 500].iter().zip(&whole).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        println!("段階の境目での差 {off}");
        assert!(seen.len() == 150 && off < 1.5, "{off}");

        // メモリが足りないとき: 大きい段階を1つだけ置き、短い窓にも使い回して、答えも変わらない
        (m.tight, m.decoders) = (true, Default::default());
        m.check(2).unwrap();
        m.check(0).unwrap();
        assert_eq!(m.decoders.each_ref().map(Option::is_some), [false, false, true, false]);
    }
}
