//! モデルに見せる音の絵（メルスペクトログラム）。

use std::sync::Arc;

use anyhow::{Result, ensure};
use realfft::{RealFftPlanner, RealToComplex};

use super::decode::WINDOW;

pub const BANDS: usize = 128;
pub const FRAMES: usize = WINDOW / HOP + 1;
const N: usize = 1024;
const HOP: usize = 128;

pub struct Mel {
    /// 帯ごとの (最初の周波数番号, 重み)
    bands: Vec<(usize, Vec<f32>)>,
    fade: Vec<f32>,
    fft: Arc<dyn RealToComplex<f32>>,
}

impl Mel {
    /// weights は 513×128 の f32（リトルエンディアン）
    pub fn new(weights: &[u8]) -> Result<Self> {
        let (rows, _) = weights.as_chunks::<4>();
        ensure!(rows.len() == (N / 2 + 1) * BANDS, "mel.bin の大きさが違います");
        let bands = (0..BANDS)
            .map(|b| {
                let col: Vec<f32> =
                    rows.iter().skip(b).step_by(BANDS).map(|v| f32::from_le_bytes(*v)).collect();
                let first = col.iter().position(|v| *v != 0.0).unwrap_or(0);
                let end = col.iter().rposition(|v| *v != 0.0).map_or(first, |i| i + 1);
                (first, col[first..end].to_vec())
            })
            .collect();
        let fade = (0..N).map(|i| 0.5 - 0.5 * (std::f32::consts::TAU * i as f32 / N as f32).cos()).collect();
        Ok(Self { bands, fade, fft: RealFftPlanner::new().plan_fft_forward(N) })
    }

    /// WINDOW サンプル → BANDS×FRAMES
    pub fn run(&self, x: &[f32]) -> Vec<f32> {
        assert_eq!(x.len(), WINDOW);
        let half = N / 2;
        // 端は折り返して埋める
        let mut padded: Vec<f32> = x[1..=half].iter().rev().copied().collect();
        padded.extend_from_slice(x);
        padded.extend(x[WINDOW - half - 1..WINDOW - 1].iter().rev());
        let mut out = vec![0.0; BANDS * FRAMES];
        let (mut buf, mut spec) = (self.fft.make_input_vec(), self.fft.make_output_vec());
        let mut scratch = self.fft.make_scratch_vec();
        for t in 0..FRAMES {
            for (b, (v, w)) in buf.iter_mut().zip(padded[t * HOP..].iter().zip(&self.fade)) {
                *b = v * w;
            }
            self.fft.process_with_scratch(&mut buf, &mut spec, &mut scratch).expect("長さは固定");
            for (b, (first, w)) in self.bands.iter().enumerate() {
                let sum: f32 = spec[*first..].iter().zip(w).map(|(c, w)| c.norm_sqr() * w).sum();
                out[b * FRAMES + t] = sum.ln_1p();
            }
        }
        out
    }
}
