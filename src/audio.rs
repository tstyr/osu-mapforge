//! 音声の読み込みと、.osz に入れる音声の用意。

use std::num::{NonZeroU8, NonZeroU32};
use std::path::Path;
use std::sync::OnceLock;

use anyhow::{Context, Result, bail, ensure};
use rayon::prelude::*;
use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::codecs::audio::well_known::{CODEC_ID_MP3, CODEC_ID_VORBIS};
use symphonia::core::codecs::registry::CodecRegistry;
use symphonia::core::errors::Error;
use symphonia::core::formats::TrackType;
use symphonia::core::formats::probe::Hint;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::StandardTag;

pub struct Audio {
    pub rate: u32,
    pub channels: Vec<Vec<f32>>,
    pub title: Option<String>,
    pub artist: Option<String>,
    /// 埋め込まれたジャケット画像（ファイルの中身そのまま）
    pub cover: Option<Vec<u8>>,
    /// 元のファイルのまま osu! に渡せるときの拡張子
    pub as_is: Option<&'static str>,
}

fn codecs() -> &'static CodecRegistry {
    static R: OnceLock<CodecRegistry> = OnceLock::new();
    R.get_or_init(|| {
        let mut r = CodecRegistry::new();
        symphonia::default::register_enabled_codecs(&mut r);
        r.register_audio_decoder::<symphonia_adapter_libopus::OpusDecoder>();
        r
    })
}

pub fn decode(path: &Path) -> Result<Audio> {
    let file =
        std::fs::File::open(path).with_context(|| format!("ファイルを開けません: {}", path.display()))?;
    const LONGEST: usize = 30 * 60;
    let what = "音声として読めないファイルです。mp3 / ogg / wav / flac / m4a / opus で試してください";
    let mut hint = Hint::new();
    if let Some(e) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(e);
    }
    let mss = MediaSourceStream::new(Box::new(file), Default::default());
    let mut format = symphonia::default::get_probe()
        .probe(&hint, mss, Default::default(), Default::default())
        .context(what)?;
    let container = format.format_info().short_name;
    let track = format.default_track(TrackType::Audio).context(what)?;
    let params = track.codec_params.as_ref().and_then(|p| p.audio()).context(what)?;
    let as_is = match params.codec {
        CODEC_ID_MP3 if container.starts_with("mp") => Some("mp3"),
        CODEC_ID_VORBIS if container == "ogg" => Some("ogg"),
        _ => None,
    };
    let id = track.id;
    let mut decoder = codecs().make_audio_decoder(params, &AudioDecoderOptions::default()).context(what)?;
    let (mut rate, mut channels) = (0, Vec::<Vec<f32>>::new());
    let mut buf: Vec<Vec<f32>> = vec![];
    let (mut last, mut extra) = (0, 0);
    while let Ok(Some(mut packet)) = format.next_packet() {
        if packet.track_id != id {
            continue;
        }
        if container == "ogg" {
            // ページの途中で末尾を切る指示が付くことがある。従うとそこから後が早まっていくので、
            // ffmpeg と同じく、曲の最後のものだけ使う
            extra = std::mem::take(&mut packet.trim_end).get() as usize;
        }
        match decoder.decode(&packet) {
            Ok(a) => {
                let spec = a.spec();
                if rate == 0 {
                    rate = spec.rate();
                    ensure!(
                        (4000..=384_000).contains(&rate),
                        "サンプリング周波数が特殊で読めません ({rate}Hz)"
                    );
                    channels = vec![vec![]; spec.channels().count().max(1)];
                } else if rate != spec.rate() {
                    bail!("途中でサンプリング周波数が変わる音声には対応していません");
                }
                a.copy_to_vecs_planar(&mut buf);
                last = a.frames();
                for (i, c) in channels.iter_mut().enumerate() {
                    if let Some(b) = buf.get(i).or(buf.first()) {
                        c.extend_from_slice(b);
                    }
                }
            }
            // 壊れた所は無音で埋める。詰めると、そこから後の拍が全部ずれてしまう
            Err(Error::DecodeError(_)) => channels.iter_mut().for_each(|c| c.resize(c.len() + last, 0.0)),
            Err(_) => break,
        }
        if channels.first().is_some_and(|c| c.len() > rate as usize * LONGEST) {
            bail!("曲が長すぎます（{}分まで）", LONGEST / 60);
        }
    }
    let len = channels.first().map_or(0, Vec::len).saturating_sub(extra);
    channels.iter_mut().for_each(|c| c.truncate(len));
    if rate == 0 || len == 0 {
        bail!(what);
    }
    if (len as f64) < rate as f64 * 5.0 {
        bail!("曲が短すぎます（5秒以上必要です）");
    }
    let (mut title, mut artist) = (None, None);
    let mut meta = format.metadata();
    if let Some(rev) = meta.skip_to_latest() {
        for t in &rev.media.tags {
            match &t.std {
                Some(StandardTag::TrackTitle(s)) => title = Some(s.trim().to_string()),
                Some(StandardTag::Artist(s)) => artist = Some(s.trim().to_string()),
                _ => {}
            }
        }
    }
    let filled = |s: Option<String>| s.filter(|v| !v.is_empty());
    Ok(Audio { rate, channels, title: filled(title), artist: filled(artist), cover: None, as_is })
}

impl Audio {
    pub fn mono(&self, rate: u32) -> Vec<f32> {
        let n = self.channels.len() as f32;
        let mut m = self.channels[0].clone();
        for c in &self.channels[1..] {
            m.iter_mut().zip(c).for_each(|(a, b)| *a += b);
        }
        m.iter_mut().for_each(|v| *v /= n);
        resample(&m, self.rate, rate)
    }

    /// osu! が読める音声ファイルの (名前, 中身)。mp3 と ogg は手を加えず、他は ogg にする。
    pub fn for_osu(&self, src: &Path) -> Result<(String, Vec<u8>)> {
        if let Some(ext) = self.as_is {
            return Ok((format!("audio.{ext}"), std::fs::read(src)?));
        }
        let ch: Vec<Vec<f32>> =
            self.channels
                .iter()
                .take(2)
                .map(|c| {
                    if matches!(self.rate, 44100 | 48000) { c.clone() } else { resample(c, self.rate, 44100) }
                })
                .collect();
        let rate = if self.rate == 48000 { 48000 } else { 44100 };
        let mut out = vec![];
        let mut enc = vorbis_rs::VorbisEncoderBuilder::new(
            NonZeroU32::new(rate).unwrap(),
            NonZeroU8::new(ch.len() as u8).unwrap(),
            &mut out,
        )?
        .bitrate_management_strategy(vorbis_rs::VorbisBitrateManagementStrategy::QualityVbr {
            target_quality: 0.6,
        })
        .build()?;
        for s in (0..ch[0].len()).step_by(4096) {
            let e = (s + 4096).min(ch[0].len());
            enc.encode_audio_block(ch.iter().map(|c| &c[s..e]).collect::<Vec<_>>())?;
        }
        enc.finish()?;
        Ok(("audio.ogg".into(), out))
    }
}

/// 窓付き sinc による変換。遅れは出ない。
pub fn resample(x: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to {
        return x.to_vec();
    }
    let g = gcd(from, to);
    let (up, down) = ((to / g) as usize, (from / g) as usize);
    let cut = 0.97 * (to as f64 / from as f64).min(1.0);
    let half = (24.0 / cut).ceil() as isize;
    let beta = 9.0;
    let filters: Vec<Vec<f32>> = (0..up)
        .map(|p| {
            let frac = p as f64 / up as f64;
            let mut f: Vec<f64> = (-half..=half)
                .map(|k| {
                    let t = k as f64 - frac;
                    let w = (1.0 - (t / (half as f64 + 1.0)).powi(2)).max(0.0);
                    let a = std::f64::consts::PI * t * cut;
                    (if a.abs() < 1e-9 { 1.0 } else { a.sin() / a }) * bessel(beta * w.sqrt())
                })
                .collect();
            let s: f64 = f.iter().sum();
            f.iter_mut().for_each(|v| *v /= s);
            f.iter().map(|&v| v as f32).collect()
        })
        .collect();
    let n = (x.len() * up).div_ceil(down);
    (0..n)
        .into_par_iter()
        .with_min_len(8192)
        .map(|i| {
            let at = i * down;
            let first = (at / up) as isize - half;
            let f = &filters[at % up];
            let skip = (-first).max(0) as usize;
            let start = (first + skip as isize) as usize;
            let end = ((first + f.len() as isize) as usize).min(x.len());
            if start >= end { 0.0 } else { x[start..end].iter().zip(&f[skip..]).map(|(a, b)| a * b).sum() }
        })
        .collect()
}

fn gcd(a: u32, b: u32) -> u32 {
    if b == 0 { a } else { gcd(b, a % b) }
}

fn bessel(x: f64) -> f64 {
    let (mut s, mut t, mut k) = (1.0, 1.0, 1.0);
    while t > s * 1e-12 {
        t *= (x / (2.0 * k)).powi(2);
        s += t;
        k += 1.0;
    }
    s
}

/// 16bit wav を書く（テストと開発用）。
#[cfg(test)]
pub fn write_wav(path: &Path, rate: u32, x: &[f32]) {
    let n = x.len() as u32 * 2;
    let mut b = vec![];
    b.extend(b"RIFF");
    b.extend((36 + n).to_le_bytes());
    b.extend(b"WAVEfmt \x10\0\0\0\x01\0\x01\0");
    b.extend(rate.to_le_bytes());
    b.extend((rate * 2).to_le_bytes());
    b.extend(b"\x02\0\x10\0data");
    b.extend(n.to_le_bytes());
    b.extend(x.iter().flat_map(|v| ((v.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes()));
    std::fs::write(path, b).unwrap();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resampling_keeps_time_and_level() {
        let tone = |rate: u32| -> Vec<f32> {
            (0..rate).map(|i| (i as f32 / rate as f32 * 440.0 * std::f32::consts::TAU).sin()).collect()
        };
        for (a, b) in [(44100, 22050), (48000, 22050), (44100, 16000), (8000, 22050)] {
            let (y, want) = (resample(&tone(a), a, b), tone(b));
            let err = y[500..b as usize - 500]
                .iter()
                .zip(&want[500..])
                .map(|(p, q)| (p - q).abs())
                .fold(0.0, f32::max);
            assert!(err < 2e-3, "{a}->{b}: {err}");
        }
    }

    #[test]
    fn ogg_keeps_the_timing() {
        let dir = std::env::temp_dir().join(format!("mapforge-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut x = vec![0.0f32; 44100 * 6];
        for k in 0..11 {
            for i in 0..400 {
                x[k * 22050 + 5000 + i] = (i as f32 * 0.3).sin() * (1.0 - i as f32 / 400.0);
            }
        }
        write_wav(&dir.join("a.wav"), 44100, &x);
        let a = decode(&dir.join("a.wav")).unwrap();
        let (name, ogg) = a.for_osu(&dir.join("a.wav")).unwrap();
        assert_eq!(name, "audio.ogg");
        std::fs::write(dir.join("b.ogg"), ogg).unwrap();
        let b = decode(&dir.join("b.ogg")).unwrap();
        assert_eq!((b.as_is, b.channels[0].len()), (Some("ogg"), x.len()));
        let corr = |lag: isize| -> f32 {
            (20000..200000).map(|i| x[i] * b.channels[0][(i as isize + lag) as usize]).sum()
        };
        let best = (-60..60).max_by(|&p, &q| corr(p).total_cmp(&corr(q))).unwrap();
        assert_eq!(best, 0);
        assert!(decode(&dir.join("none.mp3")).is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }
}
