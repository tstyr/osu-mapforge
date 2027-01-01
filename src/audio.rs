//! 音声の読み込みと、.osz に入れる音声の用意。

use std::io::Cursor;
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
use symphonia::core::io::{MediaSource, MediaSourceStream};
use symphonia::core::meta::{StandardTag, StandardVisualKey, Visual};

use crate::loudness;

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

/// これより大きい埋め込み画像は使わない
const COVER_LIMIT: usize = 20 << 20;

/// ジャケットに使う順（小さいほど先）。表紙、指定なし、その他の絵、アイコンの順
fn cover_rank(usage: Option<StandardVisualKey>) -> u8 {
    use StandardVisualKey::{FileIcon, FrontCover, Other, OtherIcon};
    match usage {
        Some(FrontCover) => 0,
        None | Some(Other) => 1,
        Some(FileIcon | OtherIcon) => 3,
        Some(_) => 2,
    }
}

fn pick_cover<'a>(best: &mut Option<(u8, Vec<u8>)>, visuals: impl Iterator<Item = &'a Visual>) {
    for v in visuals {
        let rank = cover_rank(v.usage);
        if !v.data.is_empty() && v.data.len() <= COVER_LIMIT && best.as_ref().is_none_or(|b| rank < b.0) {
            *best = Some((rank, v.data.to_vec()));
        }
    }
}

/// FLAC は画像の欄が壊れているだけで開けなくなるので、画像を余白扱いにした写しを作る。
/// FLAC でないときや、画像が無いときは None。
fn hide_flac_pictures(mut b: Vec<u8>) -> Option<Vec<u8>> {
    let mut at = 0;
    if b.starts_with(b"ID3") {
        at = 10 + b.get(6..10)?.iter().fold(0, |n, &x| n << 7 | usize::from(x & 0x7f));
    }
    if b.get(at..at.checked_add(4)?)? != b"fLaC" {
        return None;
    }
    at += 4;
    let mut hidden = false;
    while let Some(&[kind, x, y, z]) = b.get(at..at + 4) {
        if kind & 0x7f == 6 {
            b[at] = kind & 0x80 | 1;
            hidden = true;
        }
        if kind & 0x80 != 0 {
            break;
        }
        at += 4 + u32::from_be_bytes([0, x, y, z]) as usize;
    }
    hidden.then_some(b)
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
    let probe = |source: Box<dyn MediaSource>| {
        let mss = MediaSourceStream::new(source, Default::default());
        symphonia::default::get_probe().probe(&hint, mss, Default::default(), Default::default())
    };
    let mut format = match probe(Box::new(file)) {
        Ok(f) => f,
        Err(e) => match std::fs::read(path).ok().and_then(hide_flac_pictures) {
            Some(b) => probe(Box::new(Cursor::new(b))),
            None => Err(e),
        }
        .context(what)?,
    };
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
    let mut cover = None;
    let mut meta = format.metadata();
    // 画像は古い版（ファイル先頭の ID3v2 など）にしか無いことがあるので、全部の版を見る
    while let Some(rev) = meta.current() {
        let per_track = rev.per_track.iter().flat_map(|t| &t.metadata.visuals);
        pick_cover(&mut cover, rev.media.visuals.iter().chain(per_track));
        if meta.pop().is_none() {
            break;
        }
    }
    if let Some(rev) = meta.current() {
        for t in &rev.media.tags {
            match &t.std {
                Some(StandardTag::TrackTitle(s)) => title = Some(s.trim().to_string()),
                Some(StandardTag::Artist(s)) => artist = Some(s.trim().to_string()),
                _ => {}
            }
        }
    }
    let filled = |s: Option<String>| s.filter(|v| !v.is_empty());
    let cover = cover.map(|c| c.1);
    Ok(Audio { rate, channels, title: filled(title), artist: filled(artist), cover, as_is })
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

    /// osu! が読める音声ファイルの (名前, 中身)。音量を louder (dB) 変える。
    /// 変えないなら mp3 と ogg は手を加えず、他は ogg にする。
    pub fn for_osu(&self, src: &Path, louder: f64) -> Result<(String, Vec<u8>)> {
        if let Some(ext) = self.as_is.filter(|_| louder == 0.0) {
            return Ok((format!("audio.{ext}"), std::fs::read(src)?));
        }
        let mut ch: Vec<Vec<f32>> =
            self.channels
                .iter()
                .take(2)
                .map(|c| {
                    if matches!(self.rate, 44100 | 48000) { c.clone() } else { resample(c, self.rate, 44100) }
                })
                .collect();
        let rate = if self.rate == 48000 { 48000 } else { 44100 };
        if louder != 0.0 {
            loudness::apply(&mut ch, rate, louder);
        }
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

    /// FLAC の PICTURE 欄（ID3 の APIC と同じ種類番号を使う）
    fn picture(kind: u32, data: &[u8]) -> Vec<u8> {
        let mut b = kind.to_be_bytes().to_vec();
        b.extend(9u32.to_be_bytes());
        b.extend(b"image/png");
        b.extend([0; 20]);
        b.extend((data.len() as u32).to_be_bytes());
        b.extend(data);
        b
    }

    fn apic(kind: u8, data: &[u8]) -> Vec<u8> {
        let body = [b"\0image/png\0".as_slice(), &[kind, 0], data].concat();
        [b"APIC".as_slice(), &(body.len() as u32).to_be_bytes(), &[0, 0], &body].concat()
    }

    fn id3(frames: &[u8]) -> Vec<u8> {
        let n = frames.len() as u32;
        let size = [21, 14, 7, 0].map(|s| (n >> s & 0x7f) as u8);
        [b"ID3\x03\0\0".as_slice(), &size, frames].concat()
    }

    fn base64(b: &[u8]) -> String {
        const T: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::new();
        for c in b.chunks(3) {
            let n = (0..3).fold(0, |n, i| n << 8 | u32::from(c.get(i).copied().unwrap_or(0)));
            for i in 0..4 {
                out.push(if i <= c.len() { T[(n >> (18 - 6 * i) & 63) as usize] as char } else { '=' });
            }
        }
        out
    }

    #[test]
    fn reads_the_embedded_cover() {
        let dir = std::env::temp_dir().join(format!("mapforge-cover-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        write_wav(&dir.join("a.wav"), 8000, &vec![0.1; 8000 * 6]);
        let wav = std::fs::read(dir.join("a.wav")).unwrap();
        let (front, back) = (b"\x89PNG\r\n\x1a\nfront", b"\x89PNG\r\n\x1a\nback");

        // ID3v2: 後ろに置かれていても表紙を選ぶ
        let tagged = [id3(&[apic(4, back), apic(3, front)].concat()), wav.clone()].concat();
        std::fs::write(dir.join("b.wav"), tagged).unwrap();
        assert_eq!(decode(&dir.join("b.wav")).unwrap().cover.as_deref(), Some(front.as_slice()));

        // 中身の無い APIC があっても曲は読める
        let broken = [id3(b"APIC\0\0\0\x03\0\0\0ab"), wav].concat();
        std::fs::write(dir.join("c.wav"), broken).unwrap();
        assert_eq!(decode(&dir.join("c.wav")).unwrap().cover, None);

        // Vorbis の METADATA_BLOCK_PICTURE
        for (value, want) in [(base64(&picture(3, front)), Some(front.as_slice())), ("AAAA".into(), None)] {
            let mut ogg = vec![];
            let mut enc = vorbis_rs::VorbisEncoderBuilder::new(
                NonZeroU32::new(8000).unwrap(),
                NonZeroU8::new(1).unwrap(),
                &mut ogg,
            )
            .unwrap();
            enc.comment_tag("METADATA_BLOCK_PICTURE", value).unwrap();
            let mut enc = enc.build().unwrap();
            enc.encode_audio_block([vec![0.1f32; 8000 * 6]]).unwrap();
            enc.finish().unwrap();
            std::fs::write(dir.join("d.ogg"), ogg).unwrap();
            assert_eq!(decode(&dir.join("d.ogg")).unwrap().cover.as_deref(), want);
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn hides_only_the_flac_pictures() {
        let flac = b"fLaC\x00\0\0\x01s\x86\0\0\x02pp".to_vec();
        let mut want = flac.clone();
        want[9] = 0x81;
        assert_eq!(hide_flac_pictures(flac), Some(want.clone()));
        assert_eq!(hide_flac_pictures(want), None);
        assert_eq!(hide_flac_pictures(b"RIFF....".to_vec()), None);
        assert_eq!(hide_flac_pictures(b"ID3\x7f\x7f\x7f\x7f\x7f\x7f\x7f".to_vec()), None);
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
        let (name, ogg) = a.for_osu(&dir.join("a.wav"), 0.0).unwrap();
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
