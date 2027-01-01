//! 譜面の背景画像。

use std::io::Cursor;

use anyhow::{Context, Result, ensure};
use image::codecs::jpeg::JpegEncoder;
use image::imageops::FilterType;
use image::metadata::Orientation;
use image::{
    DynamicImage, ExtendedColorType, ImageDecoder, ImageFormat, ImageReader, Limits, RgbImage, Rgba,
};

/// 受け付ける入力の大きさ
const INPUT_LIMIT: usize = 20 << 20;
/// 画素数の上限（8000x6000 まで入る）
const PIXEL_LIMIT: u64 = 50_000_000;
/// 展開した画像が使ってよいメモリ
const MEMORY_LIMIT: u64 = 256 << 20;
/// これより大きい PNG は、寸法が合っていても JPEG にする
const PNG_LIMIT: usize = 4 << 20;
/// 出力の最大寸法
const WIDTH: u32 = 1920;
const HEIGHT: u32 = 1080;

/// 画像を、osu! が読める形と手ごろな大きさに整える。戻り値は .osz の中の (名前, 中身)。
pub fn prepare(raw: &[u8]) -> Result<(String, Vec<u8>)> {
    const UNREADABLE: &str =
        "背景画像として読めないファイルです。JPEG / PNG / WebP / BMP / GIF で試してください";
    ensure!(raw.len() <= INPUT_LIMIT, "背景画像が大きすぎます（{}MBまで）", INPUT_LIMIT >> 20);
    let mut reader = ImageReader::new(Cursor::new(raw)).with_guessed_format().context(UNREADABLE)?;
    let format = reader.format().context(UNREADABLE)?;
    let mut limits = Limits::default();
    limits.max_alloc = Some(MEMORY_LIMIT);
    reader.limits(limits);
    let mut decoder = reader.into_decoder().context(UNREADABLE)?;
    let (w, h) = decoder.dimensions();
    ensure!(
        u64::from(w) * u64::from(h) <= PIXEL_LIMIT && decoder.total_bytes() <= MEMORY_LIMIT,
        "背景画像の画素数が多すぎます（{w}x{h}）"
    );
    let orientation = decoder.orientation().unwrap_or(Orientation::NoTransforms);
    // CMYK の JPEG は読めないソフトがあるので、そのまま渡さない
    let cmyk = decoder.original_color_type() == ExtendedColorType::Cmyk8;
    // 途中で切れたファイルを見つけるため、そのまま使うときも最後まで展開する
    let mut img = DynamicImage::from_decoder(decoder).context(UNREADABLE)?;

    let turned = orientation != Orientation::NoTransforms;
    let ext = match format {
        ImageFormat::Jpeg if !cmyk => Some("jpg"),
        ImageFormat::Png if raw.len() <= PNG_LIMIT => Some("png"),
        _ => None,
    };
    if let Some(ext) = ext.filter(|_| !turned && w <= WIDTH && h <= HEIGHT) {
        return Ok((format!("background.{ext}"), raw.to_vec()));
    }

    img.apply_orientation(orientation);
    let mut rgb = on_black(img);
    if rgb.width() > WIDTH || rgb.height() > HEIGHT {
        rgb = DynamicImage::ImageRgb8(rgb).resize(WIDTH, HEIGHT, FilterType::Lanczos3).into_rgb8();
    }
    let mut out = vec![];
    JpegEncoder::new_with_quality(&mut out, 90).encode_image(&rgb).context("背景画像を書き出せません")?;
    Ok(("background.jpg".into(), out))
}

/// 透明な所は黒にする。ただ透明度を捨てると、隠れていた色が出てしまう。
fn on_black(img: DynamicImage) -> RgbImage {
    if !img.color().has_alpha() {
        return img.into_rgb8();
    }
    let rgba = img.into_rgba8();
    RgbImage::from_fn(rgba.width(), rgba.height(), |x, y| {
        let Rgba([r, g, b, a]) = *rgba.get_pixel(x, y);
        image::Rgb([r, g, b].map(|c| (u16::from(c) * u16::from(a) / 255) as u8))
    })
}

#[cfg(test)]
mod tests {
    use image::{GenericImageView, Rgb, RgbaImage};

    use super::*;

    fn encoded(w: u32, h: u32, format: ImageFormat) -> Vec<u8> {
        let img = RgbImage::from_fn(w, h, |x, _| if x < w / 2 { Rgb([200, 0, 0]) } else { Rgb([0, 0, 200]) });
        let mut out = Cursor::new(vec![]);
        img.write_to(&mut out, format).unwrap();
        out.into_inner()
    }

    fn size(data: &[u8]) -> (u32, u32) {
        image::load_from_memory(data).unwrap().dimensions()
    }

    #[test]
    fn passes_small_jpeg_and_png_through() {
        for (format, name) in [(ImageFormat::Jpeg, "background.jpg"), (ImageFormat::Png, "background.png")] {
            let raw = encoded(1920, 1080, format);
            assert_eq!(prepare(&raw).unwrap(), (name.to_string(), raw));
        }
    }

    #[test]
    fn converts_and_shrinks_the_rest() {
        for format in [ImageFormat::WebP, ImageFormat::Bmp, ImageFormat::Gif] {
            let (name, out) = prepare(&encoded(64, 48, format)).unwrap();
            assert_eq!((name.as_str(), size(&out)), ("background.jpg", (64, 48)), "{format:?}");
        }
        for (from, to) in
            [((3840, 2160), (1920, 1080)), ((3000, 3000), (1080, 1080)), ((4000, 100), (1920, 48))]
        {
            let (name, out) = prepare(&encoded(from.0, from.1, ImageFormat::Png)).unwrap();
            assert_eq!((name.as_str(), size(&out)), ("background.jpg", to));
        }
    }

    #[test]
    fn respects_the_exif_orientation() {
        let mut raw = encoded(80, 40, ImageFormat::Jpeg);
        // 「時計回りに90度回して表示」の EXIF を先頭に差し込む
        let exif =
            b"\xff\xe1\0\x22Exif\0\0MM\0\x2a\0\0\0\x08\0\x01\x01\x12\0\x03\0\0\0\x01\0\x06\0\0\0\0\0\0";
        raw.splice(2..2, exif.iter().copied());
        let (name, out) = prepare(&raw).unwrap();
        assert_eq!((name.as_str(), size(&out)), ("background.jpg", (40, 80)));
        let img = image::load_from_memory(&out).unwrap().into_rgb8();
        assert!(img.get_pixel(20, 10)[0] > 150 && img.get_pixel(20, 70)[2] > 150);
    }

    #[test]
    fn transparency_becomes_black() {
        let img = RgbaImage::from_pixel(2000, 8, Rgba([255, 255, 255, 0]));
        let mut png = Cursor::new(vec![]);
        img.write_to(&mut png, ImageFormat::Png).unwrap();
        let (_, out) = prepare(png.get_ref()).unwrap();
        assert!(image::load_from_memory(&out).unwrap().into_rgb8().pixels().all(|p| p.0 == [0; 3]));
    }

    #[test]
    fn rejects_broken_and_huge_inputs() {
        let err = |raw: &[u8]| prepare(raw).unwrap_err().to_string();
        assert!(err(b"").contains("読めない"));
        assert!(err(b"not an image").contains("読めない"));
        let png = encoded(100, 100, ImageFormat::Png);
        assert!(err(&png[..png.len() / 2]).contains("読めない"));
        assert!(err(&vec![0; INPUT_LIMIT + 1]).contains("大きすぎます"));
        // 見出しだけで 10000x10000 を名乗る BMP は、展開する前に断る
        let mut bmp = encoded(1, 1, ImageFormat::Bmp);
        bmp[18..22].copy_from_slice(&10_000u32.to_le_bytes());
        bmp[22..26].copy_from_slice(&10_000u32.to_le_bytes());
        assert!(err(&bmp).contains("画素数"), "{}", err(&bmp));
    }
}
