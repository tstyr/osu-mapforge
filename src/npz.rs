//! numpy の .npz を読み書きする（リズムモデルと手本の保存形式）。

use std::collections::HashMap;
use std::io::{Read, Seek, Write};

use anyhow::{Context, Result, bail, ensure};

#[derive(Clone, Debug)]
pub struct Array {
    pub shape: Vec<usize>,
    pub data: Data,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Data {
    F32(Vec<f32>),
    F64(Vec<f64>),
    I64(Vec<i64>),
    I32(Vec<i32>),
    I16(Vec<i16>),
    I8(Vec<i8>),
}

impl Array {
    pub fn new(shape: &[usize], data: Data) -> Self {
        Self { shape: shape.to_vec(), data }
    }

    pub fn f32(self) -> Vec<f32> {
        match self.data {
            Data::F32(v) => v,
            Data::F64(v) => v.into_iter().map(|x| x as f32).collect(),
            other => other.ints().into_iter().map(|x| x as f32).collect(),
        }
    }

    pub fn i64(self) -> Vec<i64> {
        self.data.ints()
    }
}

impl Data {
    fn ints(self) -> Vec<i64> {
        match self {
            Data::I64(v) => v,
            Data::I32(v) => v.into_iter().map(i64::from).collect(),
            Data::I16(v) => v.into_iter().map(i64::from).collect(),
            Data::I8(v) => v.into_iter().map(i64::from).collect(),
            Data::F32(v) => v.into_iter().map(|x| x as i64).collect(),
            Data::F64(v) => v.into_iter().map(|x| x as i64).collect(),
        }
    }
}

pub struct Npz(HashMap<String, Array>);

impl Npz {
    pub fn read(src: impl Read + Seek) -> Result<Self> {
        let mut z = zip::ZipArchive::new(src).context("npz として開けません")?;
        let mut out = HashMap::new();
        for i in 0..z.len() {
            let mut f = z.by_index(i)?;
            let name = f.name()?.trim_end_matches(".npy").to_string();
            let mut raw = vec![];
            f.read_to_end(&mut raw)?;
            out.insert(name, parse(&raw)?);
        }
        Ok(Self(out))
    }

    pub fn take(&mut self, name: &str) -> Result<Array> {
        self.0.remove(name).with_context(|| format!("npz に {name} がありません"))
    }
}

fn parse(raw: &[u8]) -> Result<Array> {
    ensure!(raw.len() > 12 && raw.starts_with(b"\x93NUMPY"), "npy ではありません");
    let (at, len) = if raw[6] == 1 {
        (10, u16::from_le_bytes([raw[8], raw[9]]) as usize)
    } else {
        (12, u32::from_le_bytes(raw[8..12].try_into()?) as usize)
    };
    let head = std::str::from_utf8(raw.get(at..at + len).context("npy が途中で切れています")?)?;
    let after = |key: &str| head.split_once(key).map(|x| x.1).context("npy の見出しが読めません");
    let kind = after("'descr':")?.split('\'').nth(1).context("型がありません")?;
    ensure!(!after("'fortran_order':")?.trim_start().starts_with("True"), "この並び順には対応していません");
    let dims = after("'shape':")?.split(['(', ')']).nth(1).context("形がありません")?;
    let shape: Vec<usize> =
        dims.split(',').map(str::trim).filter(|s| !s.is_empty()).map(str::parse).collect::<Result<_, _>>()?;
    let body = &raw[at + len..];
    fn cast<const N: usize, T>(b: &[u8], f: impl Fn([u8; N]) -> T) -> Vec<T> {
        b.as_chunks::<N>().0.iter().map(|c| f(*c)).collect()
    }
    let (data, n) = match kind.get(1..).unwrap_or_default() {
        "f2" => (Data::F32(cast(body, |b| half::f16::from_le_bytes(b).to_f32())), body.len() / 2),
        "f4" => (Data::F32(cast(body, f32::from_le_bytes)), body.len() / 4),
        "f8" => (Data::F64(cast(body, f64::from_le_bytes)), body.len() / 8),
        "i8" => (Data::I64(cast(body, i64::from_le_bytes)), body.len() / 8),
        "i4" => (Data::I32(cast(body, i32::from_le_bytes)), body.len() / 4),
        "i2" => (Data::I16(cast(body, i16::from_le_bytes)), body.len() / 2),
        "i1" => (Data::I8(cast(body, i8::from_le_bytes)), body.len()),
        k => bail!("対応していない型です: {k}"),
    };
    ensure!(n == shape.iter().product::<usize>(), "npy の長さが合いません");
    Ok(Array { shape, data })
}

pub fn write(dst: impl Write + Seek, arrays: &[(&str, Array)]) -> Result<()> {
    let mut z = zip::ZipWriter::new(dst);
    let opt = zip::write::SimpleFileOptions::default().large_file(true);
    for (name, a) in arrays {
        z.start_file(format!("{name}.npy"), opt)?;
        let (kind, body): (&str, Vec<u8>) = match &a.data {
            Data::F32(v) => ("<f4", v.iter().flat_map(|x| x.to_le_bytes()).collect()),
            Data::F64(v) => ("<f8", v.iter().flat_map(|x| x.to_le_bytes()).collect()),
            Data::I64(v) => ("<i8", v.iter().flat_map(|x| x.to_le_bytes()).collect()),
            Data::I32(v) => ("<i4", v.iter().flat_map(|x| x.to_le_bytes()).collect()),
            Data::I16(v) => ("<i2", v.iter().flat_map(|x| x.to_le_bytes()).collect()),
            Data::I8(v) => ("|i1", v.iter().flat_map(|x| x.to_le_bytes()).collect()),
        };
        let dims: String = a.shape.iter().map(|d| format!("{d},")).collect();
        let mut head = format!("{{'descr': '{kind}', 'fortran_order': False, 'shape': ({dims}), }}");
        while (head.len() + 11) % 64 != 0 {
            head.push(' ');
        }
        head.push('\n');
        z.write_all(b"\x93NUMPY\x01\x00")?;
        z.write_all(&(head.len() as u16).to_le_bytes())?;
        z.write_all(head.as_bytes())?;
        z.write_all(&body)?;
    }
    z.finish()?.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn round_trip() {
        let mut buf = Cursor::new(vec![]);
        let a = Array::new(&[2, 2], Data::F32(vec![1.0, -2.5, 3.0, 4.0]));
        let b = Array::new(&[3], Data::I64(vec![1, -2, 1 << 40]));
        write(&mut buf, &[("a", a), ("b", b)]).unwrap();
        let mut z = Npz::read(buf).unwrap();
        let a = z.take("a").unwrap();
        assert_eq!(a.shape, [2, 2]);
        assert_eq!(a.f32(), [1.0, -2.5, 3.0, 4.0]);
        assert_eq!(z.take("b").unwrap().i64(), [1, -2, 1 << 40]);
        assert!(z.take("c").is_err());
    }

    #[test]
    fn broken_input_is_an_error() {
        assert!(parse(b"\x93NUMPY\x01\x00\xff\xff{").is_err());
        assert!(Npz::read(Cursor::new(b"PK".to_vec())).is_err());
    }
}
