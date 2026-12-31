//! 使えるGPUを調べて選ぶ。NVIDIA / AMD / Intel のどれでも、DirectX 12 対応なら同じ扱い。

#[derive(Clone, Debug, PartialEq)]
pub struct Gpu {
    /// DXGI の並び順。DirectML もこの番号で選ぶ
    pub id: i32,
    pub name: String,
    /// 専用メモリと、共有メモリの上限（MB）
    pub vram: usize,
    pub shared: usize,
}

#[cfg(windows)]
pub fn list() -> Vec<Gpu> {
    use windows::Win32::Graphics::Dxgi::*;
    let mut out = vec![];
    // SAFETY: 引数はすべて有効で、戻り値は確認してから使う
    unsafe {
        let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory1>() else {
            return out;
        };
        for id in 0.. {
            let Ok(d) = factory.EnumAdapters1(id).and_then(|a| a.GetDesc1()) else {
                break;
            };
            if d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0 {
                continue;
            }
            let end = d.Description.iter().position(|c| *c == 0).unwrap_or(d.Description.len());
            out.push(Gpu {
                id: id as i32,
                name: String::from_utf16_lossy(&d.Description[..end]).trim().to_string(),
                vram: d.DedicatedVideoMemory >> 20,
                shared: d.SharedSystemMemory >> 20,
            });
        }
    }
    out
}

#[cfg(not(windows))]
pub fn list() -> Vec<Gpu> {
    vec![]
}

/// 専用メモリが最も多いもの（同じなら先に並んでいるもの）。
pub fn best(gpus: &[Gpu]) -> Option<&Gpu> {
    gpus.iter().rev().max_by_key(|g| g.vram)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefers_the_discrete_card() {
        let g = |id, name: &str, vram| Gpu { id, name: name.into(), vram, shared: 16000 };
        let all = [g(0, "AMD Radeon(TM) Graphics", 512), g(1, "AMD Radeon RX 7800 XT", 16368)];
        assert_eq!(best(&all).unwrap().id, 1);
        assert_eq!(best(&[g(0, "a", 8), g(1, "b", 8)]).unwrap().id, 0);
        assert!(best(&[]).is_none());
    }
}
