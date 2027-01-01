//! 曲の音量をそろえる。聞こえる大きさは放送用の測り方 (ITU-R BS.1770、LUFS) で測る。

use std::f64::consts::PI;

/// 普通の大きさの範囲 (LUFS)。osu! の譜面の曲 59 曲は、中央が -5.5、静かなほうから1割の所が -8.6、
/// うるさいほうから2割の所が -4.5 あたりだった。外れた曲だけを、範囲の端まで動かす
const QUIET: f64 = -8.0;
const LOUD: f64 = -5.0;
/// 端からの差がこれより小さければ、元のまま使う (dB)
const NEAR: f64 = 1.0;
/// 上げ幅の上限。小さすぎる録音は、雑音まで大きくなる (dB)
const MOST: f64 = 12.0;
/// 音の山を抑えてよい深さ。これ以上は音がつぶれて聞こえる (dB)
const SQUASH: f64 = 6.0;
/// 音の山の上限 (dB)。圧縮で少しはみ出しても割れないように空けておく
const CEILING: f64 = -1.0;

fn power(db: f64) -> f64 {
    10f64.powf(db / 20.0)
}

/// 2次のフィルタ: (b0, b1, b2, a1, a2)
fn filter(x: &[f32], c: [f64; 5]) -> Vec<f32> {
    let (mut s1, mut s2) = (0.0f64, 0.0f64);
    x.iter()
        .map(|v| {
            let v = *v as f64;
            let y = c[0] * v + s1;
            (s1, s2) = (c[1] * v - c[3] * y + s2, c[2] * v - c[4] * y);
            y as f32
        })
        .collect()
}

/// 耳の感度に合わせる2つのフィルタ。高い音を少し持ち上げ、ごく低い音を落とす。
fn weighted(x: &[f32], rate: f64) -> Vec<f32> {
    let (k, q) = ((PI * 1681.974450955533 / rate).tan(), 0.7071752369554196);
    let high = power(3.999843853973347);
    let mid = high.powf(0.4996667741545416);
    let a = 1.0 + k / q + k * k;
    let shelf = [
        (high + mid * k / q + k * k) / a,
        2.0 * (k * k - high) / a,
        (high - mid * k / q + k * k) / a,
        2.0 * (k * k - 1.0) / a,
        (1.0 - k / q + k * k) / a,
    ];
    let (k, q) = ((PI * 38.13547087602444 / rate).tan(), 0.5003270373238773);
    let a = 1.0 + k / q + k * k;
    let low = [1.0, -2.0, 1.0, 2.0 * (k * k - 1.0) / a, (1.0 - k / q + k * k) / a];
    filter(&filter(x, shelf), low)
}

/// 曲全体の大きさ (LUFS)。ほとんど無音なら None。
pub fn measure(channels: &[Vec<f32>], rate: u32) -> Option<f64> {
    let hop = (rate / 10) as usize;
    // 0.1 秒ごとの強さ。左右は足す
    let mut parts = vec![0f64; channels.first()?.len() / hop];
    for c in channels.iter().take(2) {
        let y = weighted(c, rate as f64);
        for (p, v) in parts.iter_mut().zip(y.chunks_exact(hop)) {
            *p += v.iter().map(|v| *v as f64 * *v as f64).sum::<f64>() / hop as f64;
        }
    }
    if channels.len() == 1 {
        parts.iter_mut().for_each(|p| *p *= 2.0); // 両耳から聞こえる
    }
    let blocks: Vec<f64> = parts.windows(4).map(|w| w.iter().sum::<f64>() / 4.0).collect();
    let lufs = |p: f64| -0.691 + 10.0 * p.log10();
    // 静かな所は数えない
    let above = |floor: f64| {
        let v: Vec<f64> = blocks.iter().copied().filter(|p| lufs(*p) > floor).collect();
        (!v.is_empty()).then(|| v.iter().sum::<f64>() / v.len() as f64)
    };
    above(lufs(above(-70.0)?) - 10.0).map(lufs)
}

/// 何 dB 変えるとよいか。変えなくてよければ 0。
pub fn gain(channels: &[Vec<f32>], rate: u32) -> f64 {
    let Some(now) = measure(channels, rate) else { return 0.0 };
    let peak = channels.iter().flatten().fold(0f32, |m, v| m.max(v.abs())) as f64;
    let room = CEILING - 20.0 * peak.max(1e-6).log10();
    let by = (now.clamp(QUIET, LOUD) - now).min(MOST).min((room + SQUASH).max(0.0));
    if by.abs() < NEAR { 0.0 } else { by }
}

/// 音量を by dB 変える。割れそうな山だけ、前後をなめらかに抑える。
pub fn apply(channels: &mut [Vec<f32>], rate: u32, by: f64) {
    let (g, top) = (power(by) as f32, power(CEILING) as f32);
    channels.iter_mut().flatten().for_each(|v| *v *= g);
    let n = channels.first().map_or(0, Vec::len);
    let peak = |i: usize| channels.iter().fold(0f32, |m, c| m.max(c[i].abs()));
    let need: Vec<f32> = (0..n).map(|i| (top / peak(i).max(top)).min(1.0)).collect();
    if by <= 0.0 || need.iter().all(|v| *v >= 1.0) {
        return;
    }
    let half = (rate as usize / 200).max(1); // 5ms
    // 前後 half のうち、いちばん抑えるところに合わせる
    let mut low = vec![1f32; n];
    let mut queue = std::collections::VecDeque::new();
    for i in 0..n + half {
        if i < n {
            while queue.back().is_some_and(|k: &usize| need[*k] >= need[i]) {
                queue.pop_back();
            }
            queue.push_back(i);
        }
        if let Some(at) = i.checked_sub(half) {
            while queue.front().is_some_and(|k| k + half < at) {
                queue.pop_front();
            }
            low[at] = queue.front().map_or(1.0, |k| need[*k]);
        }
    }
    // 戻すときはゆっくり (80ms)
    let back = 1.0 - (-1.0 / (0.08 * rate as f32)).exp();
    let mut now = 1f32;
    for v in &mut low {
        now = v.min(now + (1.0 - now) * back);
        *v = now;
    }
    // 角を丸める。幅は half なので、山の所ではかならず need 以下になる
    let mut sum: f64 = 0.0;
    let wide = half / 2;
    let mut soft = vec![1f32; n];
    let at = |i: isize| low[i.clamp(0, n as isize - 1) as usize] as f64;
    for k in -(wide as isize)..=wide as isize {
        sum += at(k);
    }
    for i in 0..n {
        soft[i] = (sum / (2 * wide + 1) as f64) as f32;
        sum += at(i as isize + wide as isize + 1) - at(i as isize - wide as isize);
    }
    for c in channels.iter_mut() {
        c.iter_mut().zip(&soft).for_each(|(v, s)| *v = (*v * s).clamp(-top, top));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(hz: f64, level: f64, seconds: f64) -> Vec<f32> {
        (0..(48_000.0 * seconds) as usize)
            .map(|i| (level * (2.0 * PI * hz * i as f64 / 48_000.0).sin()) as f32)
            .collect()
    }

    #[test]
    fn measures_like_the_standard() {
        // 規格の基準: 1kHz で -23dBFS の正弦波を左右に入れると -23 LUFS
        let x = tone(1000.0, power(-23.0), 10.0);
        let got = measure(&[x.clone(), x.clone()], 48_000).unwrap();
        assert!((got + 23.0).abs() < 0.1, "{got}");
        // 片方だけなら 3dB 下がる。無音の所は数えない
        let mut half = vec![x.clone(), vec![0.0; x.len()]];
        half.iter_mut().for_each(|c| c.extend(vec![0.0; 480_000]));
        let got = measure(&half, 48_000).unwrap();
        assert!((got + 26.0).abs() < 0.2, "{got}");
        assert!(measure(&[vec![0.0; 480_000]], 48_000).is_none());
    }

    #[test]
    fn levels_quiet_and_loud_songs() {
        for (level, by) in [(-25.0, 12.0), (-16.0, 8.0), (-8.8, 0.0), (-6.0, 0.0), (-3.0, -2.0)] {
            let x = tone(1000.0, power(level), 10.0);
            let mut ch = vec![x.clone(), x];
            let got = gain(&ch, 48_000);
            assert!((got - by).abs() < 0.2, "{level}: {got}");
            apply(&mut ch, 48_000, got);
            let now = measure(&ch, 48_000).unwrap();
            assert!((now - level - by).abs() < 0.2, "{level}: {now}");
        }
        assert_eq!(gain(&[vec![0.0; 480_000]], 48_000), 0.0);
    }

    #[test]
    fn peaks_never_clip() {
        // 静かな曲に、ときどき大きな打音
        let mut x = tone(300.0, 0.05, 10.0);
        for k in 0..18 {
            for i in 0..400 {
                x[24_000 * (k + 1) + i] +=
                    0.8 * (1.0 - i as f32 / 400.0) * if i % 2 == 0 { 1.0 } else { -1.0 };
            }
        }
        let mut ch = vec![x.clone()];
        let by = gain(&ch, 48_000);
        assert!(by > 3.0 && by <= 12.0, "{by}");
        apply(&mut ch, 48_000, by);
        assert_eq!(ch[0].len(), x.len());
        let top = ch[0].iter().fold(0f32, |m, v| m.max(v.abs()));
        assert!(top <= power(CEILING) as f32 + 1e-6, "{top}");
        // 山から離れた所は、同じ倍率のまま
        let g = power(by) as f32;
        assert!((12_000..20_000).all(|i| (ch[0][i] - x[i] * g).abs() < 1e-3));
    }
}
