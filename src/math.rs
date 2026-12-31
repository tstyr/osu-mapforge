//! 数値計算の小道具。端の扱いなどは、学習に使った numpy / scipy と揃えてある。

pub fn mean(x: &[f32]) -> f64 {
    if x.is_empty() { 0.0 } else { x.iter().map(|&v| v as f64).sum::<f64>() / x.len() as f64 }
}

pub fn std_dev(x: &[f32]) -> f64 {
    let m = mean(x);
    (x.iter().map(|&v| (v as f64 - m).powi(2)).sum::<f64>() / x.len().max(1) as f64).sqrt()
}

/// q は 0..1。間は直線で補う。
pub fn quantile(x: &[f32], q: f64) -> f64 {
    let mut v = x.to_vec();
    let at = q * (v.len() - 1) as f64;
    let i = at.floor() as usize;
    let (_, &mut a, rest) = v.select_nth_unstable_by(i, f32::total_cmp);
    let b = rest.iter().copied().min_by(f32::total_cmp).unwrap_or(a);
    a as f64 + (b as f64 - a as f64) * (at - i as f64)
}

pub fn median(x: &[f64]) -> f64 {
    let mut v = x.to_vec();
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / 2.0 }
}

/// 折れ線での補間。範囲の外は端の値。xs は昇順。
pub fn interp(x: f64, xs: &[f64], ys: &[f64]) -> f64 {
    let i = xs.partition_point(|&v| v <= x);
    if i == 0 {
        return ys[0];
    }
    if i == xs.len() {
        return ys[i - 1];
    }
    ys[i - 1] + (ys[i] - ys[i - 1]) * (x - xs[i - 1]) / (xs[i] - xs[i - 1])
}

fn reflect(i: isize, n: usize) -> usize {
    let n = n as isize;
    let j = i.rem_euclid(2 * n);
    (if j < n { j } else { 2 * n - 1 - j }) as usize
}

/// 移動平均（端は折り返し）。
pub fn smooth(x: &[f32], size: usize) -> Vec<f32> {
    let (n, half) = (x.len(), (size / 2) as isize);
    if n == 0 {
        return vec![];
    }
    let mut sum: f64 = (0..size as isize).map(|k| x[reflect(k - half, n)] as f64).sum();
    let mut out = Vec::with_capacity(n);
    for i in 0..n as isize {
        out.push((sum / size as f64) as f32);
        sum += x[reflect(i - half + size as isize, n)] as f64 - x[reflect(i - half, n)] as f64;
    }
    out
}

/// 前後を含めた最大値。size は奇数。
pub fn local_max(x: &[f32], size: usize) -> Vec<f32> {
    let h = size / 2;
    (0..x.len())
        .map(|i| x[i.saturating_sub(h)..(i + h + 1).min(x.len())].iter().copied().fold(f32::MIN, f32::max))
        .collect()
}

pub fn gaussian(x: &[f32], sigma: f64) -> Vec<f32> {
    let r = (4.0 * sigma + 0.5) as isize;
    let w: Vec<f64> = (-r..=r).map(|k| (-0.5 * (k as f64 / sigma).powi(2)).exp()).collect();
    let total: f64 = w.iter().sum();
    (0..x.len() as isize)
        .map(|i| {
            (w.iter().zip(-r..=r).map(|(w, k)| w * x[reflect(i + k, x.len())] as f64).sum::<f64>() / total)
                as f32
        })
        .collect()
}

/// 秒 → フレーム番号（範囲内に収める）
pub fn clamp_index(v: f64, n: usize) -> usize {
    (v.max(0.0) as usize).min(n - 1)
}

pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// start から stop の手前まで step 刻み
pub fn steps(start: f64, stop: f64, step: f64) -> Vec<f64> {
    let n = ((stop - start) / step).ceil().max(0.0) as usize;
    (0..n).map(|i| start + step * i as f64).collect()
}

pub fn argmax(x: &[f64]) -> usize {
    let mut best = 0;
    for (i, v) in x.iter().enumerate() {
        if *v > x[best] {
            best = i;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_scipy() {
        // scipy.ndimage.uniform_filter1d([1,2,4,8,16], 3) / (…, 4)
        assert_eq!(smooth(&[1., 2., 4., 8., 16.], 3), [4. / 3., 7. / 3., 14. / 3., 28. / 3., 40. / 3.]);
        assert_eq!(smooth(&[1., 2., 4., 8., 16.], 4), [1.5, 2.0, 3.75, 7.5, 11.0]);
        assert_eq!(local_max(&[1., 5., 2., 0., 3.], 3), [5., 5., 5., 3., 3.]);
        assert_eq!(quantile(&[4., 1., 3., 2.], 0.5), 2.5);
        assert_eq!(interp(1.5, &[1., 2.], &[10., 20.]), 15.0);
        assert_eq!(interp(9.0, &[1., 2.], &[10., 20.]), 20.0);
    }
}
