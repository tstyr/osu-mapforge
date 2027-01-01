//! できた譜面の自動検査。

use anyhow::{Context, Result};

use crate::osufile::{Beatmap, HEIGHT, Kind, Mode, WIDTH, curve_path};
use crate::{catch, taiko};

fn load(text: &str) -> Result<rosu_pp::Beatmap> {
    rosu_pp::Beatmap::from_bytes(text.as_bytes()).context("★を計算できない譜面です")
}

pub fn stars(bm: &Beatmap) -> Result<f64> {
    Ok(rosu_pp::Difficulty::new().calculate(&load(&bm.dumps())?).stars())
}

/// 他人の譜面用。計算が終わらなくなるような、遊ぶためでない譜面は断る。
pub fn stars_of_any(bm: &Beatmap) -> Result<f64> {
    let map = load(&bm.dumps())?;
    Ok(rosu_pp::Difficulty::new().checked_calculate(&map).context("ふつうの譜面ではありません")?.stars())
}

pub fn max_pp(bm: &Beatmap) -> Result<f64> {
    Ok(rosu_pp::Performance::new(&load(&bm.dumps())?).calculate().pp())
}

/// 遊べない・見た目が壊れる類の問題を挙げる。空なら合格。
pub fn problems(bm: &Beatmap, audio_ms: f64) -> Vec<String> {
    if bm.objects.is_empty() {
        return vec!["ノーツがありません".into()];
    }
    if !bm.has_red() {
        return vec!["赤線がありません".into()];
    }
    // catch では縦の位置は遊びに関わらない
    let flat = bm.game() == Mode::Catch;
    let mut out = vec![];
    for (i, o) in bm.objects.iter().enumerate() {
        let mut bad = |what: &str| out.push(format!("{}ms: {what}", o.time));
        if !(0..=WIDTH as i32).contains(&o.x) || !flat && !(0..=HEIGHT as i32).contains(&o.y) {
            bad("画面外");
        }
        if let Some(keys) = bm.keys() {
            let c = o.column(keys);
            // 長い長押しは、間にほかの鍵のノーツをいくつも挟む
            let before = bm.objects[..i].iter().rev().find(|p| p.column(keys) == c);
            if before.is_some_and(|p| o.time < p.end() + 30) {
                bad("同じ鍵の前のノーツと近すぎる");
            }
        } else if let Some(p) = i.checked_sub(1).map(|k| &bm.objects[k])
            && o.time < p.end() + if p.kind == Kind::Circle { 1 } else { 10 }
        {
            bad("前のノーツと時間が重なる");
        }
        let red = bm.red_at(o.time as f64);
        let off = [12.0, 16.0].map(|d| {
            let tick = red.beat_length / d;
            let r = (o.time as f64 - red.time).rem_euclid(tick);
            r.min(tick - r)
        });
        if off[0].min(off[1]) > 2.0 {
            bad("拍に乗っていない");
        }
        if o.kind == Kind::Slider {
            if (o.time as f64 + bm.slider_duration(o) - o.end_time as f64).abs() > 3.0 {
                bad("スライダーの長さと速度が合わない");
            }
            let seen = |p: &(f64, f64)| {
                (-1.0..=WIDTH + 1.0).contains(&p.0) && (flat || (-1.0..=HEIGHT + 1.0).contains(&p.1))
            };
            if !curve_path(o, 4.0).iter().all(seen) {
                bad("スライダーが画面外");
            }
        }
    }
    if bm.objects[0].time < 0 {
        out.push("曲が始まる前にノーツがある".into());
    }
    if bm.objects.iter().map(|o| o.end()).max().unwrap_or(0) as f64 > audio_ms {
        out.push("曲が終わった後にノーツがある".into());
    }
    out.extend(match bm.game() {
        Mode::Taiko => taiko::problems(bm),
        Mode::Catch => catch::problems(bm),
        Mode::Std | Mode::Mania(_) => vec![],
    });
    out
}
