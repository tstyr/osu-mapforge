//! Ranked 基準に基づく技術的な自動検出と、安全な範囲での任意自動修正。
//! ※ AI 生成譜面は公式 Ranked の対象外であり、ここでの合格は技術的整合性の確認のみを意味する。

use std::collections::BTreeMap;

use serde::Serialize;

use crate::ai::{flow, mania as ai_mania};
use crate::generate;
use crate::osufile::{Beatmap, HEIGHT, Kind, Mode, WIDTH, curve_path, fit_inside};
use crate::roman::romanize;
use crate::{catch, taiko};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Severity {
    Error,
    Warn,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Finding {
    pub code: String,
    pub severity: Severity,
    pub message: String,
    pub fixable: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct MapReport {
    pub id: u32,
    pub name: String,
    pub mode: Mode,
    pub stars: f64,
    pub drain_ms: i32,
    pub findings: Vec<Finding>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Report {
    pub set_findings: Vec<Finding>,
    pub maps: Vec<MapReport>,
    pub errors: usize,
    pub warnings: usize,
    pub fixable: usize,
}

pub struct SetContext<'a> {
    pub title: &'a str,
    pub artist: &'a str,
    pub title_ascii: &'a str,
    pub artist_ascii: &'a str,
    pub creator: &'a str,
    pub has_background: bool,
    pub audio_ms: f64,
    pub kiai_start_ms: Option<i32>,
}

impl SetContext<'_> {
    pub fn default_preview_ms(&self) -> i32 {
        let fallback = (self.audio_ms * 0.35).round() as i32;
        let max_ms = self.audio_ms.max(0.0).round() as i32;
        self.kiai_start_ms.unwrap_or(fallback).clamp(0, max_ms)
    }
}

fn finding(code: &str, severity: Severity, message: impl Into<String>, fixable: bool) -> Finding {
    Finding { code: code.into(), severity, message: message.into(), fixable }
}

fn mmss(ms: i32) -> String {
    let sec = (ms.max(0) as f64 / 1000.0).round() as i32;
    format!("{}:{:02}", sec / 60, sec % 60)
}

/// 休憩区間を除いた実際のプレイ時間 (ms)
pub fn drain_ms(bm: &Beatmap) -> i32 {
    let Some(first) = bm.objects.iter().map(|o| o.time).min() else { return 0 };
    let Some(last) = bm.objects.iter().map(|o| o.end()).max() else { return 0 };
    if last <= first {
        return 0;
    }
    let mut ranges: Vec<(i32, i32)> = bm
        .breaks
        .iter()
        .filter_map(|&(a, b)| {
            let (s, e) = (a.max(first), b.min(last));
            (e > s).then_some((s, e))
        })
        .collect();
    ranges.sort_unstable();
    let mut break_sum = 0i32;
    let mut cur: Option<(i32, i32)> = None;
    for (s, e) in ranges {
        cur = match cur {
            Some((cs, ce)) if s <= ce => Some((cs, ce.max(e))),
            Some((cs, ce)) => {
                break_sum += ce - cs;
                Some((s, e))
            }
            None => Some((s, e)),
        };
    }
    if let Some((cs, ce)) = cur {
        break_sum += ce - cs;
    }
    (last - first - break_sum).max(0)
}

fn snap_error_and_target(bm: &Beatmap, t: i32) -> (f64, i32) {
    let red = bm.red_at(t as f64);
    let mut best_err = f64::INFINITY;
    let mut best_t = t;
    for div in [12.0, 16.0] {
        let tick = red.beat_length / div;
        if tick <= 0.0 || !tick.is_finite() {
            continue;
        }
        let n = ((t as f64 - red.time) / tick).round();
        let target = red.time + n * tick;
        let err = (t as f64 - target).abs();
        if err < best_err {
            best_err = err;
            best_t = target.round() as i32;
        }
    }
    (best_err, best_t)
}

fn spread_cap(drain: i32, mode: Mode) -> Option<(f64, &'static str)> {
    let names = match mode {
        Mode::Taiko => ("Futsuu", "Muzukashii", "Oni"),
        Mode::Catch => ("Salad", "Platter", "Rain"),
        Mode::Std | Mode::Mania(_) => ("Normal", "Hard", "Insane"),
    };
    if drain < 210_000 {
        Some((2.7, names.0))
    } else if drain < 255_000 {
        Some((4.0, names.1))
    } else if drain < 300_000 {
        Some((5.3, names.2))
    } else {
        None
    }
}

fn is_out_of_bounds(flat: bool, o: &crate::osufile::HitObject) -> bool {
    if !(0..=WIDTH as i32).contains(&o.x) || !flat && !(0..=HEIGHT as i32).contains(&o.y) {
        return true;
    }
    if o.kind == Kind::Slider {
        let seen = |p: &(f64, f64)| {
            (-1.0..=WIDTH + 1.0).contains(&p.0) && (flat || (-1.0..=HEIGHT + 1.0).contains(&p.1))
        };
        return !curve_path(o, 4.0).iter().all(seen);
    }
    false
}

fn breaks_need_sync(bm: &Beatmap) -> bool {
    if bm.objects.is_empty() {
        return false;
    }
    let mut expected = bm.clone();
    generate::set_breaks(&mut expected);
    expected.breaks != bm.breaks
}

fn can_fix_ascii(full: &str, cur: &str) -> bool {
    cur.trim().is_empty() && {
        let r = romanize(full);
        !r.trim().is_empty() && r.is_ascii()
    }
}

pub fn check_map(bm: &Beatmap, audio_ms: f64) -> Vec<Finding> {
    check_map_with_stars(bm, audio_ms, None)
}

pub fn check_map_with_stars(bm: &Beatmap, audio_ms: f64, stars: Option<f64>) -> Vec<Finding> {
    if bm.objects.is_empty() {
        return vec![finding("empty", Severity::Error, "ノーツがありません", false)];
    }
    if !bm.has_red() {
        return vec![finding("no_red", Severity::Error, "赤線（タイミングポイント）がありません", false)];
    }
    let mut out = Vec::new();
    let drain = drain_ms(bm);
    if drain < 30_000 {
        out.push(finding(
            "drain_time",
            Severity::Error,
            format!("プレイ時間が 30 秒未満です（現在 {:.1} 秒）", drain as f64 / 1000.0),
            false,
        ));
    } else if drain < 45_000 {
        out.push(finding(
            "drain_time",
            Severity::Warn,
            format!("プレイ時間は 45 秒以上が推奨されています（現在 {:.1} 秒）", drain as f64 / 1000.0),
            false,
        ));
    }
    if let Mode::Mania(k) = bm.game()
        && !(4..=10).contains(&k)
    {
        out.push(finding(
            "mania_keys",
            Severity::Error,
            format!("Ranked 対象外の鍵数です（{k}K、4K〜10K のみ対象）"),
            false,
        ));
    }

    let (mut oob, mut before, mut after, mut bad_slider) = (0usize, 0usize, 0usize, 0usize);
    let (mut fast_slider, mut slow_slider, mut buzz_slider, mut long_hold) = (0usize, 0usize, 0usize, 0usize);
    let (mut unsnapped, mut unsnapped_fixable) = (0usize, 0usize);
    let (mut overlaps, mut overlaps_fixable) = (0usize, 0usize);
    let (mut short_spin, mut short_spin_wait) = (0usize, 0usize);
    let mut unsnapped_samples = Vec::new();
    let mut overlap_samples = Vec::new();
    let keys = bm.keys();
    let flat = bm.game() == Mode::Catch;

    for (i, o) in bm.objects.iter().enumerate() {
        if is_out_of_bounds(flat, o) {
            oob += 1;
        }
        if o.time < 0 {
            before += 1;
        }
        if o.end() as f64 > audio_ms {
            after += 1;
        }
        let (err, _) = snap_error_and_target(bm, o.time);
        if err > 2.0 {
            unsnapped += 1;
            if err <= 20.0 {
                unsnapped_fixable += 1;
            }
            if unsnapped_samples.len() < 3 {
                unsnapped_samples.push(format!("{}ms", o.time));
            }
        }
        if o.kind == Kind::Slider && (o.time as f64 + bm.slider_duration(o) - o.end_time as f64).abs() > 3.0 {
            bad_slider += 1;
        }
        if bm.game() == Mode::Std && o.kind == Kind::Slider {
            let px_s = flow::slider_px_per_sec(o);
            if flow::is_slow_or_long_slider(bm, o) {
                slow_slider += 1;
            } else if flow::is_buzz_slider(o) {
                buzz_slider += 1;
            } else if px_s > flow::MAX_SLIDER_PX_S + 200.0 {
                fast_slider += 1;
            }
        }
        if bm.keys().is_some() && ai_mania::is_runaway_hold(o) {
            long_hold += 1;
        }
        if bm.game() == Mode::Std && o.kind == Kind::Spinner {
            if o.end_time - o.time < 650 {
                short_spin += 1;
            }
            if let Some(next) = bm.objects.get(i + 1) {
                let beat = bm.red_at(o.end_time as f64).beat_length;
                if (next.time - o.end_time) as f64 + 1.0 < beat * 2.0 {
                    short_spin_wait += 1;
                }
            }
        }
        if let Some(k) = keys {
            let c = o.column(k);
            if let Some(prev) = bm.objects[..i].iter().rev().find(|p| p.column(k) == c)
                && o.time < prev.end() + 30
            {
                overlaps += 1;
                if (prev.kind == Kind::Hold && o.time - prev.time >= 85)
                    || (o.kind == Kind::Circle && prev.kind == Kind::Circle && o.time - prev.time < 30)
                {
                    overlaps_fixable += 1;
                }
                if overlap_samples.len() < 3 {
                    overlap_samples.push(format!("{}ms", o.time));
                }
            }
        } else if let Some(prev) = i.checked_sub(1).map(|k| &bm.objects[k]) {
            let need = if prev.kind == Kind::Circle { 1 } else { 10 };
            if o.time < prev.end() + need {
                overlaps += 1;
                if prev.kind == Kind::Spinner && o.time - prev.time >= 660 {
                    overlaps_fixable += 1;
                }
                if overlap_samples.len() < 3 {
                    overlap_samples.push(format!("{}ms", o.time));
                }
            }
        }
    }

    if oob > 0 {
        out.push(finding(
            "out_of_bounds",
            Severity::Error,
            format!("画面外のノーツ・スライダーが {oob} 件あります"),
            true,
        ));
    }
    if before > 0 {
        out.push(finding(
            "before_start",
            Severity::Error,
            format!("曲開始前（0ms 未満）のノーツが {before} 件あります"),
            true,
        ));
    }
    if after > 0 {
        out.push(finding(
            "after_end",
            Severity::Error,
            format!("曲終了後のノーツが {after} 件あります"),
            true,
        ));
    }
    if bad_slider > 0 {
        out.push(finding(
            "slider_duration",
            Severity::Error,
            format!("長さと速度が合わないスライダーが {bad_slider} 件あります"),
            true,
        ));
    }
    if slow_slider > 0 {
        out.push(finding(
            "slider_too_slow",
            Severity::Warn,
            format!("極端に遅い・長すぎるスライダーが {slow_slider} 件あります"),
            true,
        ));
    }
    if fast_slider > 0 {
        out.push(finding(
            "slider_too_fast",
            Severity::Warn,
            format!("速すぎるスライダー（1350px/秒超）が {fast_slider} 件あります"),
            true,
        ));
    }
    if buzz_slider > 0 {
        out.push(finding(
            "slider_buzz",
            Severity::Warn,
            format!("高回数リピートのバズスライダーが {buzz_slider} 件あります"),
            true,
        ));
    }
    if long_hold > 0 {
        out.push(finding(
            "mania_long_hold",
            Severity::Warn,
            format!("極端に長い長押し（3.2秒超）が {long_hold} 件あります"),
            true,
        ));
    }
    let weird_sliders = flow::weird_slider_indices(bm).len();
    if weird_sliders > 0 {
        out.push(finding(
            "slider_weird",
            Severity::Warn,
            format!("歪な形のスライダーが {weird_sliders} 件あります"),
            true,
        ));
    }
    let burst_entries = flow::slider_into_burst_indices(bm).len();
    if burst_entries > 0 {
        out.push(finding(
            "slider_to_burst",
            Severity::Warn,
            format!("スライダー終了直後に 3 連打以上が続く箇所が {burst_entries} 件あります"),
            true,
        ));
    }
    let tight_tails = flow::tight_tail_teleport_indices(bm).len();
    if tight_tails > 0 {
        out.push(finding(
            "slider_tight_tail",
            Severity::Warn,
            format!("スライダー終点から 1/8 拍前後で大きく飛ぶ箇所が {tight_tails} 件あります"),
            true,
        ));
    }
    if bm.game() == Mode::Std {
        let map_stars = stars.unwrap_or_else(|| crate::check::stars(bm).unwrap_or(5.0));
        let fast_moves = flow::sudden_fast_move_indices(bm, map_stars).len();
        if fast_moves > 0 {
            out.push(finding(
                "sudden_fast_move",
                Severity::Warn,
                format!("急に押しにくい速い移動（1/3〜1/4 拍以下の過大ジャンプ）が {fast_moves} 件あります"),
                true,
            ));
        }
    }
    if overlaps > 0 {
        let label = if keys.is_some() {
            "同じ鍵の重なり・近すぎ"
        } else {
            "前のノーツとの時間重複"
        };
        out.push(finding(
            "overlap",
            Severity::Error,
            format!("{label}が {overlaps} 件あります（{}）", overlap_samples.join(", ")),
            overlaps_fixable > 0,
        ));
    }
    if unsnapped > 0 {
        out.push(finding(
            "unsnapped",
            Severity::Warn,
            format!("拍にずれているノーツが {unsnapped} 件あります（{}）", unsnapped_samples.join(", ")),
            unsnapped_fixable > 0,
        ));
    }
    if short_spin > 0 {
        out.push(finding(
            "spinner_short",
            Severity::Warn,
            format!("短すぎるスピナー（0.65秒未満）が {short_spin} 件あります"),
            true,
        ));
    }
    if short_spin_wait > 0 {
        out.push(finding(
            "spinner_recovery",
            Severity::Warn,
            format!("スピナー終了直後の間隔が 2 拍未満の箇所が {short_spin_wait} 件あります"),
            true,
        ));
    }
    if breaks_need_sync(bm) {
        out.push(finding("breaks_sync", Severity::Warn, "休憩区間の設定がノーツ配置とずれています", true));
    }
    let extra = match bm.game() {
        Mode::Taiko => taiko::problems(bm),
        Mode::Catch => catch::problems(bm),
        Mode::Std | Mode::Mania(_) => vec![],
    };
    for msg in extra {
        out.push(finding("mode_specific", Severity::Warn, msg, false));
    }
    out
}

pub fn push_loud_gap_findings(bm: &Beatmap, song: &crate::generate::Song, findings: &mut Vec<Finding>) {
    let gaps = crate::ai::loud_gaps(bm, song);
    if !gaps.is_empty() {
        let samples: Vec<String> = gaps
            .iter()
            .take(3)
            .map(|(a, b)| format!("{:.1}〜{:.1}秒", *a as f64 / 1000.0, *b as f64 / 1000.0))
            .collect();
        findings.push(finding(
            "loud_gap",
            Severity::Warn,
            format!(
                "曲が鳴っているのにノーツがない不自然な空白が {} 件あります（{}）",
                gaps.len(),
                samples.join(", ")
            ),
            true,
        ));
    }
}

/// セット全体と各難易度の技術チェックを行う。
pub fn check_set(ctx: &SetContext<'_>, items: &[(u32, &str, f64, &Beatmap)]) -> Report {
    let mut set_findings = Vec::new();
    let title_bad = ctx.title_ascii.trim().is_empty() || !ctx.title_ascii.is_ascii();
    let artist_bad = ctx.artist_ascii.trim().is_empty() || !ctx.artist_ascii.is_ascii();
    if title_bad || artist_bad {
        let fixable = (title_bad && can_fix_ascii(ctx.title, ctx.title_ascii))
            || (artist_bad && can_fix_ascii(ctx.artist, ctx.artist_ascii));
        let what = match (title_bad, artist_bad) {
            (true, true) => "英字の曲名とアーティスト名",
            (true, false) => "英字の曲名",
            _ => "英字のアーティスト名",
        };
        set_findings.push(finding(
            "metadata_ascii",
            Severity::Warn,
            format!("{what}が未入力または非 ASCII です"),
            fixable,
        ));
    }
    if ctx.creator.trim().is_empty() || ctx.creator.trim() == "mapforge" {
        set_findings.push(finding(
            "creator_default",
            Severity::Warn,
            "作者名が初期値「mapforge」です（投稿時は osu! のユーザー名と同じにする必要があります）",
            false,
        ));
    }
    if !ctx.has_background {
        set_findings.push(finding(
            "background_missing",
            Severity::Warn,
            "背景画像が設定されていません",
            false,
        ));
    }
    if items.iter().any(|(_, _, _, b)| b.preview_time < 0 || b.preview_time as f64 > ctx.audio_ms) {
        set_findings.push(finding("preview_time", Severity::Warn, "プレビュー開始位置が未設定です", true));
    }

    let mut groups: BTreeMap<Mode, Vec<(f64, i32)>> = BTreeMap::new();
    let mut seen_ver: Vec<(Mode, String)> = Vec::new();
    let mut dup_ver = false;
    let mut maps = Vec::with_capacity(items.len());
    for &(id, name, stars, bm) in items {
        let mode = bm.game();
        let drain = drain_ms(bm);
        groups.entry(mode).or_default().push((stars, drain));
        let key = (mode, name.to_string());
        if seen_ver.contains(&key) {
            dup_ver = true;
        } else {
            seen_ver.push(key);
        }
        maps.push(MapReport {
            id,
            name: name.into(),
            mode,
            stars,
            drain_ms: drain,
            findings: check_map_with_stars(bm, ctx.audio_ms, Some(stars)),
        });
    }
    if dup_ver {
        set_findings.push(finding(
            "duplicate_versions",
            Severity::Error,
            "同じモード内で難易度名が重複しています",
            false,
        ));
    }
    for (mode, list) in groups {
        let max_drain = list.iter().map(|&(_, d)| d).max().unwrap_or(0);
        let min_stars = list.iter().map(|&(s, _)| s).fold(f64::INFINITY, f64::min);
        if let Some((cap, level)) = spread_cap(max_drain, mode)
            && min_stars >= cap
        {
            set_findings.push(finding(
                "spread",
                Severity::Warn,
                format!(
                    "{} の最長プレイ時間が {} のため、{} 以下（目安 ★{:.1} 未満）の難易度が必要です（現在最低 ★{:.2}）",
                    mode.label(),
                    mmss(max_drain),
                    level,
                    cap,
                    min_stars
                ),
                false,
            ));
        }
    }

    let all = set_findings.iter().chain(maps.iter().flat_map(|m| m.findings.iter()));
    let (mut errors, mut warnings, mut fixable) = (0, 0, 0);
    for f in all {
        match f.severity {
            Severity::Error => errors += 1,
            Severity::Warn => warnings += 1,
        }
        if f.fixable {
            fixable += 1;
        }
    }
    Report { set_findings, maps, errors, warnings, fixable }
}

/// 空欄の英字メタデータを読みから自動補完する。変更した項目名を返す。
pub fn fix_ascii(
    title: &str,
    artist: &str,
    title_ascii: &mut String,
    artist_ascii: &mut String,
) -> Vec<String> {
    let mut actions = Vec::new();
    if can_fix_ascii(title, title_ascii) {
        *title_ascii = romanize(title);
        actions.push(format!("英字の曲名を「{title_ascii}」で補完"));
    }
    if can_fix_ascii(artist, artist_ascii) {
        *artist_ascii = romanize(artist);
        actions.push(format!("英字のアーティスト名を「{artist_ascii}」で補完"));
    }
    actions
}

/// 安全に直せる技術的問題だけを自動修正し、(変更があったか, 実施内容一覧) を返す。
pub fn fix_map(bm: &mut Beatmap, audio_ms: f64, default_preview_ms: i32) -> (bool, Vec<String>) {
    fix_map_with_stars(bm, audio_ms, default_preview_ms, None)
}

/// 目標・現在の ★ を踏まえて自動修正し、(変更があったか, 実施内容一覧) を返す。
pub fn fix_map_with_stars(
    bm: &mut Beatmap,
    audio_ms: f64,
    default_preview_ms: i32,
    stars: Option<f64>,
) -> (bool, Vec<String>) {
    let mut actions = Vec::new();
    let mut changed = false;
    if bm.objects.is_empty() || !bm.has_red() {
        return (false, actions);
    }

    // 1. 曲開始前・終了後のノーツ整理
    let max_ms = audio_ms.max(0.0) as i32;
    let before_len = bm.objects.len();
    let mut trimmed = 0usize;
    bm.objects.retain_mut(|o| {
        if o.time < 0 {
            return false;
        }
        if o.end() as f64 > audio_ms {
            if matches!(o.kind, Kind::Hold | Kind::Spinner) && max_ms - o.time >= 100 {
                o.end_time = max_ms;
                trimmed += 1;
                return true;
            }
            return false;
        }
        true
    });
    let dropped = before_len - bm.objects.len();
    if dropped > 0 || trimmed > 0 {
        changed = true;
        actions.push(format!("曲範囲外のノーツを修正（削除 {dropped} 件・短縮 {trimmed} 件）"));
    }

    // 2. 極端に遅い・速い・大きすぎるスライダーと直後3連打の自動補正
    let (slow_fixed, fast_scaled) = flow::calm_extreme_sliders(bm);
    if slow_fixed > 0 || fast_scaled > 0 {
        changed = true;
        actions.push(format!("極端なスライダーを補正（円化 {slow_fixed} 件・縮小 {fast_scaled} 件）"));
    }
    let weird_fixed = flow::calm_weird_sliders(bm);
    if weird_fixed > 0 {
        changed = true;
        actions.push(format!("歪な形のスライダー {weird_fixed} 件を滑らかに補正"));
    }
    let burst_fixed = flow::calm_slider_into_burst(bm);
    if burst_fixed > 0 {
        changed = true;
        actions.push(format!("スライダー終了直後の 3 連打入口 {burst_fixed} 件を円に補正"));
    }
    let tight_fixed = flow::calm_tight_tail_sliders(bm);
    if tight_fixed > 0 {
        changed = true;
        actions.push(format!("スライダー終点から 1/8 拍前後で飛ぶ箇所 {tight_fixed} 件を円に補正"));
    }
    let hold_fixed = ai_mania::trim_long_holds(bm);
    if hold_fixed > 0 {
        changed = true;
        actions.push(format!("極端に長い長押し {hold_fixed} 件を短縮"));
    }

    // 3. 画面外補正
    let flat = bm.game() == Mode::Catch;
    let mut moved = 0usize;
    for o in &mut bm.objects {
        if is_out_of_bounds(flat, o) {
            if flat {
                o.x = o.x.clamp(0, WIDTH as i32);
            } else {
                fit_inside(o);
            }
            moved += 1;
        }
    }
    if moved > 0 {
        changed = true;
        actions.push(format!("画面外のノーツ・スライダー {moved} 件を内側へ補正"));
    }
    if bm.game() == Mode::Std {
        let map_stars = stars.unwrap_or_else(|| crate::check::stars(bm).unwrap_or(5.0));
        let fast_fixed = flow::calm_sudden_fast_moves(bm, map_stars);
        if fast_fixed > 0 {
            changed = true;
            actions.push(format!("急に押しにくい速い移動 {fast_fixed} 件を補正"));
        }
    }

    // 3. 20ms 以内の拍ずれをスナップ
    let mut snapped = 0usize;
    for i in 0..bm.objects.len() {
        let (err, target) = snap_error_and_target(bm, bm.objects[i].time);
        if err > 2.0 && err <= 20.0 && target >= 0 {
            let o = &mut bm.objects[i];
            let delta = target - o.time;
            if o.kind != Kind::Circle {
                if (o.end_time + delta) as f64 > audio_ms {
                    continue;
                }
                o.end_time += delta;
            }
            o.time = target;
            snapped += 1;
        }
    }
    if snapped > 0 {
        bm.objects.sort_by_key(|o| (o.time, o.x));
        changed = true;
        actions.push(format!("拍ずれのノーツ {snapped} 件を最寄り拍へスナップ"));
    }

    // 4. スライダー長と速度の整合
    let mut fixed_sliders = 0usize;
    for i in 0..bm.objects.len() {
        if bm.objects[i].kind == Kind::Slider {
            let dur = bm.slider_duration(&bm.objects[i]);
            if dur.is_finite() && dur > 0.0 {
                let want = (bm.objects[i].time as f64 + dur).round() as i32;
                if (want - bm.objects[i].end_time).abs() > 3 {
                    bm.objects[i].end_time = want;
                    fixed_sliders += 1;
                }
            }
        }
    }
    if fixed_sliders > 0 {
        changed = true;
        actions.push(format!("スライダー長 {fixed_sliders} 件を速度と同期"));
    }

    // 5. 安全に解消できる重なり（長押し/スピナー短縮・同座標重複削除）
    let keys = bm.keys();
    let mut overlap_fixed = 0usize;
    if let Some(k) = keys {
        let mut last_idx: Vec<Option<usize>> = vec![None; k as usize];
        let mut drop_flags = vec![false; bm.objects.len()];
        for i in 0..bm.objects.len() {
            let c = bm.objects[i].column(k) as usize;
            if let Some(pi) = last_idx[c] {
                let next_t = bm.objects[i].time;
                if next_t < bm.objects[pi].end() + 30 {
                    if bm.objects[pi].kind == Kind::Hold && next_t - bm.objects[pi].time >= 85 {
                        bm.objects[pi].end_time = next_t - 35;
                        overlap_fixed += 1;
                    } else if bm.objects[i].kind == Kind::Circle
                        && bm.objects[pi].kind == Kind::Circle
                        && next_t - bm.objects[pi].time < 30
                    {
                        drop_flags[i] = true;
                        overlap_fixed += 1;
                        continue;
                    }
                }
            }
            last_idx[c] = Some(i);
        }
        if drop_flags.iter().any(|&d| d) {
            let mut idx = 0;
            bm.objects.retain(|_| {
                let keep = !drop_flags[idx];
                idx += 1;
                keep
            });
        }
    } else {
        for i in 1..bm.objects.len() {
            let next_t = bm.objects[i].time;
            if bm.objects[i - 1].kind == Kind::Spinner
                && next_t < bm.objects[i - 1].end_time + 10
                && next_t - bm.objects[i - 1].time >= 660
            {
                bm.objects[i - 1].end_time = next_t - 10;
                overlap_fixed += 1;
            }
        }
    }
    if overlap_fixed > 0 {
        changed = true;
        actions.push(format!("重なり・近すぎ {overlap_fixed} 件を解消"));
    }

    // 5b. スピナーの長さ・終了後の回復間隔補正
    if bm.game() == Mode::Std {
        let mut spin_fixed = 0usize;
        for i in 0..bm.objects.len() {
            if bm.objects[i].kind != Kind::Spinner {
                continue;
            }
            let next_t = bm.objects.get(i + 1).map(|n| n.time);
            let need_end = next_t.map(|t| {
                let beat = bm.red_at(bm.objects[i].end_time as f64).beat_length;
                t - (beat * 2.0).ceil() as i32
            });
            let o = &mut bm.objects[i];
            let too_tight = need_end.is_some_and(|w| o.end_time > w);
            let new_end = need_end.map_or(o.end_time, |w| o.end_time.min(w));
            if new_end - o.time < 650 {
                o.kind = Kind::Circle;
                o.end_time = 0;
                spin_fixed += 1;
            } else if too_tight {
                o.end_time = new_end;
                spin_fixed += 1;
            }
        }
        if spin_fixed > 0 {
            changed = true;
            actions.push(format!("スピナーの長さ・直後間隔 {spin_fixed} 件を補正"));
        }
    }

    // 6. 休憩区間の同期
    if breaks_need_sync(bm) {
        generate::set_breaks(bm);
        changed = true;
        actions.push("休憩区間をノーツ配置に合わせて更新".into());
    }

    // 7. プレビュー開始位置
    if bm.preview_time < 0 || bm.preview_time as f64 > audio_ms {
        bm.preview_time = default_preview_ms;
        changed = true;
        actions.push("プレビュー開始位置を設定".into());
    }

    (changed, actions)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::osufile::{HitObject, TimingPoint};

    fn std_map(objs: Vec<HitObject>) -> Beatmap {
        Beatmap {
            mode: 0,
            cs: 4.0,
            timing: vec![TimingPoint::red(0.0, 500.0, 4)],
            objects: objs,
            preview_time: 1000,
            ..Default::default()
        }
    }

    #[test]
    fn detects_and_fixes_common_std_issues() {
        let mut bm = std_map(vec![
            HitObject::circle(-50, 100, 100),
            HitObject::circle(508, -20, 420), // 8ms ずれ + 画面外
            HitObject::circle(60_000, 200, 200),
        ]);
        let before = check_map(&bm, 50_000.0);
        assert!(before.iter().any(|f| f.code == "before_start"));
        assert!(before.iter().any(|f| f.code == "after_end"));
        assert!(before.iter().any(|f| f.code == "out_of_bounds"));
        assert!(before.iter().any(|f| f.code == "unsnapped"));

        let (changed, actions) = fix_map(&mut bm, 50_000.0, 15_000);
        assert!(changed);
        assert!(!actions.is_empty());
        assert_eq!(bm.objects.len(), 1);
        assert_eq!((bm.objects[0].time, bm.objects[0].x, bm.objects[0].y), (500, 0, 384));
        let after = check_map(&bm, 50_000.0);
        assert!(!after.iter().any(|f| f.code == "out_of_bounds"
            || f.code == "unsnapped"
            || f.code == "before_start"
            || f.code == "after_end"));

        // スピナーの長さ不足・終了後の回復不足も自動修正できる
        let mut s_tight = HitObject::circle(0, 256, 192);
        s_tight.kind = Kind::Spinner;
        s_tight.end_time = 1500;
        let mut s_short = HitObject::circle(4000, 256, 192);
        s_short.kind = Kind::Spinner;
        s_short.end_time = 4300;
        let mut sp = std_map(vec![s_tight, HitObject::circle(2000, 100, 100), s_short]);
        let sp_before = check_map(&sp, 10_000.0);
        assert!(sp_before.iter().any(|f| f.code == "spinner_recovery" && f.fixable));
        assert!(sp_before.iter().any(|f| f.code == "spinner_short" && f.fixable));
        assert!(fix_map(&mut sp, 10_000.0, 1000).0);
        let sp_after = check_map(&sp, 10_000.0);
        assert!(!sp_after.iter().any(|f| f.code == "spinner_recovery" || f.code == "spinner_short"));
        assert_eq!(sp.objects[0].kind, Kind::Spinner);
        assert_eq!(sp.objects[0].end_time, 1000);
        assert_eq!(sp.objects[2].kind, Kind::Circle);
    }

    #[test]
    fn checks_spread_per_mode_and_mania_keys() {
        let ctx = SetContext {
            title: "ねこ",
            artist: "Test",
            title_ascii: "",
            artist_ascii: "Test",
            creator: "mapforge",
            has_background: false,
            audio_ms: 120_000.0,
            kiai_start_ms: Some(40_000),
        };
        let std_hi = std_map(vec![HitObject::circle(0, 100, 100), HitObject::circle(100_000, 200, 200)]);
        let mania_bad_keys = Beatmap {
            mode: 3,
            cs: 3.0,
            timing: vec![TimingPoint::red(0.0, 500.0, 4)],
            objects: vec![HitObject::circle(0, 100, 192), HitObject::circle(60_000, 100, 192)],
            preview_time: 10_000,
            ..Default::default()
        };
        let rep = check_set(&ctx, &[(1, "Insane", 4.5, &std_hi), (2, "3K Hard", 3.2, &mania_bad_keys)]);
        assert!(rep.set_findings.iter().any(|f| f.code == "metadata_ascii" && f.fixable));
        assert!(rep.set_findings.iter().any(|f| f.code == "creator_default"));
        assert!(rep.set_findings.iter().any(|f| f.code == "background_missing"));
        assert!(rep.set_findings.iter().any(|f| f.code == "spread" && f.message.contains("osu!")));
        assert!(rep.maps[1].findings.iter().any(|f| f.code == "mania_keys"));
    }

    #[test]
    fn fixes_mania_hold_overlap_and_breaks() {
        let mut hold = HitObject::circle(0, 64, 192);
        hold.kind = Kind::Hold;
        hold.end_time = 520;
        let mut bm = Beatmap {
            mode: 3,
            cs: 4.0,
            timing: vec![TimingPoint::red(0.0, 500.0, 4)],
            objects: vec![hold, HitObject::circle(500, 64, 192), HitObject::circle(12_000, 64, 192)],
            preview_time: -1,
            ..Default::default()
        };
        let before = check_map(&bm, 20_000.0);
        assert!(before.iter().any(|f| f.code == "overlap" && f.fixable));
        assert!(before.iter().any(|f| f.code == "breaks_sync" && f.fixable));

        let (changed, _) = fix_map(&mut bm, 20_000.0, 5_000);
        assert!(changed);
        assert_eq!(bm.objects[0].end_time, 465);
        assert_eq!(bm.preview_time, 5_000);
        assert!(!bm.breaks.is_empty());
        assert!(drain_ms(&bm) < 12_000);
        assert!(!check_map(&bm, 20_000.0).iter().any(|f| f.code == "overlap" || f.code == "breaks_sync"));
    }

    #[test]
    fn detects_and_fixes_weird_sliders_and_sudden_fast_moves() {
        let weird = HitObject {
            kind: Kind::Slider,
            curve: 'B',
            points: vec![(320, 120), (140, 260), (340, 260), (180, 100), (260, 160)],
            slides: 1,
            length: 300.0,
            end_time: 500,
            ..HitObject::circle(0, 200, 160)
        };
        let bm_raw = Beatmap {
            timing: vec![TimingPoint::red(0.0, 357.14, 4)],
            cs: 4.0,
            ar: 9.6,
            od: 9.1,
            slider_multiplier: 1.8,
            objects: vec![
                weird,
                HitObject::circle(1000, 440, 330),
                HitObject::circle(1089, 50, 70),
                HitObject::circle(50_000, 200, 200),
            ],
            preview_time: 5_000,
            ..Default::default()
        };
        let mut bm = bm_raw;
        let before = check_map_with_stars(&bm, 60_000.0, Some(6.0));
        assert!(before.iter().any(|f| f.code == "slider_weird" && f.fixable));
        assert!(before.iter().any(|f| f.code == "sudden_fast_move" && f.fixable));

        let (changed, actions) = fix_map_with_stars(&mut bm, 60_000.0, 5_000, Some(6.0));
        assert!(changed);
        assert!(actions.iter().any(|a| a.contains("歪な形のスライダー")));
        assert!(actions.iter().any(|a| a.contains("急に押しにくい速い移動")));

        let after = check_map_with_stars(&bm, 60_000.0, Some(6.0));
        assert!(!after.iter().any(|f| f.code == "slider_weird" || f.code == "sudden_fast_move"));
    }
}
