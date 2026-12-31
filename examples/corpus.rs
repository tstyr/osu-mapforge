//! 参考譜面 (.local/ref/tracks) を使った評価と、学習データの書き出し。
//!
//!   cargo run --release --example corpus -- tempo [-v]  拍の検出が作者の拍と合う割合と、位置のずれ
//!   cargo run --release --example corpus -- rhythm      叩く位置の一致度（学習に使っていない曲だけ）
//!   cargo run --release --example corpus -- maps [曲数]  曲だけから譜面を作り、★のずれと検査結果を集計
//!   cargo run --release --example corpus -- style       標準の手本 (default) を作る
//!   cargo run --release --example corpus -- train-data  .local/rhythm_data.npz と tempo_data.npz を作る
//!   cargo run --release --example corpus -- dump 音声 出力.npz   解析の途中結果（検証用）

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use mapforge::analysis::{self, Features, METER, Segment, Tempo, estimate_tempo, extract};
use mapforge::generate::{Engine, Hints, Options, Song, make_map};
use mapforge::npz::{Array, Data, write};
use mapforge::osufile::{Beatmap, Kind, TimingPoint, parse};
use mapforge::rhythm::{self, CIRCLE, Grid, HEAD, HOLD, Listener, NONE, REPEAT, TAIL, is_hit};
use mapforge::style::Style;
use mapforge::{audio, paths};
use rayon::prelude::*;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("tempo") => tempo(args.len() > 1),
        Some("rhythm") => rhythm_agreement(),
        Some("maps") => maps(args.get(1).map_or(Ok(18), |n| n.parse())?),
        Some("style") => build_style(),
        Some("train-data") => train_data(),
        Some("dump") if args.len() == 3 => dump(Path::new(&args[1]), Path::new(&args[2])),
        _ => bail!("使い方はこのファイルの先頭を見てください"),
    }
}

fn build_style() -> Result<()> {
    let all: Vec<_> = tracks()?.iter().flat_map(|j| beatmaps(j).unwrap_or_default()).collect();
    let ok: Vec<_> = all.into_iter().filter(|m| (0.8..9.0).contains(&m.0)).collect();
    let s = Style::build(&ok)?;
    s.save(&paths::style_file("default"))?;
    println!("{} 譜面 / {} ノーツ", s.maps(), s.len());
    Ok(())
}

fn tracks() -> Result<Vec<PathBuf>> {
    let dir = paths::home().join("ref/tracks");
    let mut v: Vec<PathBuf> = std::fs::read_dir(&dir)
        .context("参考譜面がありません。先に scripts/fetch_reference.py を実行してください")?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e == "json"))
        .collect();
    v.sort();
    Ok(v)
}

fn features(json: &Path) -> Result<Features> {
    Ok(extract(&audio::decode(&json.with_extension("opus"))?.mono(analysis::SR)))
}

fn beatmaps(json: &Path) -> Result<Vec<(f64, Beatmap)>> {
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(json)?)?;
    let one = |m: &serde_json::Value| Some((m["stars"].as_f64()?, parse(m["content"].as_str()?)));
    Ok(v.as_array().context("配列ではない")?.iter().filter_map(one).collect())
}

/// 作者が付けた赤線と、そこから数えた拍の時刻(秒)。
fn truth(json: &Path) -> Option<(Vec<TimingPoint>, Vec<f64>)> {
    let all = beatmaps(json).ok()?;
    let ok = all.into_iter().map(|m| m.1).filter(|b| b.has_red() && b.objects.len() > 30);
    let b = ok.max_by_key(|b| b.objects.len())?;
    let end = b.objects.last()?.time as f64;
    let reds: Vec<TimingPoint> =
        b.timing.into_iter().filter(|p| p.uninherited && p.beat_length < 2000.0 && p.time < end).collect();
    let mut beats = vec![];
    for (i, p) in reds.iter().enumerate() {
        let stop = reds.get(i + 1).map_or(end, |n| n.time - 1.0);
        let n = ((stop - p.time) / p.beat_length).ceil().max(0.0) as usize;
        beats.extend((0..n).map(|k| (p.time + k as f64 * p.beat_length) / 1000.0));
    }
    (beats.len() >= 8).then_some((reds, beats))
}

fn is_steady(reds: &[TimingPoint]) -> bool {
    reds.iter().all(|p| (p.beat_length - reds[0].beat_length).abs() < 0.01)
}

/// a の中で t に最も近い点との差
fn nearest(a: &[f64], t: f64) -> f64 {
    let i = a.partition_point(|v| *v < t);
    let d = |k: usize| a.get(k).map_or(f64::MAX, |v| v - t);
    let (lo, hi) = (if i > 0 { d(i - 1) } else { f64::MAX }, d(i));
    if lo.abs() < hi.abs() { lo } else { hi }
}

fn share(v: impl IntoIterator<Item = bool>) -> f64 {
    let (n, k) = v.into_iter().fold((0, 0), |(n, k), b| (n + 1, k + b as usize));
    k as f64 / n.max(1) as f64
}

fn percentile(v: &mut [f64], q: f64) -> f64 {
    v.sort_by(f64::total_cmp);
    v.get(((v.len().max(1) - 1) as f64 * q).round() as usize).copied().unwrap_or(f64::NAN)
}

fn tempo(verbose: bool) -> Result<()> {
    let rows: Vec<(bool, f64, f64, f64)> = tracks()?
        .par_iter()
        .filter_map(|j| {
            let (reds, beats) = truth(j)?;
            let f = features(j).ok()?;
            let t = estimate_tempo(&f, None, None);
            let found = t.beats(f.duration);
            let score = |b: &[f64]| {
                let (lo, hi) = (beats[0] - 0.05, beats[beats.len() - 1] + 0.05);
                let inside = b.iter().filter(|t| **t > lo && **t < hi).count().max(1);
                share(beats.iter().map(|t| nearest(b, *t).abs() < 0.03))
                    * (beats.len() as f64 / inside as f64).min(1.0)
            };
            let resample = |step: f64, start: f64| -> Vec<f64> {
                let n = ((found.len() as f64 - 1.0 - start) / step).ceil() as usize;
                (0..n)
                    .map(|i| {
                        let x = start + i as f64 * step;
                        let k = (x as usize).min(found.len() - 2);
                        found[k] + (found[k + 1] - found[k]) * (x - k as f64)
                    })
                    .collect()
            };
            let s = score(&found);
            let free = [(0.5, 0.0), (2.0, 0.0), (2.0, 1.0), (1.0, 0.5)]
                .map(|(d, o)| score(&resample(d, o)))
                .into_iter()
                .fold(s, f64::max);
            let mut off: Vec<f64> = beats.iter().map(|t| nearest(&found, *t) * 1000.0).collect();
            if verbose {
                let name = j.file_stem()?.to_string_lossy();
                println!("{name} {s:.3} {free:.3} {:.3} {} {:.3}", t.bpm(), t.segments.len(), t.steady);
            }
            Some((is_steady(&reds), s, free, percentile(&mut off, 0.5)))
        })
        .collect();
    for (name, steady) in [("一定のテンポ", true), ("テンポが変わる", false)] {
        let q: Vec<_> = rows.iter().filter(|r| r.0 == steady).collect();
        println!(
            "{name} n={}  拍が一致 {:.3}  倍・半分・裏も許す {:.3}",
            q.len(),
            share(q.iter().map(|r| r.1 > 0.9)),
            share(q.iter().map(|r| r.2 > 0.9))
        );
    }
    let mut off: Vec<f64> = rows.iter().filter(|r| r.0 && r.1 > 0.9).map(|r| r.3).collect();
    println!("位置のずれ(ms) 5/50/95%: {:?}", [0.05, 0.5, 0.95].map(|q| percentile(&mut off, q).round()));
    Ok(())
}

/// 譜面を目盛りのラベルに直す。3つ目は目盛りに乗ったノーツの割合。
fn labels_from_map(bm: &Beatmap) -> Option<(Grid, Vec<u8>, f64)> {
    let reds: Vec<&TimingPoint> = bm.timing.iter().filter(|p| p.uninherited).collect();
    let fine = |p: &&TimingPoint| p.meter == METER as i32 && p.beat_length > 150.0 && p.beat_length < 1500.0;
    if reds.is_empty() || bm.objects.len() < 20 || !reds.iter().all(fine) {
        return None;
    }
    let segments =
        reds.iter().map(|p| Segment { time: p.time / 1000.0, beat_length: p.beat_length / 1000.0 }).collect();
    let tempo = Tempo { segments, steady: 1.0 };
    let lo = bm.objects[0].time as f64 / 1000.0 - 0.5;
    let hi = bm.objects.iter().map(|o| o.end()).max()? as f64 / 1000.0 + 0.5;
    let mut best: Option<(Grid, Vec<u8>, f64)> = None;
    for div in [4, 3] {
        let g = Grid::new(&tempo, lo, hi, div);
        if g.len() < 32 || g.times.windows(2).any(|w| w[1] <= w[0]) {
            return None;
        }
        let near = |ms: f64| {
            let t = ms / 1000.0;
            let i = g.times.partition_point(|v| *v < t).clamp(1, g.len() - 1);
            let i = if t - g.times[i - 1] < g.times[i] - t { i - 1 } else { i };
            ((g.times[i] - t).abs() < 0.012).then_some(i)
        };
        let mut lab = vec![NONE; g.len()];
        let mut hit = 0;
        for o in &bm.objects {
            let Some(i) = near(o.time as f64).filter(|&i| matches!(lab[i], NONE | TAIL)) else {
                continue;
            };
            hit += 1;
            let span = (o.end() - o.time) as f64 / o.slides as f64;
            let marks: Vec<_> = (1..=o.slides).map(|r| near(o.time as f64 + span * r as f64)).collect();
            match marks.last() {
                Some(Some(end)) if o.kind == Kind::Slider && *end > i => {
                    lab[i] = HEAD;
                    lab[i + 1..*end].fill(HOLD);
                    for m in marks.iter().flatten().filter(|m| **m > i && *m < end) {
                        lab[*m] = REPEAT;
                    }
                    lab[*end] = TAIL;
                }
                _ => lab[i] = CIRCLE, // 目盛りより短いスライダーも円として扱う
            }
        }
        let frac = hit as f64 / bm.objects.len() as f64;
        if best.as_ref().is_none_or(|b| frac > b.2 + 0.03) {
            best = Some((g, lab, frac));
        }
    }
    best.filter(|b| b.2 >= 0.9)
}

/// 学習・評価に使える譜面: (★, 目盛り, ラベル)
fn labelled(json: &Path) -> Vec<(f64, Grid, Vec<u8>)> {
    let maps = beatmaps(json).unwrap_or_default();
    let ok = maps.into_iter().filter(|m| m.0 > 0.8 && m.0 < 9.0);
    ok.filter_map(|(s, b)| labels_from_map(&b).map(|(g, l, _)| (s, g, l))).collect()
}

fn rhythm_agreement() -> Result<()> {
    let held_out: Vec<PathBuf> = tracks()?.into_iter().step_by(5).collect();
    let rows: Vec<[f64; 3]> = held_out
        .par_iter()
        .flat_map_iter(|j| {
            let f = features(j).ok();
            labelled(j).into_iter().filter_map(move |(stars, g, lab)| {
                let f = f.as_ref()?;
                let truth: Vec<bool> = lab.iter().map(|l| is_hit(*l)).collect();
                let n = truth.iter().filter(|t| **t).count();
                let mut rng = fastrand::Rng::with_seed(0);
                let weight: &[f32] = if g.div == 4 { &[1.0, 0.05, 0.6, 0.05] } else { &[1.0, 0.1, 0.3] };
                let beat: Vec<f32> = g.pos.iter().map(|p| weight[p % g.div] + 0.3 * rng.f32()).collect();
                let f1 = |p: Vec<bool>| {
                    let both = p.iter().zip(&truth).filter(|x| *x.0 && *x.1).count();
                    2.0 * both as f64 / (p.iter().filter(|x| **x).count() + n) as f64
                };
                let rules = rhythm::by_rules(f, &g, stars, n, None).into_iter().map(is_hit).collect();
                Some([
                    f1(rules),
                    f1(Listener::new(f, &g, stars).choose(n, None)),
                    f1(rhythm::pick(&beat, n, 1, 0)),
                ])
            })
        })
        .collect();
    let avg = |k: usize| rows.iter().map(|r| r[k]).sum::<f64>() / rows.len() as f64;
    println!(
        "{} 譜面  一致度(F1)  ルール {:.3}  学習 {:.3}  拍だけ {:.3}",
        rows.len(),
        avg(0),
        avg(1),
        avg(2)
    );
    Ok(())
}

fn maps(count: usize) -> Result<()> {
    const STARS: [f64; 4] = [2.2, 3.5, 5.0, 6.2];
    let style = Arc::new(Style::load(&paths::style_file("default"))?);
    let songs: Vec<PathBuf> = tracks()?.into_iter().step_by(5).take(count).collect();
    let started = std::time::Instant::now();
    let rows: Vec<(Engine, f64, f64, usize, f64)> = songs
        .par_iter()
        .flat_map_iter(|j| {
            let song = features(j).and_then(|f| Song::from_features(f, Hints::default())).ok();
            let mut out = vec![];
            for engine in [Engine::Rule, Engine::Style] {
                for x in STARS {
                    let opt = Options { engine, style: Some(style.clone()), ..Default::default() };
                    match song.as_ref().map(|s| make_map(s, x, &opt, &|_| {})) {
                        Some(Ok(m)) => {
                            let gap = m.beatmap.objects.windows(2).map(|w| w[1].time - w[0].time).max();
                            let gap = gap.unwrap_or(0) as f64 / 1000.0;
                            out.push((engine, x, (m.stars - x).abs(), m.issues.len(), gap));
                        }
                        _ => println!("失敗: {}", j.display()),
                    }
                }
            }
            out
        })
        .collect();
    println!("{} 譜面 {:.1} 秒", rows.len(), started.elapsed().as_secs_f64());
    for engine in [Engine::Rule, Engine::Style] {
        for x in STARS {
            let q: Vec<_> = rows.iter().filter(|r| r.0 == engine && r.1 == x).collect();
            let mut off: Vec<f64> = q.iter().map(|r| r.2).collect();
            let mut gap: Vec<f64> = q.iter().map(|r| r.4).collect();
            println!(
                "{engine:?} ★{x}  ★のずれ 中央 {:.2} / 90% {:.2}  検査で問題 {}/{}  最長の空き 中央 {:.1}秒 最大 {:.1}秒",
                percentile(&mut off, 0.5),
                percentile(&mut off, 0.9),
                q.iter().filter(|r| r.3 > 0).count(),
                q.len(),
                percentile(&mut gap, 0.5),
                percentile(&mut gap, 1.0)
            );
        }
    }
    Ok(())
}

fn save(path: &Path, arrays: &[(&str, Array)]) -> Result<()> {
    write(std::io::BufWriter::new(std::fs::File::create(path)?), arrays)?;
    println!("{}", path.display());
    Ok(())
}

fn train_data() -> Result<()> {
    let tracks = tracks()?;
    type Row = (Vec<(f64, Grid, Vec<u8>, Vec<f32>)>, Option<(Vec<f64>, i64)>, Option<(Vec<f64>, i64)>);
    let rows: Vec<Row> = tracks
        .par_iter()
        .map(|j| {
            let Ok(f) = features(j) else {
                return Default::default();
            };
            let maps = labelled(j)
                .into_iter()
                .map(|(s, g, l)| {
                    let x = rhythm::static_inputs(&f, &g, s).into_raw_vec_and_offset().0;
                    (s, g, l, x)
                })
                .collect();
            let Some((reds, _)) = truth(j).filter(|t| is_steady(&t.0)) else {
                return (maps, None, None);
            };
            let (beat, first) = (reds[0].beat_length / 1000.0, reds[0].time / 1000.0);
            let cands = analysis::tempo_candidates(&f);
            let answer = cands.iter().rposition(|(b, p, _)| {
                let off = (p - first + beat / 2.0).rem_euclid(beat) - beat / 2.0;
                (b * beat / 60.0 - 1.0).abs() < 0.0008 && off.abs() < 0.12 * beat
            });
            let tempo = answer.map(|a| (cands.into_iter().flat_map(|c| c.2).collect(), a as i64));
            let n = (first / beat).floor();
            let bar = (reds[0].meter == 4).then(|| {
                let x = analysis::bar_candidates(&f, first - n * beat, beat);
                (x.as_flattened().to_vec(), (n as i64).rem_euclid(4))
            });
            (maps, tempo, bar)
        })
        .collect();

    let (mut x, mut y, mut song, mut map, mut meta) = (vec![], vec![], vec![], vec![], vec![]);
    let (mut tx, mut ty, mut tn, mut bx, mut by) = (vec![], vec![], vec![], vec![], vec![]);
    for (s, (maps, tempo, bar)) in rows.into_iter().enumerate() {
        for (stars, g, lab, inputs) in maps {
            let hits = lab.iter().filter(|l| is_hit(**l)).count() as f64;
            song.extend(vec![s as i32; lab.len()]);
            map.extend(vec![(meta.len() / 3) as i32; lab.len()]);
            meta.extend([s as f64, stars, hits / (g.times[g.len() - 1] - g.times[0]).max(1.0)]);
            y.extend(lab.iter().map(|l| *l as i8));
            x.extend(inputs);
        }
        if let Some((v, a)) = tempo {
            tn.push((v.len() / 23) as i64);
            tx.extend(v);
            ty.push(a);
        }
        if let Some((v, a)) = bar {
            bx.extend(v);
            by.push(a);
        }
    }
    println!("{} 譜面 {} 目盛り / テンポ {} 曲 / 小節 {} 曲", meta.len() / 3, y.len(), ty.len(), by.len());
    let i64s = |v: Vec<i64>| Array::new(&[v.len()], Data::I64(v));
    save(
        &paths::home().join("tempo_data.npz"),
        &[
            ("tempo_x", Array::new(&[tx.len() / 23, 23], Data::F64(tx))),
            ("tempo_n", i64s(tn)),
            ("tempo_y", i64s(ty)),
            ("bar_x", Array::new(&[by.len(), METER, 8], Data::F64(bx))),
            ("bar_y", i64s(by)),
        ],
    )?;
    save(
        &paths::home().join("rhythm_data.npz"),
        &[
            ("X", Array::new(&[y.len(), 32], Data::F32(x))),
            ("Y", Array::new(&[y.len()], Data::I8(y))),
            ("song", Array::new(&[song.len()], Data::I32(song))),
            ("map", Array::new(&[map.len()], Data::I32(map))),
            ("meta", Array::new(&[meta.len() / 3, 3], Data::F64(meta))),
        ],
    )
}

fn dump(src: &Path, dst: &Path) -> Result<()> {
    let a = audio::decode(src)?;
    let y = a.mono(analysis::SR);
    let f = extract(&y);
    let t = estimate_tempo(&f, None, None);
    let rows = |v: &[Vec<f32>]| Array::new(&[v.len(), v[0].len()], Data::F32(v.concat()));
    save(
        dst,
        &[
            ("y", Array::new(&[y.len()], Data::F32(y))),
            ("left", Array::new(&[a.channels[0].len()], Data::F32(a.channels[0].clone()))),
            ("onset", rows(&f.onset)),
            ("chroma", rows(&f.chroma)),
            ("timbre", rows(&f.timbre)),
            ("loud", Array::new(&[f.loud.len()], Data::F32(f.loud.clone()))),
            (
                "tempo",
                Array::new(
                    &[t.segments.len(), 2],
                    Data::F64(t.segments.iter().flat_map(|s| [s.time, s.beat_length]).collect()),
                ),
            ),
        ],
    )
}
