//! AI部分の確認用: setup / parity [cpu] [窓の数] / make 曲 ★ [cpu]
use std::path::Path;
use std::time::Instant;

use anyhow::Result;
use mapforge::ai::{self, Device, Model, Ruleset, decode, mel::Mel, setup};
use mapforge::generate::{Hints, Options, Song};
use mapforge::npz::Npz;

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let device = if a.iter().any(|x| x == "cpu") { Device::Cpu } else { Device::Auto };
    let log = |s: &str| eprintln!("{s}");
    match a[0].as_str() {
        "setup" => setup::setup(Ruleset::Std, &Default::default(), &log),
        "parity" => parity(device, a.iter().filter_map(|x| x.parse().ok()).next().unwrap_or(3)),
        "make" => {
            let (song, audio) = Song::load(Path::new(&a[1]), Hints::default())?;
            let x = ai::listen_track(&audio);
            let t = Instant::now();
            let mut m = Model::open(Ruleset::Std, device, &log)?;
            log(&format!("起動 {:.1}秒", t.elapsed().as_secs_f32()));
            for s in a[2].split(',') {
                let t = Instant::now();
                let made = ai::make_map(
                    &mut m,
                    &song,
                    &x,
                    s.parse()?,
                    &Options::default(),
                    std::env::var("ASK").map_or(ai::Job::Whole, |a| ai::Job::Part {
                        start: 60000,
                        end: 100000,
                        ask: a.parse().unwrap(),
                        jump: None,
                    }),
                    &log,
                )?;
                let b = &made.beatmap;
                println!(
                    "★{:.2} (指示 {:.2}) → {:.2}  {}個  {:.1}秒  {:?}",
                    made.target,
                    made.ask,
                    made.stars,
                    b.objects.len(),
                    t.elapsed().as_secs_f32(),
                    made.issues
                );
                std::fs::write(format!("out/ai-{s}.osu"), b.dumps())?;
            }
            Ok(())
        }
        // trial 曲,曲,… 指示,指示,…: 盛り上がる所だけを作り、指示と実際の★の関係を見る
        "trial" => {
            let mut m = Model::open(Ruleset::Std, device, &log)?;
            for f in a[1].split(',') {
                let (song, audio) = Song::load(Path::new(f), Hints::default())?;
                let x = ai::listen_track(&audio);
                let (start, end) = ai::busiest(&song);
                for (k, ask) in a[2].split(',').enumerate() {
                    let ask: f64 = ask.parse()?;
                    let opt = Options { seed: k as u64 + 1, ..Default::default() };
                    let made = ai::make_map(
                        &mut m,
                        &song,
                        &x,
                        ask,
                        &opt,
                        ai::Job::Part { start, end, ask, jump: None },
                        &|_| {},
                    )?;
                    println!("T {f} {ask} {:.2} {}", made.stars, made.beatmap.objects.len());
                }
            }
            Ok(())
        }
        "batch" => {
            let (song, audio) = Song::load(Path::new(&a[1]), Hints::default())?;
            let x = ai::listen_track(&audio);
            let t = Instant::now();
            let mut m = Model::open(Ruleset::Std, device, &log)?;
            log(&format!("起動 {:.1}秒", t.elapsed().as_secs_f32()));
            let items: Vec<(Options, f64)> =
                a[2].split(',').map(|s| (Options::default(), s.parse::<f64>().unwrap())).collect();
            let t = Instant::now();
            let mades = ai::make_maps_knowing(&mut m, &song, &x, &items, &mut ai::Known::default(), &log)?;
            println!("BATCH {}譜面 合計 {:.1}秒", mades.len(), t.elapsed().as_secs_f32());
            for made in mades {
                let b = &made.beatmap;
                println!(
                    "★{:.2} (指示 {:.2}) → {:.2}  {}個  {:?}",
                    made.target,
                    made.ask,
                    made.stars,
                    b.objects.len(),
                    made.issues
                );
            }
            Ok(())
        }
        x => anyhow::bail!("{x}?"),
    }
}

/// 元の PyTorch 版の記録と、メル・得点・選ぶ単語を比べる。
fn parity(device: Device, windows: usize) -> Result<()> {
    let mut z = Npz::read(std::fs::File::open(".local/golden/clip/ref.npz")?)?;
    let frames = z.take("frames")?.f32();
    let want = z.take("mel")?.f32();
    let audio = mapforge::audio::decode(Path::new(".local/golden/clip/audio.wav"))?;
    let mine = ai::listen_track(&audio);
    let (mut off, mut sum) = (0f32, 0f64);
    let all = decode::windows(mine.len(), None);
    for (w, f) in all.iter().zip(frames.chunks(decode::WINDOW)) {
        for (i, v) in f.iter().enumerate() {
            let d = (mine.get(w.sample + i).copied().unwrap_or(0.0) - v).abs();
            off = off.max(d);
            sum += (d as f64).powi(2);
        }
    }
    println!(
        "音の入力: 窓 {}/{} 最大差 {off:.4} 平均差 {:.5}",
        all.len(),
        frames.len() / decode::WINDOW,
        (sum / frames.len() as f64).sqrt()
    );
    let mel = Mel::new(&std::fs::read(setup::dir().join("mel.bin"))?)?;
    let ours = mel.run(&mine[..decode::WINDOW]);
    println!(
        "音の入力から作ったメルの最大差 {:.4}",
        ours.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max)
    );
    let t = Instant::now();
    let got = mel.run(&frames[..decode::WINDOW]);
    let off = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    println!(
        "メルの最大差 {off:.5} （最大値 {:.2}） {:.0}ms",
        want.iter().fold(0f32, |m, v| m.max(*v)),
        t.elapsed().as_secs_f32() * 1000.0
    );
    let t = Instant::now();
    let mut m = Model::open(Ruleset::Std, device, &|s| println!("{s}"))?;
    println!("起動 {:.1}秒", t.elapsed().as_secs_f32());
    for w in 0..windows {
        let prompt = z.take(&format!("prompt{w}"))?.i64();
        let result = z.take(&format!("result{w}"))?.i64();
        let gold = if w < 3 { z.take(&format!("logits{w}"))?.f32() } else { vec![] };
        let (mut n, mut bad, mut worst) = (prompt.len(), 0, 0f32);
        let t = Instant::now();
        // 正解の単語を順に与えながら、各時点の得点を比べる
        let rules = decode::Rules { first: w == 0, last: true };
        m.write(&frames[w * decode::WINDOW..][..decode::WINDOW], &prompt, rules, |l| {
            if !gold.is_empty() {
                let g = &gold[(n - 1) * l.len()..][..l.len()];
                let top = |x: &[f32]| (0..x.len()).rev().max_by(|a, b| x[*a].total_cmp(&x[*b])).unwrap();
                let avg = |x: &[f32]| x.iter().sum::<f32>() / x.len() as f32;
                let (a, b) = (avg(l), avg(g));
                worst = l.iter().zip(g).map(|(x, y)| (x - a - y + b).abs()).fold(worst, f32::max);
                if top(l) != top(g) {
                    bad += 1;
                    println!("  元の得点での差 {:.3}", g[top(g)] - g[top(l)]);
                }
            }
            n += 1;
            if n < result.len() + 1 { result[n - 1] } else { 2 }
        })?;
        let k = result.len() - prompt.len();
        println!(
            "窓{w}: 前置き{} 続き{k} 選択違い{bad} 得点の最大差{worst:.3} {:.2}秒",
            prompt.len(),
            t.elapsed().as_secs_f32()
        );
    }
    Ok(())
}
