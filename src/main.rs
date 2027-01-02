use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result};
use clap::{Args, Parser, Subcommand, ValueEnum};
use mapforge::ai::{self, Device, Ruleset};
use mapforge::generate::{Engine, Hints, Options, PRESETS};
use mapforge::osufile::Mode;
use mapforge::project::{self, Maker, Project, Set, plan};
use mapforge::roman::romanize;
use mapforge::style::Style;
use mapforge::{background, check, paths, video, web};

/// 好きな曲から osu! の譜面を作る。何も付けずに起動すると、ブラウザの画面が開きます。
#[derive(Parser)]
#[command(version)]
struct Cli {
    #[command(subcommand)]
    cmd: Option<Cmd>,
}

#[derive(Subcommand)]
enum Cmd {
    /// ブラウザの画面を開く
    Ui {
        #[arg(long, default_value_t = 7270)]
        port: u16,
        /// ブラウザを自動で開かない
        #[arg(long)]
        no_open: bool,
        /// このPCだけから開く（別端末からつなげない）
        #[arg(long)]
        local: bool,
        #[command(flatten)]
        on: Where,
    },
    /// 曲から .osz を作る
    Make(Box<Make>),
    /// 好きな譜面 (.osz / .osu / フォルダ) を手本にする。省略すると、入っている osu! の譜面を使う
    Learn {
        paths: Vec<PathBuf>,
        /// 手本の名前
        #[arg(long)]
        name: Option<String>,
    },
    /// AIを使えるようにする（約 0.9GB をダウンロード）
    AiSetup {
        #[command(flatten)]
        which: Which,
    },
    /// AIがこのPCで正しく動くかと、その速さを確かめる
    AiTest {
        #[command(flatten)]
        which: Which,
        #[command(flatten)]
        on: Where,
    },
    /// 使えるGPUを表示する
    Gpus,
    /// 譜面 (.osz) をオートで遊ぶ動画を作る（最初の1回だけ、約 35MB をダウンロード）
    Video {
        osz: PathBuf,
        /// 難易度名。1つしか入っていなければ省略できる
        version: Option<String>,
        /// 使うスキン (.osk)。省略すると、画面で選んだもの
        #[arg(long)]
        skin: Option<PathBuf>,
        /// 出力先の .mp4。省略すると .osz の隣
        #[arg(long)]
        out: Option<PathBuf>,
    },
}

#[derive(Args)]
struct Where {
    /// AIに使うGPUの番号（mapforge gpus で確認）。省略すると専用メモリが最も多いもの
    #[arg(long)]
    gpu: Option<i32>,
    /// AIをCPUで動かす
    #[arg(long, conflicts_with = "gpu")]
    cpu: bool,
}

impl Where {
    fn device(&self) -> Device {
        match self.gpu {
            Some(id) => Device::Gpu(id),
            None if self.cpu => Device::Cpu,
            None => Device::Auto,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum How {
    /// A: ルールだけ
    Rule,
    /// B: 手本＋学習リズム
    Style,
    /// C: AI
    Ai,
}

#[derive(Args)]
struct Make {
    audio: PathBuf,
    /// 目標の★。いくつでも並べられる。省略すると Easy〜Extra の5つ
    #[arg(long, num_args = 1..)]
    stars: Vec<f64>,
    /// 遊び方。並べると1つのセットにまとめて作る（osu, taiko, catch, 4k〜10k）。
    /// 「4k:2.3,3.5」のように書くと、その遊び方だけ別の★にできる
    #[arg(long, num_args = 1.., default_value = "osu", value_parser = parse_set)]
    mode: Vec<Set>,
    /// 「--mode 4k」などと同じ
    #[arg(long, hide = true, value_parser = clap::value_parser!(u8).range(4..=10), conflicts_with = "mode")]
    keys: Option<u8>,
    /// 作り方。省略すると style（osu! 以外の譜面は、そのとき rule）
    #[arg(long, value_enum)]
    engine: Option<How>,
    /// osu!mania の長押しの割合（0〜1）
    #[arg(long)]
    holds: Option<f64>,
    /// 手本の名前か .npz のパス
    #[arg(long, default_value = "default")]
    style: String,
    #[arg(long)]
    bpm: Option<f64>,
    /// 1拍目の位置 (ms)
    #[arg(long, allow_negative_numbers = true)]
    offset: Option<f64>,
    /// 1拍の分割
    #[arg(long, value_parser = ["3", "4"])]
    div: Option<String>,
    /// ノーツの量の倍率
    #[arg(long, default_value_t = 1.0)]
    density: f64,
    #[arg(long, default_value_t = 1)]
    seed: u64,
    #[arg(long)]
    title: Option<String>,
    #[arg(long)]
    artist: Option<String>,
    /// osu! の英字欄に入れる曲名。省略すると読みから付ける
    #[arg(long)]
    title_ascii: Option<String>,
    #[arg(long)]
    artist_ascii: Option<String>,
    /// 譜面の作者名。次からも使う
    #[arg(long)]
    creator: Option<String>,
    /// 曲の音量を自動でそろえない
    #[arg(long)]
    keep_volume: bool,
    /// 背景の画像。省略すると、曲に埋め込まれた画像
    #[arg(long)]
    background: Option<PathBuf>,
    /// AI: ★が狙いに近くなるまで作り直す
    #[arg(long)]
    careful: bool,
    /// AI（osu!）: ジャンプ主体・すっきり寄りの配置に整える（短連打や短いスライダーを抑える）
    #[arg(long)]
    clean: bool,
    /// 出力先のフォルダか .osz の名前
    #[arg(long, default_value = "out")]
    out: PathBuf,
    /// 途中経過も表示する
    #[arg(short, long)]
    verbose: bool,
    #[command(flatten)]
    on: Where,
}

fn make(a: Make) -> Result<()> {
    println!("曲を解析しています…");
    if let Some(c) = &a.creator {
        project::set_creator(c)?;
    }
    let hints = Hints { bpm: a.bpm, offset_ms: a.offset, div: a.div.and_then(|d| d.parse().ok()) };
    let mut p = Project::open(&a.audio, hints)?;
    if a.keep_volume && p.louder != 0.0 {
        p.set_level(&a.audio, false)?;
    }
    if p.louder != 0.0 {
        println!("曲の音量を {:+.1}dB 変えました（--keep-volume で元のまま）", p.louder);
    }
    let s = &mut p.song;
    s.title = a.title.unwrap_or_else(|| s.title.clone());
    s.artist = a.artist.unwrap_or_else(|| s.artist.clone());
    s.title_ascii = a.title_ascii.unwrap_or_else(|| romanize(&s.title));
    s.artist_ascii = a.artist_ascii.unwrap_or_else(|| romanize(&s.artist));
    if let Some(f) = a.background {
        p.background = Some(Arc::new(background::prepare(&read(&f)?)?));
    }
    let t = &p.song.tempo;
    println!(
        "BPM {:.3}  1拍目 {:.0}ms  テンポ区間 {}  1拍を{}分割",
        t.bpm(),
        t.segments[0].time * 1000.0,
        t.segments.len(),
        p.song.div
    );
    anyhow::ensure!(a.holds.is_none_or(|h| (0.0..=1.0).contains(&h)), "--holds は 0〜1 で指定してください");
    let engine = match a.engine.unwrap_or(How::Style) {
        How::Rule => Engine::Rule,
        How::Style => Engine::Style,
        How::Ai => Engine::Ai,
    };
    let usual = if a.stars.is_empty() { PRESETS.map(|p| p.1).to_vec() } else { a.stars };
    let mut sets = a.keys.map_or(a.mode, |k| vec![(Mode::Mania(k), vec![])]);
    sets.iter_mut().filter(|s| s.1.is_empty()).for_each(|s| s.1 = usual.clone());
    let all = || sets.iter().flat_map(|s| &s.1);
    anyhow::ensure!(all().all(|x| (1.0..=9.0).contains(x)), "★は 1〜9 で指定してください");
    anyhow::ensure!(all().count() <= web::MAX_MAPS, "1曲に入れられる譜面は{}個までです", web::MAX_MAPS);
    let mania = sets.iter().any(|s| s.0.keys().is_some());
    anyhow::ensure!(a.holds.is_none() || mania, "--holds は osu!mania の譜面を作るときだけ使えます");
    let mut style = None;
    if engine == Engine::Style && sets.iter().any(|s| s.0 == Mode::Std) {
        style = paths::find_style(&a.style)?.map(|f| Style::load(&f)).transpose()?.map(Arc::new);
        if style.is_none() {
            println!("手本がまだ無いので、配置はルールで作ります（mapforge learn で手本を作れます）");
        }
    }
    let first = Options {
        engine,
        style,
        seed: a.seed,
        density: a.density,
        careful: a.careful,
        clean: a.clean,
        ..Default::default()
    };
    let todo = plan(&first, sets, a.holds, ai::setup::ready);
    let mut maker = Maker::new(a.on.device(), Arc::default());
    let mut made = vec![];
    let show = a.verbose || engine == Engine::Ai;
    let mut told = None;
    let mut iter = todo.into_iter().peekable();
    while let Some((opt, x)) = iter.next() {
        if engine == Engine::Ai && opt.engine != Engine::Ai && told != Some(opt.mode) {
            let n = Ruleset::of(opt.mode).name();
            println!("{n} 用のAIがまだ無いので、ルールで作ります（mapforge ai-setup {n} で入れられます）");
            told = Some(opt.mode);
        }
        let mut batch = vec![(opt, x)];
        if batch[0].0.engine == Engine::Ai {
            while batch.len() < ai::model::MAX_BATCH
                && iter.peek().is_some_and(|(o, _)| {
                    o.engine == Engine::Ai
                        && o.mode == batch[0].0.mode
                        && o.slider == batch[0].0.slider
                        && o.clean == batch[0].0.clean
                })
            {
                batch.push(iter.next().unwrap());
            }
        }
        let mades = maker.make_many(&p, &batch, &|s| {
            if show {
                println!("  {s}");
            }
        })?;
        for (m, (_, x)) in mades.into_iter().zip(batch) {
            let b = &m.beatmap;
            println!(
                "[{}] ★{:.2}（目標 {x}） {} ノーツ  最大 {:.0}pp 相当",
                b.version,
                m.stars,
                b.objects.len(),
                check::max_pp(b)?
            );
            m.issues.iter().take(5).for_each(|i| println!("  注意: {i}"));
            made.push(m);
        }
    }
    let (name, bytes) = p.package(&made)?;
    let to = if a.out.extension().is_some_and(|e| e == "osz") { a.out } else { a.out.join(name) };
    if let Some(d) = to.parent() {
        std::fs::create_dir_all(d)?;
    }
    std::fs::write(&to, bytes)?;
    println!("完成: {}", to.display());
    Ok(())
}

/// 「4k」か「4k:2.3,3.5」
fn parse_set(s: &str) -> Result<Set, String> {
    let (mode, stars) = s.split_once(':').unwrap_or((s, ""));
    let star = |x: &str| x.trim().parse().map_err(|_| format!("「{x}」は★の数ではありません"));
    let stars = stars.split(',').filter(|x| !x.trim().is_empty()).map(star).collect::<Result<_, _>>()?;
    Ok((mode.parse()?, stars))
}

/// 名前か、前の版の --mania で選ぶ
#[derive(Args)]
struct Which {
    /// どの遊び方のAIか: osu, taiko, catch, mania
    #[arg(default_value = "osu", value_parser = parse_rules)]
    rules: Ruleset,
    #[arg(long, hide = true, conflicts_with = "rules")]
    mania: bool,
}

impl Which {
    fn get(&self) -> Ruleset {
        if self.mania { Ruleset::Mania } else { self.rules }
    }
}

fn parse_rules(s: &str) -> Result<Ruleset, String> {
    let found = Ruleset::ALL.into_iter().find(|r| r.name() == s);
    found.ok_or("osu、taiko、catch、mania のどれかにしてください".into())
}

fn read(f: &Path) -> Result<Vec<u8>> {
    std::fs::read(f).with_context(|| format!("{} を読めません", f.display()))
}

fn video(osz: PathBuf, version: Option<String>, skin: Option<PathBuf>, out: Option<PathBuf>) -> Result<()> {
    let bytes = read(&osz)?;
    let skin = match skin {
        Some(f) => Some(read(&f)?),
        None => video::skin()?,
    };
    let version = match (version, video::versions(&bytes)?) {
        (Some(v), _) => v,
        (None, mut all) if all.len() == 1 => all.remove(0),
        (None, all) => anyhow::bail!("難易度名を付けてください: {}", all.join(" / ")),
    };
    let out = out.unwrap_or_else(|| {
        let stem = osz.file_stem().unwrap_or_default().to_string_lossy();
        osz.with_file_name(format!("{stem} [{}].mp4", mapforge::osufile::safe_name(&version)))
    });
    let (stop, say) = (Default::default(), |s: &str| println!("{s}"));
    if !video::ready() {
        video::setup(&stop, &say)?;
    }
    video::render(&bytes, &version, skin.as_deref(), &out, &stop, &say)?;
    println!("完成: {}", out.display());
    Ok(())
}

fn main() {
    let say = |s: &str| println!("{s}");
    let run = || -> Result<()> {
        match Cli::parse().cmd {
            None => web::serve(7270, true, false, Device::Auto),
            Some(Cmd::Ui { port, no_open, local, on }) => web::serve(port, !no_open, local, on.device()),
            Some(Cmd::Make(a)) => make(*a),
            Some(Cmd::Learn { mut paths, name }) => {
                let given = !paths.is_empty();
                if !given {
                    paths = mapforge::paths::osu_songs();
                    anyhow::ensure!(
                        !paths.is_empty(),
                        "osu! の譜面が見つかりません。フォルダを指定してください"
                    );
                }
                let name = match name {
                    Some(n) => mapforge::osufile::safe_name(&n),
                    None if given => anyhow::bail!("--name で手本の名前を付けてください"),
                    None => mapforge::paths::FROM_OSU.into(),
                };
                let s = web::learn_from(&paths, &name, &say)?;
                println!("{} 譜面 / {} ノーツを「{name}」として覚えました", s.maps(), s.len());
                Ok(())
            }
            Some(Cmd::Video { osz, version, skin, out }) => video(osz, version, skin, out),
            Some(Cmd::AiSetup { which }) => ai::setup::setup(which.get(), &Default::default(), &say),
            Some(Cmd::AiTest { which, on }) => {
                let (rules, n) = (which.get(), which.get().name());
                anyhow::ensure!(ai::setup::ready(rules), "先に mapforge ai-setup {n} を実行してください");
                let mut m = ai::Model::open(rules, on.device(), &say)?;
                let off = m.self_test(usize::MAX)?;
                println!("計算は正しいです（正解とのずれ {off:.2}、1 まで許容）");
                let speed = m.speed()?;
                println!("{} で 1秒に {speed:.0} 単語", m.device());
                println!("目安: 4分の曲の1譜面で 1万5千単語ほど");
                Ok(())
            }
            Some(Cmd::Gpus) => {
                let all = ai::gpu::list();
                let best = ai::gpu::best(&all).map(|g| g.id);
                if all.is_empty() {
                    println!("使えるGPUが見つかりません（AIはCPUで動きます）");
                }
                for g in &all {
                    let mark = if Some(g.id) == best { "  ← 自動で選ばれます" } else { "" };
                    println!("{}: {}  専用 {}MB / 共有 {}MB{mark}", g.id, g.name, g.vram, g.shared);
                }
                Ok(())
            }
        }
    };
    if let Err(e) = run() {
        eprintln!("エラー: {e:#}");
        if std::env::args().len() == 1 {
            // ダブルクリックで起動したとき、読む前に窓が閉じないように待つ
            eprintln!("Enter を押すと閉じます");
            let _ = std::io::stdin().read_line(&mut String::new());
        }
        std::process::exit(1);
    }
}
