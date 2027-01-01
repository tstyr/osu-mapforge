//! osu!taiko の譜面をルールで作る。どの目盛りを叩くか、ドンとカツのどちらにするか、
//! 大音符と連打をどこに置くかを、音の帯域ごとの強さから決める。

use anyhow::{Result, bail};

use crate::analysis::{FPS, METER};
use crate::check;
use crate::generate::{Made, Options, Song, active_ticks, lookup1, set_breaks, timing_shell};
use crate::mania::even_scroll;
use crate::math::*;
use crate::osufile::{Beatmap, CLAP, FINISH, HitObject, Kind, TimingPoint};
use crate::rhythm::Grid;

pub const WHISTLE: i32 = 2;
/// 連打の始まりの x。位置は見た目に出ないが、長い連打も画面に収まるよう左端から折り返す
pub const ROLL_X: i32 = 0;
/// でんでんの、いちばん短い長さ (ms)
pub const MIN_BALLOON: i32 = 300;
/// OD と HP。ランク譜面の基準（Kantan は OD 3 以下・HP 8 以上、Inner Oni は OD 6 以上・HP 5 以上など）に合わせる
const OD: [f64; 10] = [2.0, 2.5, 3.5, 4.2, 4.8, 5.2, 5.8, 6.2, 6.5, 7.0];
const HP: [f64; 10] = [8.5, 8.3, 7.7, 6.8, 6.3, 5.7, 5.5, 5.2, 5.0, 5.0];
/// カツの割合
const KATS: f64 = 0.42;

/// 譜面の設定（OD など）。bm には osu! 用の値が入っている。AIで作るときも使う。
pub fn settings(bm: &mut Beatmap, stars: f64) {
    (bm.od, bm.hp) = (lookup1(&OD, stars), lookup1(&HP, stars));
    // ノーツの間隔が見やすい、どの難易度でも使われる速さ
    bm.slider_multiplier = 1.4;
    (bm.cs, bm.ar) = (5.0, 5.0); // taiko では使われない
}

pub fn make_map(song: &Song, stars: f64, opt: &Options, log: &dyn Fn(&str)) -> Result<Made> {
    let stars = stars.clamp(1.0, 9.0);
    let g = Grid::new(&song.tempo, (song.start - 0.05).max(0.0), song.end, song.div);
    let act = active_ticks(song, &g);
    let seconds: f64 = g.beat.iter().zip(&act).filter(|x| *x.1).map(|x| x.0 / g.div as f64).sum();
    if seconds < 3.0 {
        bail!("譜面を置ける区間がほとんどありません");
    }
    let mut shell = timing_shell(song, stars, opt);
    if g.div == 3 {
        shell.tick_rate = 3.0; // 連打の刻みも3連にする
    }
    let ear = Ear::new(song, &g, opt.seed);
    let mut best: Option<Made> = None;
    let mut plain: Option<Made> = None; // 流儀を借りる前のいちばん良いもの
    // 詰め方や色の変え方をどの★の流儀で許すか。遅い曲で★が届かないときは、上の★の流儀を借りる
    let mut manner = stars;
    while manner < stars + 3.1 {
        let plan = Plan::new(&ear, &g, &act, manner, opt.density.clamp(0.25, 4.0));
        if plan.most == 0 {
            manner += 0.5; // やさしい譜面では使わない所にしか音がない
            continue;
        }
        let run = |want: usize, best: &mut Option<Made>| -> Result<f64> {
            let mut bm = Beatmap { objects: plan.write(want), ..shell.clone() };
            even_scroll(&mut bm);
            fit_rolls(&mut bm);
            set_breaks(&mut bm);
            let got = check::stars(&bm)?;
            log(&format!("★{got:.2}（目標 {stars:.2}）  {} ノーツ", bm.objects.len()));
            if best.as_ref().is_none_or(|b| (got - stars).abs() < (b.stars - stars).abs()) {
                bm.version = opt.mode.level(stars);
                *best = Some(Made {
                    beatmap: bm,
                    stars: got,
                    target: stars,
                    issues: vec![],
                    borrowed: 0.0,
                    ask: stars,
                });
            }
            Ok(got)
        };
        let (mut few, mut many) = (8.min(plan.most), plan.most);
        let top = run(many, &mut best)?;
        if top < stars - CLOSE {
            plain = plain.or_else(|| best.clone()); // もう増やせない
            manner += 0.5;
            continue;
        }
        let (mut low, mut high) = (0.0, top);
        for k in 0..14 {
            if (best.as_ref().unwrap().stars - stars).abs() < CLOSE || many - few < 2 {
                break;
            }
            // ★は数に近い増え方をする。片側だけが縮み続けないよう、半分ずつにも分ける
            let share = ((stars - low) / (high - low).max(1e-6)).clamp(0.05, 0.95);
            let share = if k % 3 == 2 { 0.5 } else { share };
            let want = few + (((many - few) as f64 * share) as usize).clamp(1, many - few - 1);
            let got = run(want, &mut best)?;
            if got < stars { (few, low) = (want, got) } else { (many, high) = (want, got) }
        }
        break;
    }
    let Some(mut best) = best else {
        bail!("この★で叩ける音がありません。★を上げてみてください")
    };
    // 借りても★がほとんど上がらないなら、叩きにくくなるだけなので借りない
    if let Some(p) = plain.filter(|p| best.stars < stars - 0.3 && best.stars - p.stars < 0.2) {
        best = p;
    }
    best.issues = check::problems(&best.beatmap, song.features.duration * 1000.0);
    if best.stars < stars - 0.3 {
        best.issues.push(format!("この曲では、★{:.1} より難しくできませんでした", best.stars));
    }
    Ok(best)
}

/// 狙いとの差がこれ以内なら、作り直しをやめる
const CLOSE: f64 = 0.05;

/// 目盛りごとに聴き取ったもの
struct Ear {
    /// 叩きたさ（拍の位置は含まない）
    power: Vec<f32>,
    /// 高いほどカツらしい
    bright: Vec<f32>,
    /// その時刻から音が伸びているあいだの目盛りの数
    held: Vec<usize>,
    /// 小節の番号
    bar: Vec<usize>,
    /// サビの頭
    start: Vec<bool>,
}

impl Ear {
    fn new(song: &Song, g: &Grid, seed: u64) -> Self {
        let f = &song.features;
        let at: Vec<usize> = g.times.iter().map(|t| clamp_index((t * FPS).round(), f.frames())).collect();
        // 帯域ごとの打点の強さ。その曲の強い打点を 1 とする
        let band = |b: &Vec<f32>| -> Vec<f32> {
            let env = local_max(b, 7);
            let v: Vec<f32> = at.iter().map(|&i| env[i].clamp(0.0, 25.0).sqrt()).collect();
            let top = quantile(&v, 0.9) as f32 + 1e-6;
            v.iter().map(|v| v / top).collect()
        };
        let b: Vec<Vec<f32>> = f.onset.iter().map(band).collect();
        let top = quantile(&f.loud, 0.95) as f32;
        let bar: Vec<usize> = (0..g.len()).map(|i| (i + g.pos[0]) / (METER * g.div)).collect();
        // 種で変わる揺らぎ。4小節のうち1・3小節目を同じにして、繰り返しを感じられるようにする
        let noise = |i: usize, kind: u64| {
            let part = (bar[i] / 8 * 4 + [0, 1, 0, 2][bar[i] % 4]) as u64;
            let n = (part * 1000 + g.pos[i] as u64) * 2 + kind;
            fastrand::Rng::with_seed(seed.wrapping_mul(0x9e37_79b9).wrapping_add(n)).f32() - 0.5
        };
        let power = (0..g.len())
            .map(|i| {
                let hot = song.kiai.iter().any(|k| (k.0 - 0.02..k.1 - 0.02).contains(&g.times[i]));
                let loud = ((f.loud[at[i]] - top) / 20.0).clamp(-3.0, 1.0);
                0.9 * b[0][i]
                    + 0.7 * b[1][i]
                    + b[2][i]
                    + 0.5 * b[3][i]
                    + 0.8 * loud
                    + if hot { 0.25 } else { 0.0 }
                    + 0.3 * noise(i, 0)
            })
            .collect();
        let bright = (0..g.len())
            .map(|i| {
                // 2・4拍目はスネアが多い
                let beat = match (g.pos[i] % g.div, g.pos[i] / g.div % 2) {
                    (0, 0) => -0.3,
                    (0, _) => 0.3,
                    _ => 0.0,
                };
                0.9 * b[2][i] + 0.6 * b[3][i] - 1.1 * b[0][i] - 0.3 * b[1][i] + beat + 0.5 * noise(i, 1)
            })
            .collect();
        let loud = smooth(&f.loud, 21);
        let held = (0..g.len())
            .map(|i| {
                let start = loud[(at[i] + 10).min(loud.len() - 1)];
                at[i..].iter().take_while(|&&t| loud[t] > start - 5.0).count()
            })
            .collect();
        let start = g.times.iter().map(|t| song.kiai.iter().any(|k| (k.0 - t).abs() < 0.02)).collect();
        Self { power, bright, held, bar, start }
    }
}

/// 1つの流儀での置き方。叩く所は、多いものが少ないものを含むように選ぶ。
struct Plan<'a> {
    ear: &'a Ear,
    g: &'a Grid,
    act: &'a [bool],
    manner: f64,
    /// 曲のどこにも同じだけ置く度合い (0〜1)
    even: f64,
    /// ノーツの量の倍率
    density: f64,
    score: Vec<f32>,
    /// 間にあける目盛りの数
    gap: usize,
    /// 間をあけずに続けてよい数
    chain: usize,
    /// 目盛りの間にも置ける所。置く順
    between: Vec<usize>,
    /// 置ける数の上限
    most: usize,
}

impl<'a> Plan<'a> {
    fn new(ear: &'a Ear, g: &'a Grid, act: &'a [bool], manner: f64, density: f64) -> Self {
        let tick = median(&g.beat) / g.div as f64;
        // いちばん短い間隔 (秒) と、そこで続けてよい数
        let fastest = interp(manner, &[1.2, 2.0, 2.7, 3.0, 5.3, 6.5], &[0.5, 0.33, 0.2, 0.09, 0.07, 0.055]);
        let chain = [(2.7, 1), (4.0, 5), (5.3, 9), (6.5, 17)].iter().find(|c| manner < c.0);
        let chain = chain.map_or(usize::MAX, |c| c.1);
        let quarter = interp(manner, &[3.0, 6.0], &[-0.35, 0.15]) as f32; // 難しいほど 1/4 も使う
        // 息継ぎ: やさしい譜面では、8小節ごとに最後の小節の後ろを休む
        let rest = [(2.0, 1.0), (2.7, 2.0), (4.0, 2.5)].iter().find(|r| manner < r.0).map(|r| r.1);
        let starts: Vec<usize> = (0..g.len()).filter(|i| ear.start[*i]).collect();
        let score: Vec<f32> = (0..g.len())
            .map(|i| {
                let (beat, part) = (g.pos[i] as f64 / g.div as f64, g.pos[i] % g.div);
                let off_beat = part != 0 && part * 2 != g.div;
                // サビの頭は大音符にするので、すぐ前後を空ける
                let beside = |s: &usize| *s != i && s.abs_diff(i) < g.div.div_ceil(2);
                if !act[i]
                    || starts.iter().any(beside)
                    || ear.bar[i] % 8 == 7 && rest.is_some_and(|r| beat > r)
                    || manner < 2.7 && off_beat && g.div == 4 && tick < 0.2
                {
                    return f32::NEG_INFINITY;
                }
                let metric = match part * 12 / g.div {
                    0 => 1.1,
                    6 => 0.55,
                    8 => quarter.max(0.2), // 跳ねるリズムの裏
                    _ => quarter,
                };
                ear.power[i] + metric + if g.pos[i] == 0 { 0.3 } else { 0.0 }
            })
            .collect();
        let gap = ((fastest / tick - 1e-6).ceil() as usize).max(1);
        // ★はいちばん忙しい所でほぼ決まる。ノーツを増やす指定なら静かな所にも置き、減らす指定なら
        // 盛り上がる所に寄せて、同じ★に収める
        let more = density.log2();
        let even = (0.4 + 0.6 * more).clamp(0.0, 1.0);
        let block = 8 * g.div;
        let level: Vec<f64> = ear.power.chunks(block).map(mean).collect();
        let usual = median(&level);
        let lean = |i: usize| (3.0 * -more.min(0.0) * (level[i / block] - usual)) as f32;
        let score = score.iter().enumerate().map(|(i, v)| v + lean(i)).collect();
        let (between, most) = (vec![], usize::MAX);
        let mut plan = Self { ear, g, act, manner, even, density, score, gap, chain, between, most };
        let full = plan.choose(usize::MAX);
        if gap == 1 && tick / 2.0 >= fastest {
            // テンポの境目は、間がそろわないので除く
            let even = |i: usize| (g.times[i] - g.times[i - 1] - g.beat[i] / g.div as f64).abs() < 0.001;
            let mut pairs: Vec<usize> =
                (1..full.len()).filter(|&i| full[i - 1] && full[i] && even(i)).collect();
            pairs.sort_by(|&a, &b| ear.power[b].total_cmp(&ear.power[a]).then(a.cmp(&b)));
            // 続けて挟むと難しすぎるので、いちばん上の流儀だけで許す
            let mut used = vec![false; full.len() + 1];
            pairs.retain(|&i| {
                manner >= 6.5 || !(used[i - 1] || used[i + 1]) && !std::mem::replace(&mut used[i], true)
            });
            plan.between = pairs;
        }
        plan.most = full.iter().filter(|c| **c).count() + plan.between.len();
        plan
    }

    /// 点の高い順に want 個選ぶ。8拍ごとに平均の何割か (even) を先に確保し、静かな所が長く空くのを防ぐ。
    fn choose(&self, want: usize) -> Vec<bool> {
        let n = self.score.len();
        let mut on = vec![false; n];
        let mut take = |range: std::ops::Range<usize>, want: usize| {
            let mut order: Vec<usize> = range.filter(|&i| self.score[i].is_finite() && !on[i]).collect();
            order.sort_by(|&a, &b| self.score[b].total_cmp(&self.score[a]).then(a.cmp(&b)));
            let mut got = 0;
            for i in order {
                if got >= want {
                    break;
                }
                if on[(i + 1).saturating_sub(self.gap)..(i + self.gap).min(n)].contains(&true) {
                    continue;
                }
                let before = on[..i].iter().rev().take_while(|v| **v).count();
                let after = on[i + 1..].iter().take_while(|v| **v).count();
                if before + after < self.chain {
                    on[i] = true;
                    got += 1;
                }
            }
            got
        };
        let block = 8 * self.g.div;
        let usable = |r: std::ops::Range<usize>| self.score[r].iter().filter(|v| v.is_finite()).count();
        let all = usable(0..n).max(1);
        let rate = self.even * want.min(all) as f64 / all as f64;
        let mut left = want;
        for a in (0..n).step_by(block) {
            let r = a..(a + block).min(n);
            left -= take(r.clone(), ((rate * usable(r) as f64).round() as usize).min(left));
        }
        take(0..n, left);
        on
    }

    /// want 個のノーツを書く。
    fn write(&self, want: usize) -> Vec<HitObject> {
        let (g, ear) = (self.g, self.ear);
        let hits: Vec<usize> = self.choose(want).iter().enumerate().filter(|c| *c.1).map(|c| c.0).collect();
        let kats = self.colours(&hits);
        let big = self.accents(&hits, &kats);
        let rolls = self.rolls(&hits);
        let ms = |t: f64| (t * 1000.0).round_ties_even() as i32;
        let extra = &self.between[..want.saturating_sub(hits.len()).min(self.between.len())];
        let mut out: Vec<HitObject> = vec![];
        let mut phrase = None;
        for (k, &i) in hits.iter().enumerate() {
            let mut o = HitObject::circle(ms(g.times[i]), 256, 192);
            o.hitsound = if kats[k] { CLAP } else { 0 } | if big[k] { FINISH } else { 0 };
            o.new_combo = phrase.replace(ear.bar[i] / 4) != Some(ear.bar[i] / 4);
            // 前のノーツとの間に挟む。大音符は叩きにくくなるので、その前には挟まない
            if let Some(p) = k.checked_sub(1).filter(|_| !big[k] && extra.contains(&i)) {
                let mut e = HitObject::circle(ms((g.times[i - 1] + g.times[i]) / 2.0), 256, 192);
                e.hitsound = if kats[p] { CLAP } else { 0 };
                out.push(e);
            }
            if let Some(end) = rolls.iter().find(|r| r.0 == k).map(|r| r.1) {
                (o.kind, o.end_time, o.hitsound) = (Kind::Slider, ms(g.times[end]), 0);
            }
            out.push(o);
        }
        out
    }

    /// カツにするかどうか。曲の中での音の明るさで決める。
    fn colours(&self, hits: &[usize]) -> Vec<bool> {
        let (g, ear) = (self.g, self.ear);
        // やさしいうちは、まとまりごとに1つの色にする
        let unit = [(2.0, 2 * g.div), (2.7, g.div), (4.0, g.div / 2)].into_iter().find(|u| self.manner < u.0);
        let unit = unit.map_or(1, |u| u.1).max(1);
        let mut groups: Vec<std::ops::Range<usize>> = vec![];
        for (k, &i) in hits.iter().enumerate() {
            match groups.last_mut().filter(|r| (hits[r.start] + g.pos[0]) / unit == (i + g.pos[0]) / unit) {
                Some(r) => r.end = k + 1,
                None => groups.push(k..k + 1),
            }
        }
        let bright: Vec<f32> = groups
            .iter()
            .map(|r| mean(&hits[r.clone()].iter().map(|&i| ear.bright[i]).collect::<Vec<_>>()) as f32)
            .collect();
        // 境目は曲全体と前後の半々で決め、どの場所でも2色が混ざるようにする
        let all = quantile(&bright, 1.0 - KATS);
        // ノーツを増やす指定のときは、その分だけ色も変えにくくする
        let stick = 0.5 * self.density.log2().max(0.0);
        let longest = ((4.0 * self.density) as usize).clamp(4, 10);
        let mut out = vec![];
        let (mut last, mut run) = (false, 0);
        for (k, r) in groups.iter().enumerate() {
            let near = &bright[k.saturating_sub(12)..(k + 13).min(bright.len())];
            let edge = (all + quantile(near, 1.0 - KATS)) / 2.0 + if last { -stick } else { stick };
            let mut kat = bright[k] as f64 > edge;
            if kat == last && run + r.len() > longest && run > 0 {
                kat = !last;
            }
            run = if kat == last { run + r.len() } else { r.len() };
            last = kat;
            out.extend(r.clone().map(|_| kat));
        }
        out
    }

    /// 大音符にするかどうか。サビの頭と、とくに強い小節の頭だけ。
    fn accents(&self, hits: &[usize], kats: &[bool]) -> Vec<bool> {
        let (g, ear) = (self.g, self.ear);
        // 前後にあける目盛りと、次の大音符までの小節
        let (half, every) = if self.manner < 2.7 { (g.div, 4) } else { (g.div.div_ceil(2), 2) };
        let power: Vec<f32> = hits.iter().map(|&i| ear.power[i]).collect();
        let strong = quantile(&power, 0.8) as f32;
        let mut last = None;
        (0..hits.len())
            .map(|k| {
                let i = hits[k];
                // 難しい譜面では、細かい連なりの最後で、直前と違う色なら大音符でもよい
                let before =
                    k == 0 || i - hits[k - 1] >= half || self.manner >= 4.0 && kats[k] != kats[k - 1];
                let after = hits.get(k + 1).is_none_or(|n| n - i >= half);
                let far = last.is_none_or(|l| ear.bar[i] >= l + every);
                let big = before && after && g.pos[i] == 0 && (ear.start[i] || far && power[k] > strong);
                if big {
                    last = Some(ear.bar[i]);
                }
                big
            })
            .collect()
    }

    /// 連打にするノーツと、終わりの目盛り。次まで間があって、音が伸びている所だけ。
    fn rolls(&self, hits: &[usize]) -> Vec<(usize, usize)> {
        let (g, ear) = (self.g, self.ear);
        let easy = self.manner < 2.7;
        // 離してから次までにあける長さ、連打の最短、置く間隔（小節）
        let (clear, least, every) = if easy { (g.div, 2 * g.div, 16) } else { (g.div.div_ceil(2), g.div, 8) };
        let mut out: Vec<(usize, usize)> = vec![];
        for (k, &i) in hits.iter().enumerate() {
            let next = hits.get(k + 1).copied().unwrap_or(g.len() + clear - 1);
            let open = self.act[i..].iter().take_while(|a| **a).count();
            let length =
                (next - i).saturating_sub(clear).min(4 * g.div).min(ear.held[i].min(open).saturating_sub(1));
            let length = length - length % g.div.div_ceil(2);
            let far = out.last().is_none_or(|o| ear.bar[i] >= ear.bar[hits[o.0]] + every);
            if length >= least && far && g.pos[i].is_multiple_of(g.div) {
                out.push((k, i + length));
            }
        }
        out
    }
}

/// 連打を、終わりの時刻に合う長さと形にする。長さは速さで変わるので、緑線を決めた後に呼ぶ。
pub fn fit_rolls(bm: &mut Beatmap) {
    let mut objects = std::mem::take(&mut bm.objects);
    for o in objects.iter_mut().filter(|o| o.kind == Kind::Slider) {
        let t = o.time as f64;
        let beats = (o.end_time - o.time) as f64 / bm.red_at(t).beat_length;
        o.length = beats * 100.0 * bm.slider_multiplier * bm.sv_at(t);
        (o.x, o.y, o.curve, o.slides) = (ROLL_X, 192, 'L', 1);
        let turns = (o.length / 512.0).ceil().max(1.0) as i32;
        o.points = (0..turns).map(|k| (if k % 2 == 0 { 512 } else { 0 }, 192)).collect();
        (o.edge_sounds, o.edge_samples) = (vec![0; 2], vec![(0, 0); 2]);
    }
    bm.objects = objects;
}

/// 連打・でんでんを、limit (ms) までの4分の1拍の目盛りで終える。red はそこの赤線。
/// 短くなりすぎた連打はただのノーツにし、でんでんなら置けないので false を返す。
pub fn cut_short(o: &mut HitObject, red: &TimingPoint, limit: f64) -> bool {
    let tick = red.beat_length / 4.0;
    let end = red.time + ((limit - red.time) / tick + 1e-6).floor() * tick;
    o.end_time = end.round_ties_even() as i32;
    let length = o.end_time - o.time;
    if o.kind == Kind::Spinner {
        return length >= MIN_BALLOON;
    }
    if (length as f64) < tick * 2.0 - 2.0 {
        let head = HitObject::circle(o.time, 256, 192);
        *o = HitObject { hitsound: o.hitsound, sample: o.sample, new_combo: o.new_combo, ..head };
    }
    true
}

/// この遊び方だけの検査。`check::problems` から呼ばれる。
pub fn problems(bm: &Beatmap) -> Vec<String> {
    let mut out = vec![];
    for o in &bm.objects {
        let what = match o.kind {
            Kind::Hold => "taiko にはない種類のノーツ",
            Kind::Slider if o.slides != 1 => "連打が折り返している",
            Kind::Slider if o.end_time <= o.time => "連打の長さがない",
            Kind::Spinner if o.end_time - o.time < MIN_BALLOON => "でんでんが短すぎる",
            _ => continue,
        };
        out.push(format!("{}ms: {what}", o.time));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::{SR, click_song, extract};
    use crate::generate::{Engine, Hints, splice};
    use crate::osufile::{Mode, parse};

    /// 1・3拍目に低い音、2・4拍目に高い音が鳴り、ほかの 1/4 には弱い音が入る曲
    fn drums() -> Song {
        let (beat, seconds) = (60.0 / 160.0, 60.0);
        let mut y: Vec<f32> = click_song(160.0, 0.2, seconds).iter().map(|v| v * 0.15).collect();
        for k in 0..((seconds - 1.0) / beat) as usize * 4 {
            // 解析は打点を早めて返すので、その分遅らせて鳴らす
            let from = ((0.222 + k as f64 * beat / 4.0) * SR as f64) as usize;
            let quiet = if (64..128).contains(&(k % 160)) { 0.4 } else { 1.0 };
            let (hz, level) = match k % 8 {
                0 => (70.0, 0.9),
                4 => (3000.0, 0.9),
                _ => (700.0, 0.2),
            };
            for i in 0..SR as usize / 12 {
                let t = i as f64 / SR as f64;
                y[from + i] +=
                    (quiet * level * (-t * 40.0).exp() * (t * hz * std::f64::consts::TAU).sin()) as f32;
            }
        }
        Song::from_features(extract(&y), Hints { bpm: Some(160.0), offset_ms: Some(200.0), div: None })
            .unwrap()
    }

    fn options() -> Options {
        Options { engine: Engine::Rule, mode: Mode::Taiko, ..Default::default() }
    }

    fn is_kat(o: &HitObject) -> bool {
        o.hitsound & (CLAP | WHISTLE) != 0
    }

    #[test]
    fn makes_clean_maps() {
        let clicks = Song::from_features(extract(&click_song(150.0, 0.2, 60.0)), Hints::default()).unwrap();
        for s in [drums(), clicks] {
            for stars in [2.0, 3.2, 4.5] {
                let opt = options();
                let m = make_map(&s, stars, &opt, &|_| {}).unwrap();
                assert!(m.issues.is_empty(), "{stars}: {:?}", m.issues);
                assert!((m.stars - stars).abs() < 0.15, "{stars}: {}", m.stars);
                let b = &m.beatmap;
                assert_eq!((b.game(), b.slider_multiplier), (Mode::Taiko, 1.4));
                let notes: Vec<&HitObject> = b.objects.iter().filter(|o| o.kind == Kind::Circle).collect();
                let kats = notes.iter().filter(|o| is_kat(o)).count() as f64 / notes.len() as f64;
                assert!((0.25..0.6).contains(&kats), "{stars} のカツの割合: {kats}");
                let longest = notes.chunk_by(|a, b| is_kat(a) == is_kat(b)).map(|c| c.len()).max().unwrap();
                assert!(longest <= 6, "{stars}: 同じ色が {longest} 個続く");
                let big = notes.iter().filter(|o| o.hitsound & FINISH != 0).count();
                // 細かく詰まった譜面では、サビの頭のほかに置ける所がないこともある
                assert!((big > 0 || stars > 4.0) && big * 8 < notes.len(), "{stars} の大音符: {big}");
                assert_eq!(make_map(&s, stars, &opt, &|_| {}).unwrap().beatmap.dumps(), b.dumps());
                let other = make_map(&s, stars, &Options { seed: 2, ..opt }, &|_| {}).unwrap();
                assert_ne!(other.beatmap.objects, b.objects);
            }
        }
    }

    /// 拍の速さが変わっても流れる速さは同じで、連打の長さも合う。3連の曲でも作れる。
    #[test]
    fn follows_tempo_changes_and_swing() {
        let mut s = drums();
        let first = s.tempo.segments[0];
        let mut next = first;
        (next.time, next.beat_length) = (first.time + 64.0 * first.beat_length, 0.25);
        s.tempo.segments = vec![first, next];
        for (div, stars) in [(4, 2.0), (4, 4.5), (3, 2.3), (3, 4.0)] {
            s.div = div;
            let m = make_map(&s, stars, &options(), &|_| {}).unwrap();
            assert!(m.issues.is_empty(), "{div} {stars}: {:?}", m.issues);
            assert!((m.stars - stars).abs() < 0.15, "{div} {stars}: {}", m.stars);
            let b = &m.beatmap;
            let speed = |o: &HitObject| b.sv_at(o.time as f64) / b.red_at(o.time as f64).beat_length;
            let all: Vec<f64> = b.objects.iter().map(speed).collect();
            assert!(all.iter().all(|v| (v / all[0] - 1.0).abs() < 0.01), "{all:?}");
        }
    }

    #[test]
    fn low_sounds_are_dons() {
        let s = drums();
        let m = make_map(&s, 3.2, &options(), &|_| {}).unwrap();
        let beat = s.tempo.segments[0].beat_length;
        let mut right = [0, 0];
        for o in m.beatmap.objects.iter().filter(|o| o.kind == Kind::Circle) {
            let k = (o.time as f64 / 1000.0 - 0.2) / beat * 4.0;
            if (k - k.round()).abs() < 0.1 && k.round() as i64 % 4 == 0 {
                right[(is_kat(o) == (k.round() as i64 % 8 == 4)) as usize] += 1;
            }
        }
        assert!(right[1] > 9 * right[0], "{right:?}");
    }

    #[test]
    fn density_trades_notes_for_colours() {
        let s = drums();
        let count = |density| {
            let m = make_map(&s, 3.5, &Options { density, ..options() }, &|_| {}).unwrap();
            assert!((m.stars - 3.5).abs() < 0.2, "{density}: {}", m.stars);
            m.beatmap.objects.len()
        };
        let (few, normal, many) = (count(0.7), count(1.0), count(1.5));
        assert!(few < normal && normal < many, "{few} {normal} {many}");
    }

    #[test]
    fn rolls_keep_their_length() {
        let red = |t, b| TimingPoint::red(t, b, 4);
        let fast = TimingPoint { uninherited: false, ..red(3000.0, -50.0) };
        let roll =
            |time, end_time| HitObject { kind: Kind::Slider, end_time, ..HitObject::circle(time, 256, 192) };
        let mut bm = Beatmap {
            mode: 1,
            timing: vec![red(0.0, 400.0), fast, red(8000.0, 300.0)],
            objects: vec![roll(400, 1200), roll(3200, 6400), roll(8300, 8900)],
            ..Default::default()
        };
        fit_rolls(&mut bm);
        assert_eq!(check::problems(&bm, 10_000.0), [""; 0]);
        let lengths: Vec<f64> = bm.objects.iter().map(|o| o.length).collect();
        for (got, want) in lengths.iter().zip([280.0, 2240.0, 280.0]) {
            assert!((got - want).abs() < 1e-9, "{lengths:?}");
        }
        assert_eq!(parse(&bm.dumps()).objects, bm.objects);

        // 短くするときは目盛りで終える
        let mut o = roll(400, 2000);
        assert!(cut_short(&mut o, &bm.timing[0], 1290.0) && o.end_time == 1200);
        assert!(cut_short(&mut o, &bm.timing[0], 590.0) && o.kind == Kind::Circle);
        let mut o = HitObject { kind: Kind::Spinner, ..roll(400, 2000) };
        assert!(!cut_short(&mut o.clone(), &bm.timing[0], 600.0));
        assert!(cut_short(&mut o, &bm.timing[0], 900.0) && o.end_time == 900);
    }

    /// 範囲の境目をまたぐ連打や、速さの違う連打があっても、一部だけを作り直せる。
    #[test]
    fn splice_keeps_rolls_sound() {
        let s = drums();
        let with = |seed, speed: f64, rolls: &[(i32, i32)]| {
            let mut m = make_map(&s, 3.5, &Options { seed, ..options() }, &|_| {}).unwrap();
            let first = m.beatmap.timing[0].clone();
            m.beatmap.timing.retain(|p| p.uninherited);
            let green = TimingPoint { beat_length: -100.0 / speed, uninherited: false, ..first };
            m.beatmap.timing.push(green);
            let b = &mut m.beatmap.objects;
            b.retain(|o| {
                o.kind == Kind::Circle && !rolls.iter().any(|r| (r.0 - 10..r.1 + 20).contains(&o.time))
            });
            let at = |(a, b)| HitObject { kind: Kind::Slider, end_time: b, ..HitObject::circle(a, 0, 192) };
            b.extend(rolls.iter().copied().map(at));
            b.sort_by_key(|o| o.time);
            fit_rolls(&mut m.beatmap);
            m
        };
        let t = |beat: i32| 200 + beat * 375;
        let old = with(1, 1.0, &[(t(50), t(56)), (t(20), t(24)), (t(79), t(84))]);
        let new = with(2, 1.3, &[(t(52), t(54)), (t(60), t(64)), (t(78), t(82))]);
        let c = splice(&s, &old, &new, t(53), t(80)).unwrap();
        let bad: Vec<_> = c.issues.iter().filter(|i| !i.contains("拍に乗っていない")).collect();
        assert!(bad.is_empty(), "{bad:?}");
        let rolls: Vec<_> = c.beatmap.objects.iter().filter(|o| o.kind == Kind::Slider).collect();
        // 境目をまたぐものは、どちらの譜面からも入らない
        let spans: Vec<_> = rolls.iter().map(|o| (o.time, o.end_time)).collect();
        assert_eq!(spans, [(t(20), t(24)), (t(60), t(64))]);
        assert!((c.beatmap.slider_duration(rolls[1]) - 1500.0).abs() < 1.0);
    }

    #[test]
    fn finds_broken_objects() {
        let long = |kind, time, end_time| HitObject { kind, end_time, ..HitObject::circle(time, 0, 192) };
        let objects = vec![
            HitObject::circle(0, 256, 192),
            long(Kind::Slider, 400, 800),
            long(Kind::Spinner, 1200, 2000),
            HitObject { slides: 2, ..long(Kind::Slider, 2400, 2800) },
            long(Kind::Slider, 3200, 3200),
            long(Kind::Spinner, 3600, 3700),
            long(Kind::Hold, 4000, 4400),
        ];
        let got = problems(&Beatmap { mode: 1, objects, ..Default::default() });
        let times: Vec<&str> = got.iter().map(|p| p.split("ms").next().unwrap()).collect();
        assert_eq!(times, ["2400", "3200", "3600", "4000"], "{got:?}");
    }
}
