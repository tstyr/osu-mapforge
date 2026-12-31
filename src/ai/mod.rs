//! C: 公開AIモデル Mapperatorinator V32 (MIT) で譜面を作る。

pub mod decode;
mod post;
pub mod tokens;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::npz::{Data, Npz};
    use crate::osufile::{Beatmap, Kind, parse};

    /// 本家 (PyTorch版) の実行記録: 各窓の前置きと出力、最後にできた譜面。
    /// 同じ出力をもらったとき、同じ前置きを作り、同じ譜面に組み立てられるかを見る。
    fn replay(file: &str, name: &str) {
        let mut z = Npz::read(std::fs::File::open(file).unwrap()).unwrap();
        let mut ints = |k: &str| z.take(&format!("{name}.{k}")).unwrap().i64();
        let (prompts, outs) = (ints("prompts"), ints("outs"));
        let (prompt_len, out_len) = (ints("prompt_len"), ints("out_len"));
        let mut text = |k: &str| {
            let Data::I8(v) = z.take(&format!("{name}.{k}")).unwrap().data else { panic!() };
            String::from_utf8(v.into_iter().map(|b| b as u8).collect()).unwrap()
        };
        let (shell, want) = (parse(&text("timing")), parse(&text("want")));
        let Data::F64(info) = z.take(&format!("{name}.info")).unwrap().data else { panic!() };
        let samples = info[1] as usize;
        let order = tokens::Order {
            stars: info[0],
            year: 2022,
            hitsounds: false,
            slider_multiplier: shell.slider_multiplier,
            cs: shell.cs,
            song_length: samples as f64 / 16.0,
        };
        let range = (info[2] >= 0.0).then_some((info[2] as i32, info[3] as i32));
        let reds: Vec<_> = shell.timing.iter().map(|p| (p.time, p.beat_length, p.meter)).collect();
        let timing = decode::timing_track(&reds, order.song_length);
        let windows = decode::windows(samples, range);
        assert_eq!(windows.len(), prompt_len.len());
        let (mut a, mut b) = (0, 0);
        let events = decode::run(&order, &timing, &windows, range, |i, prompt, rules| {
            let (p, o) = (prompt_len[i] as usize, out_len[i] as usize);
            assert_eq!(prompt, &prompts[a..a + p], "{name} 窓{i}");
            let out = outs[b..b + o].to_vec();
            assert!(rules.ends(out[o - 1]) && !out[..o - 1].iter().any(|t| rules.ends(*t)), "窓{i}");
            (a, b) = (a + p, b + o);
            Ok(out)
        })
        .unwrap();
        same_map(&post::assemble(&shell, &events, &[]), &want);
    }

    fn same_map(got: &Beatmap, want: &Beatmap) {
        assert_eq!(got.objects.len(), want.objects.len());
        let volume = |m: &Beatmap, t: i32| {
            m.timing.iter().rfind(|p| p.time <= t as f64 + 5.0).unwrap_or(&m.timing[0]).volume
        };
        let (mut moved, mut rounded) = (0, 0);
        for (g, w) in got.objects.iter().zip(&want.objects) {
            let head = |o: &crate::osufile::HitObject| (o.time, o.kind, o.new_combo, o.slides, o.curve);
            assert_eq!(head(g), head(w), "{}ms", w.time);
            assert_eq!((g.hitsound, &g.edge_sounds), (w.hitsound, &w.edge_sounds), "{}ms", w.time);
            assert_eq!((g.sample, &g.edge_samples), (w.sample, &w.edge_samples), "{}ms", w.time);
            assert!((g.end() - w.end()).abs() <= 2, "{}ms: {} {}", w.time, g.end(), w.end());
            assert_eq!(volume(got, w.time), volume(want, w.time), "{}ms 音量", w.time);
            if w.kind == Kind::Slider {
                // 速さを 0.05 刻みに丸める所では、弧の長さの測り方の違いで1段ずれることがある
                assert!((g.length / w.length - 1.0).abs() < 0.06, "{}ms: {} {}", w.time, g.length, w.length);
                rounded += ((g.length - w.length).abs() > 0.01) as usize;
            }
            // 画面外へ出る分だけはこちらで内側へ寄せるので、形だけを比べる
            moved += ((g.x, g.y) != (w.x, w.y)) as usize;
            assert_eq!(g.points.len(), w.points.len());
            for (p, q) in g.points.iter().zip(&w.points) {
                let off = ((p.0 - g.x) - (q.0 - w.x)).abs().max(((p.1 - g.y) - (q.1 - w.y)).abs());
                let limit = 1.5 + (g.length - w.length).abs() * 1.1;
                assert!(off as f64 <= limit, "{}ms の形: {off}", w.time);
            }
        }
        assert!(rounded * 50 <= want.objects.len(), "長さの違うスライダーが多すぎる: {rounded}");
        assert!(moved * 10 < want.objects.len(), "寄せたノーツが多すぎる: {moved}");
    }

    #[test]
    fn replays_the_original() {
        replay("tests/data/ai_replay.npz", "clip6");
        replay("tests/data/ai_replay.npz", "clip2");
        let more = ".local/golden/replay_full.npz"; // 手元にだけある長い記録
        if std::path::Path::new(more).exists() {
            replay(more, "full");
            replay(more, "clip");
        }
    }
}
