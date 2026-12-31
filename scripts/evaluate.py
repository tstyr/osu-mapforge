"""実際の譜面との比較。

tempo   拍の検出が作者の付けた拍と合う割合と、位置のずれ
rhythm  叩く位置が作者とどれくらい一致するか（学習に使っていない曲だけ）
maps    曲だけを渡して譜面を作り、★のずれと検査の結果を集計
"""

from __future__ import annotations

import sys
from multiprocessing import Pool

import numpy as np
from reference import ROOT, features, is_steady, maps, tracks, truth

from mapforge import analysis as an
from mapforge import generate as gen
from mapforge import rhythm
from mapforge.style import Style


def nearest(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """b の各点に最も近い a との差。"""
    i = np.clip(np.searchsorted(a, b), 1, len(a) - 1)
    lo, hi = a[i - 1] - b, a[i] - b
    return np.where(abs(lo) < abs(hi), lo, hi)


def tempo(j):
    t = truth(j)
    if t is None or len(t[1]) < 8:
        return None
    f = features(j)
    found = an.estimate_tempo(f).beats(f.duration)

    def score(b):
        inside = ((b > t[1][0] - 0.05) & (b < t[1][-1] + 0.05)).sum()
        return (abs(nearest(b, t[1])) < 0.03).mean() * min(1, len(t[1]) / max(1, inside))

    k = np.arange(len(found))
    other = [
        np.interp(np.arange(s, len(found) - 1, d), k, found) for d, s in ((0.5, 0), (2, 0), (2, 1), (1, 0.5))
    ]
    s = score(found)
    return is_steady(t[0]), s, max(s, *map(score, other)), float(np.median(nearest(found, t[1])) * 1000)


def rhythm_agreement(j):
    f, out = features(j), []
    for stars, b in maps(j):
        r = rhythm.labels_from_map(b)
        if r is None or r[2] < 0.9 or not 0.8 < stars < 9:
            continue
        g, lab, _ = r
        true = rhythm.is_hit(lab)
        n = int(true.sum())
        beat = np.array([1, 0.05, 0.6, 0.05] if g.div == 4 else [1, 0.1, 0.3])[g.pos % g.div]
        beat = beat + np.random.default_rng(0).random(len(g)) * 0.3
        picks = (
            rhythm.is_hit(rhythm.by_rules(f, g, stars, n)),
            rhythm.Listener(f, g, stars).choose(n),
            rhythm.pick(beat, n, 1),
        )
        out.append((stars, *(2 * (p & true).sum() / (p.sum() + n) for p in picks)))
    return out


def load_style():
    global STYLE
    STYLE = Style.load(ROOT / "styles" / "default.style.npz")


def full(j):
    f = features(j)
    t = an.estimate_tempo(f)
    song = gen.Song(j, f, t, rhythm.choose_div(f, t), *gen.audible_range(f), gen.find_kiai(f, t))
    out = []
    for engine in ("rule", "style"):
        for x in (2.2, 3.5, 5.0, 6.2):
            r = gen.make_map(song, x, gen.Options(engine, STYLE))
            t = np.array([o.time for o in r.beatmap.objects])
            out.append((engine, x, abs(r.stars - x), len(r.issues), np.diff(t).max() / 1000))
    return out


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "tempo":
        with Pool(6) as p:
            rows = np.array([r for r in p.map(tempo, tracks(), chunksize=4) if r], float)
        for name, q in (("一定のテンポ", rows[rows[:, 0] == 1]), ("テンポが変わる", rows[rows[:, 0] == 0])):
            print(
                f"{name} n={len(q)}  拍が一致 {(q[:, 1] > 0.9).mean():.3f}  倍・半分・裏も許す {(q[:, 2] > 0.9).mean():.3f}"
            )
        good = rows[(rows[:, 0] == 1) & (rows[:, 1] > 0.9), 3]
        print("位置のずれ(ms) 5/50/95%:", np.percentile(good, [5, 50, 95]).round(1))
    elif what == "rhythm":
        with Pool(6) as p:
            rows = np.array(sum(p.map(rhythm_agreement, tracks()[::5]), []))
        print(
            f"{len(rows)} 譜面  一致度(F1)  ルール {rows[:, 1].mean():.3f}  学習 {rows[:, 2].mean():.3f}  拍だけ {rows[:, 3].mean():.3f}"
        )
    elif what == "maps":
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 18
        with Pool(6, load_style) as p:
            rows = sum(p.map(full, tracks()[::5][:n], chunksize=1), [])
        for engine in ("rule", "style"):
            for x in (2.2, 3.5, 5.0, 6.2):
                q = np.array([r[2:] for r in rows if r[:2] == (engine, x)])
                print(
                    f"{engine:5} ★{x}  ★のずれ 中央 {np.median(q[:, 0]):.2f} / 90% {np.percentile(q[:, 0], 90):.2f}"
                    f"  検査で問題 {(q[:, 1] > 0).sum()}/{len(q)}  最長の空き 中央 {np.median(q[:, 2]):.1f}秒 最大 {q[:, 2].max():.1f}秒"
                )
    else:
        raise SystemExit(__doc__)
