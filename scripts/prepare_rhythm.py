"""リズム学習用のデータを作る: 参考譜面 → .local/rhythm_data.npz"""

from __future__ import annotations

from multiprocessing import Pool

import numpy as np
from reference import ROOT, features, maps, tracks

from mapforge import rhythm


def one(j):
    f = features(j)
    out = []
    for stars, b in maps(j):
        r = rhythm.labels_from_map(b)
        if r is None or r[2] < 0.9 or not 0.8 < stars < 9:
            continue
        g, lab, _ = r
        X = rhythm.static_inputs(f, g, stars)
        dens = rhythm.is_hit(lab).sum() / max(1.0, g.times[-1] - g.times[0])
        out.append((X.astype(np.float16), lab, stars, dens))
    return out


if __name__ == "__main__":
    with Pool(6) as p:
        rows = p.map(one, tracks(), chunksize=4)
    X, Y, song, mid, meta = [], [], [], [], []
    for s, r in enumerate(rows):
        for x, y, stars, dens in r:
            X.append(x), Y.append(y)
            song.append(np.full(len(y), s, np.int32)), mid.append(np.full(len(y), len(meta), np.int32))
            meta.append((s, stars, dens))
    np.savez(
        ROOT / "rhythm_data.npz", X=np.concatenate(X), Y=np.concatenate(Y), song=np.concatenate(song),
        map=np.concatenate(mid), meta=np.array(meta),
    )  # fmt: skip
    print(len(meta), "譜面", sum(map(len, Y)), "目盛り", np.bincount(np.concatenate(Y), minlength=6))
    m = np.array(meta)
    print("密度 = a + b*★ :", np.polyfit(m[:, 1], m[:, 2], 1)[::-1].round(3))
