"""analysis.py の TEMPO_W（倍・半分・裏拍の判定）と BAR_W（小節の頭の判定）を学習する。

曲を交互に2組へ分け、片方で学習してもう片方で測った正答率も出す。
"""

from __future__ import annotations

from multiprocessing import Pool

import numpy as np
from reference import features, is_steady, tracks, truth
from scipy.optimize import minimize

from mapforge import analysis as an


def one(j):
    t = truth(j)
    if t is None or not is_steady(t[0]):
        return None
    red, f = t[0][0], features(j)
    beat, first = red.beat_length / 1000, red.time / 1000
    cands = an._candidates(f, an._detrend(f.mix), None, None)
    x = np.array([an.candidate_features(f, an._grid(f, b, p), b) for b, p in cands])
    y = -1
    for i, (b, p) in enumerate(cands):
        if abs(b * beat / 60 - 1) < 0.0008 and abs((p - first + beat / 2) % beat - beat / 2) < 0.12 * beat:
            y = i
    n = int(np.floor(first / beat))
    bar = an.bar_candidates(f, np.arange(first - n * beat, f.duration - 0.1, beat))
    return (x, y), ((bar, n % 4) if red.meter == 4 else None)


def fit(data, reg=0.01):
    data = [d for d in data if d[1] >= 0]

    def loss(w):
        total, grad = 0.0, np.zeros_like(w)
        for x, y in data:
            s = x @ w
            p = np.exp(s - s.max())
            p /= p.sum()
            total -= np.log(p[y] + 1e-12)
            grad -= x[y] - p @ x
        return total / len(data) + reg * w @ w, grad / len(data) + 2 * reg * w

    return minimize(loss, np.zeros(data[0][0].shape[1]), jac=True).x


def accuracy(data, w):
    return np.mean([y >= 0 and int(np.argmax(x @ w)) == y for x, y in data])


if __name__ == "__main__":
    with Pool(6) as p:
        rows = [r for r in p.map(one, tracks(), chunksize=4) if r]
    for name, data in (("TEMPO_W", [r[0] for r in rows]), ("BAR_W", [r[1] for r in rows if r[1]])):
        a, b = data[::2], data[1::2]
        print(
            name,
            f"未学習の曲での正答率 {accuracy(b, fit(a)):.3f} / {accuracy(a, fit(b)):.3f}  (n={len(data)})",
        )
        print(fit(data).round(3).tolist())
