# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2", "scipy>=1.14"]
# ///
"""src/analysis.rs の TEMPO_W（倍・半分・裏拍の判定）と BAR_W（小節の頭の判定）を学習する。

入力の .local/tempo_data.npz は examples/corpus.rs の train-data が書き出す。
曲を交互に2組へ分け、片方で学習してもう片方で測った正答率も出す。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.optimize import minimize


def fit(data, reg=0.01):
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
    return np.mean([int(np.argmax(x @ w)) == y for x, y in data])


if __name__ == "__main__":
    z = np.load(Path(__file__).resolve().parents[1] / ".local" / "tempo_data.npz")
    tempo = list(zip(np.split(z["tempo_x"], np.cumsum(z["tempo_n"])[:-1]), z["tempo_y"]))
    for name, data in (("TEMPO_W", tempo), ("BAR_W", list(zip(z["bar_x"], z["bar_y"])))):
        a, b = data[::2], data[1::2]
        print(name, f"未学習の曲での正答率 {accuracy(b, fit(a)):.3f} / {accuracy(a, fit(b)):.3f}  (n={len(data)})")
        print(fit(data).round(3).tolist())
