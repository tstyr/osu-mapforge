"""リズム学習用のデータを作る: 参考譜面 → .local/rhythm_data.npz"""

from __future__ import annotations

import json
import pickle
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from mapforge import audio, rhythm
from mapforge.analysis import extract
from mapforge.osufile import parse

ROOT = Path(__file__).resolve().parents[1] / ".local"


def features(j: Path):
    """特徴量は .local/cache に残す。analysis.extract を変えたらキャッシュを消すこと。"""
    c = ROOT / "cache" / f"{j.stem}.pkl"
    if c.exists():
        return pickle.loads(c.read_bytes())
    f = extract(audio.load(j.with_suffix(".opus")))
    c.parent.mkdir(parents=True, exist_ok=True)
    c.write_bytes(pickle.dumps(f))
    return f


def one(j: Path):
    f = features(j)
    out = []
    for m in json.loads(j.read_text("utf-8")):
        r = rhythm.labels_from_map(parse(m["content"]))
        if r is None or r[2] < 0.9 or not 0.8 < m["stars"] < 9:
            continue
        g, lab, _ = r
        X = rhythm.static_inputs(f, g, m["stars"])
        dens = rhythm.is_hit(lab).sum() / max(1.0, g.times[-1] - g.times[0])
        out.append((X.astype(np.float16), lab, m["stars"], dens))
    return out


if __name__ == "__main__":
    files = sorted((ROOT / "ref" / "tracks").glob("*.json"))
    with Pool(6) as p:
        rows = p.map(one, files, chunksize=4)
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
