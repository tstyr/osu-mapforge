"""学習・評価スクリプト共通: 参考譜面 (.local/ref/tracks) の読み込み。"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np

from mapforge import audio
from mapforge.analysis import Features, extract
from mapforge.osufile import Beatmap, TimingPoint, parse

ROOT = Path(__file__).resolve().parents[1] / ".local"


def tracks() -> list[Path]:
    files = sorted((ROOT / "ref" / "tracks").glob("*.json"))
    if not files:
        raise SystemExit("参考譜面がありません。先に scripts/fetch_reference.py を実行してください")
    return files


def features(j: Path) -> Features:
    """特徴量は .local/cache に残す。analysis.extract を変えたらキャッシュを消すこと。"""
    c = ROOT / "cache" / f"{j.stem}.pkl"
    if c.exists():
        return pickle.loads(c.read_bytes())
    f = extract(audio.load(j.with_suffix(".opus")))
    c.parent.mkdir(parents=True, exist_ok=True)
    c.write_bytes(pickle.dumps(f))
    return f


def maps(j: Path) -> list[tuple[float, Beatmap]]:
    return [(m["stars"], parse(m["content"])) for m in json.loads(j.read_text("utf-8"))]


def truth(j: Path) -> tuple[list[TimingPoint], np.ndarray] | None:
    """作者が付けた赤線と、そこから数えた拍の時刻(秒)。"""
    ms = [b for _, b in maps(j) if b.timing and len(b.objects) > 30]
    if not ms:
        return None
    b = max(ms, key=lambda b: len(b.objects))
    end = b.objects[-1].time
    reds = [p for p in b.timing if p.uninherited and p.beat_length < 2000 and p.time < end]
    if not reds:
        return None
    stops = [*(p.time - 1 for p in reds[1:]), end]
    beats = np.concatenate([np.arange(p.time, s, p.beat_length) for p, s in zip(reds, stops, strict=True)])
    return reds, beats / 1000


def is_steady(reds: list[TimingPoint]) -> bool:
    return len({round(p.beat_length, 2) for p in reds}) == 1
