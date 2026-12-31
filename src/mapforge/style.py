"""配置の手本。実際の譜面を「前のノーツからどう動いたか」の列に直して貯める。

保存先の .npz は元の譜面の形そのものを含むので、再配布しないこと。
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .osufile import Beatmap, curve_path, parse, read_osz

LEVELS = (8, 6, 4, 3, 2, 1)
KIND = {"circle": 0, "slider": 1, "spinner": 2}
CURVES = "LPB"


def note_code(gap_beats: float, kind: int, dur_beats: float, slides: int) -> int:
    """リズムが同じかどうかを見る番号。1/12 拍単位。"""
    gap = min(48, max(0, round(gap_beats * 12)))
    dur = min(96, max(0, round(dur_beats * 12)))
    return gap | kind << 6 | dur << 8 | min(slides, 7) << 15


def _roll(code: np.ndarray, n: int) -> np.ndarray:
    """n 個連続の番号をまとめたハッシュ。"""
    h = np.zeros(max(0, len(code) - n + 1), np.uint64)
    with np.errstate(over="ignore"):
        for k in range(n):
            h = h * np.uint64(1_000_003) + code[k : k + len(h)].astype(np.uint64) + np.uint64(7)
    return h


@dataclass
class Style:
    map_id: np.ndarray
    stars: np.ndarray
    code: np.ndarray
    beat: np.ndarray  # 1拍(ms)
    move: np.ndarray  # (N,2) 前のノーツの終点 → この始点
    span: np.ndarray  # (N,2) 始点 → スライダー終点（折り返しを含めた最終位置ではなく、片道の端）
    mids: np.ndarray  # (N,3,2) スライダーの途中の点（はみ出しの判定用）
    heading: np.ndarray  # 直前の移動方向
    length: np.ndarray
    slides: np.ndarray
    curve: np.ndarray
    ctrl_at: np.ndarray  # (N+1,)
    ctrl: np.ndarray  # (M,2) 始点からの相対
    slider_ratio: np.ndarray  # (K,2) 譜面ごとの (★, スライダー率)

    def __post_init__(self) -> None:
        self._index: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        n = len(self.code)
        for lv in LEVELS:
            h = _roll(self.code, lv)
            if not len(h):
                continue
            ok = self.map_id[: n - lv + 1] == self.map_id[lv - 1 :]
            at = np.flatnonzero(ok)
            order = np.argsort(h[at], kind="stable")
            self._index[lv] = (h[at][order], at[order])

    def __len__(self) -> int:
        return len(self.code)

    def find(self, codes: np.ndarray) -> np.ndarray:
        """codes と同じリズムの並びが始まる位置。"""
        if len(codes) not in self._index:
            return np.zeros(0, int)
        key = _roll(np.asarray(codes), len(codes))[0]
        h, at = self._index[len(codes)]
        return at[np.searchsorted(h, key, "left") : np.searchsorted(h, key, "right")]

    def slider_share(self, stars: float) -> float:
        r = self.slider_ratio
        w = np.exp(-0.5 * ((r[:, 0] - stars) / 0.6) ** 2) + 1e-6
        return float((w * r[:, 1]).sum() / w.sum())

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **{k: v for k, v in vars(self).items() if not k.startswith("_")})

    @classmethod
    def load(cls, path: Path) -> Style:
        with np.load(path) as z:
            return cls(**{k: z[k] for k in z.files})


def _map_rows(bm: Beatmap) -> list[tuple] | None:
    objs = [o for o in bm.objects]
    if bm.mode != 0 or len(objs) < 20 or not any(p.uninherited for p in bm.timing):
        return None
    rows = []
    prev_end, prev_time, head = None, 0.0, 0.0
    for o in objs:
        beat = bm.red_at(o.time).beat_length
        kind = KIND[o.kind]
        span, mids, ctrl, curve, length, slides = (0.0, 0.0), [(0.0, 0.0)] * 3, [], 0, 0.0, 1
        end = (float(o.x), float(o.y))
        dur = (o.end - o.time) / beat
        if o.kind == "slider":
            if o.curve not in CURVES or len(o.points) > 12 or o.length > 800:
                kind = 3  # 珍しい形は手本にしない
            else:
                path = curve_path(o, max(2.0, o.length / 4))
                pick = [path[round(q * (len(path) - 1))] for q in (0.25, 0.5, 0.75, 1)]
                rel = [(x - o.x, y - o.y) for x, y in pick]
                mids, span = rel[:3], rel[3]
                ctrl = [(x - o.x, y - o.y) for x, y in o.points]
                curve, length, slides = CURVES.index(o.curve), o.length, o.slides
                if o.slides % 2:
                    end = (o.x + span[0], o.y + span[1])
        move = (0.0, 0.0) if prev_end is None else (o.x - prev_end[0], o.y - prev_end[1])
        gap = 4.0 if prev_end is None else (o.time - prev_time) / beat
        rows.append(
            (note_code(gap, kind, dur, slides), beat, move, span, mids, head, length, slides, curve, ctrl)
        )
        if o.kind == "slider" and slides % 2 and kind == 1:
            tail = (span[0] - mids[2][0], span[1] - mids[2][1])
            if math.hypot(*tail) > 1:
                head = math.atan2(tail[1], tail[0])
        elif math.hypot(*move) > 4:
            head = math.atan2(move[1], move[0])
        prev_end, prev_time = end, o.end
    return rows


def build(maps: Iterable[tuple[float, Beatmap]]) -> Style:
    """(★, 譜面) の列から手本を作る。"""
    cols: list[list] = [[] for _ in range(10)]
    ids, stars, ratio = [], [], []
    for n, (st, bm) in enumerate(maps):
        rows = _map_rows(bm)
        if not rows:
            continue
        for r in rows:
            for c, v in zip(cols, r, strict=True):
                c.append(v)
        ids += [n] * len(rows)
        stars += [st] * len(rows)
        ratio.append((st, sum(o.kind == "slider" for o in bm.objects) / len(bm.objects)))
    if not ratio:
        raise ValueError("使える osu!standard の譜面が見つかりません")
    code, beat, move, span, mids, head, length, slides, curve, ctrl = cols
    at = np.concatenate([[0], np.cumsum([len(c) for c in ctrl])])
    flat = [p for c in ctrl for p in c]
    f = np.float32
    return Style(
        np.array(ids, np.int32), np.array(stars, f), np.array(code, np.int64), np.array(beat, f),
        np.array(move, f), np.array(span, f), np.array(mids, f), np.array(head, f), np.array(length, f),
        np.array(slides, np.int16), np.array(curve, np.int8), at.astype(np.int64),
        np.array(flat, f).reshape(-1, 2), np.array(ratio, f),
    )  # fmt: skip


def collect(paths: Iterable[Path]) -> list[Beatmap]:
    """フォルダ・.osz・.osu から譜面を集める。壊れたファイルは飛ばす。"""
    out: list[Beatmap] = []
    for p in paths:
        p = Path(p)
        files = sorted([*p.rglob("*.osz"), *p.rglob("*.osu")]) if p.is_dir() else [p]
        for q in files:
            try:
                out += read_osz(q) if q.suffix.lower() == ".osz" else [parse(q.read_text("utf-8", "replace"))]
            except Exception as e:
                print(f"読み飛ばし: {q.name} ({e})")
    return [b for b in out if b.mode == 0 and b.objects]
