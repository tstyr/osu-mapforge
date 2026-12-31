"""できた譜面の自動検査。"""

from __future__ import annotations

import rosu_pp_py as rosu

from .osufile import HEIGHT, WIDTH, Beatmap, curve_path


def stars(bm: Beatmap | str) -> float:
    text = bm if isinstance(bm, str) else bm.dumps()
    return float(rosu.Difficulty().calculate(rosu.Beatmap(content=text)).stars)


def max_pp(bm: Beatmap) -> float:
    return float(rosu.Performance(accuracy=100).calculate(rosu.Beatmap(content=bm.dumps())).pp)


def problems(bm: Beatmap, audio_ms: float | None = None) -> list[str]:
    """遊べない・見た目が壊れる類の問題を挙げる。空なら合格。"""
    out: list[str] = []
    if not bm.objects:
        return ["ノーツがありません"]
    if not any(p.uninherited for p in bm.timing):
        return ["赤線がありません"]
    prev = None
    for o in bm.objects:
        at = f"{o.time}ms"
        if not (0 <= o.x <= WIDTH and 0 <= o.y <= HEIGHT):
            out.append(f"{at}: 画面外")
        if prev is not None and o.time < prev.end + (10 if prev.kind != "circle" else 1):
            out.append(f"{at}: 前のノーツと時間が重なる")
        red = bm.red_at(o.time)
        snap = min(abs((o.time - red.time) / (red.beat_length / d) % 1 - 0.5) for d in (12, 16))
        if (0.5 - snap) * red.beat_length / 12 > 2:
            out.append(f"{at}: 拍に乗っていない")
        if o.kind == "slider":
            if abs(o.time + bm.slider_duration(o) - o.end_time) > 3:
                out.append(f"{at}: スライダーの長さと速度が合わない")
            if any(not (-1 <= x <= WIDTH + 1 and -1 <= y <= HEIGHT + 1) for x, y in curve_path(o)):
                out.append(f"{at}: スライダーが画面外")
        prev = o
    if bm.objects[0].time < 0:
        out.append("曲が始まる前にノーツがある")
    if audio_ms is not None and max(o.end for o in bm.objects) > audio_ms:
        out.append("曲が終わった後にノーツがある")
    return out
