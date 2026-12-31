"""曲 → 譜面。解析、リズム、配置、★合わせをつなぐ。"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter1d

from . import analysis, audio, check, rhythm
from .osufile import CLAP, FINISH, Beatmap, HitObject, TimingPoint
from .placement import Note, Placer
from .style import Style

STAR_KEYS = [1.2, 1.8, 2.25, 2.85, 3.6, 4.35, 5.0, 5.65, 6.5, 8.0]
TABLE = {  # 実譜面の★ごとの中央値
    "ar": [3, 3.5, 5, 6, 8, 8.7, 9, 9.2, 9.4, 9.7],
    "od": [2, 3, 4, 5, 6.2, 7.5, 8, 8.5, 9, 9.2],
    "cs": [3, 3, 3.2, 3.7, 4, 4, 4, 4, 4, 4],
    "hp": [2, 2.3, 3, 4, 5, 5.4, 5.5, 6, 5.7, 5],
    "speed": [157, 240, 285, 333, 408, 469, 514, 567, 662, 800],  # スライダー px/秒
    "combo": [8, 8, 8, 4, 4, 4, 4, 4, 2, 2],  # 新しいコンボの間隔(拍)
}
PRESETS = {"Easy": 1.7, "Normal": 2.3, "Hard": 3.4, "Insane": 4.7, "Extra": 5.8}


def lookup(key: str, stars: float) -> float:
    return float(np.interp(stars, STAR_KEYS, TABLE[key]))


def level_name(stars: float) -> str:
    for limit, name in ((2.0, "Easy"), (2.7, "Normal"), (4.0, "Hard"), (5.3, "Insane"), (6.5, "Extra")):
        if stars < limit:
            return name
    return "Expert+"


@dataclass
class Song:
    """解析済みの曲。難易度をいくつ作っても解析は1回で済む。"""

    path: Path
    features: analysis.Features
    tempo: analysis.Tempo
    div: int
    start: float
    end: float
    kiai: list[tuple[float, float]]  # 秒
    title: str = "Untitled"
    artist: str = "Unknown"

    def with_tempo(self, bpm: float | None, offset_ms: float | None, div: int | None = None) -> Song:
        off = None if offset_ms is None else offset_ms / 1000
        t = analysis.estimate_tempo(self.features, bpm, off)
        return replace(
            self, tempo=t, div=div or rhythm.choose_div(self.features, t), kiai=find_kiai(self.features, t)
        )


def analyze(
    path: str | Path, bpm: float | None = None, offset_ms: float | None = None,
    title: str | None = None, artist: str | None = None, div: int | None = None,
) -> Song:  # fmt: skip
    path = Path(path)
    f = analysis.extract(audio.load(path))
    tempo = analysis.estimate_tempo(f, bpm, None if offset_ms is None else offset_ms / 1000)
    start, end = audible_range(f)
    tag = audio.tags(path)
    return Song(
        path, f, tempo, div or rhythm.choose_div(f, tempo), start, end, find_kiai(f, tempo),
        title or tag.get("title") or path.stem, artist or tag.get("artist") or "Unknown",
    )  # fmt: skip


def audible_range(f: analysis.Features) -> tuple[float, float]:
    loud = f.loud > np.percentile(f.loud, 90) - 32
    idx = np.flatnonzero(loud)
    if len(idx) == 0:
        raise ValueError("音が入っていないファイルです")
    return max(0.0, idx[0] / analysis.FPS - 0.05), min(f.duration - 0.3, idx[-1] / analysis.FPS)


def find_kiai(f: analysis.Features, tempo: analysis.Tempo) -> list[tuple[float, float]]:
    """サビらしい所: 4小節単位で見て、音量と打点がともに大きいまとまり。"""
    beats = tempo.beats(f.duration - 0.2)
    first = int(np.argmin(np.abs(beats - tempo.segments[0].time)))
    bars = beats[first % 4 :: 4]
    if len(bars) < 24:
        return []
    fr = np.clip((bars * analysis.FPS).astype(int), 0, f.onset.shape[1] - 1)
    loud = np.array([f.loud[a:b].mean() for a, b in zip(fr[:-1], fr[1:], strict=True)])
    hits = np.array([f.onset[2:, a:b].mean() for a, b in zip(fr[:-1], fr[1:], strict=True)])

    def z(v: np.ndarray) -> np.ndarray:
        return (v - v.mean()) / (v.std() + 1e-9)

    s = uniform_filter1d(z(loud) + 0.6 * z(hits), 4)
    blocks = [(i, min(i + 4, len(s))) for i in range(0, len(s), 4)]
    level = np.array([s[a:b].mean() for a, b in blocks])
    hot = level > np.quantile(level, 0.68)
    # 1ブロックだけの抜け・はみ出しをならす
    for i in range(1, len(hot) - 1):
        if hot[i - 1] == hot[i + 1] != hot[i]:
            hot[i] = hot[i - 1]
    out, i = [], 0
    while i < len(hot):
        j = i
        while j < len(hot) and hot[j]:
            j += 1
        if j - i >= 2:
            out.append((float(bars[blocks[i][0]]), float(bars[blocks[j - 1][1]])))
        i = max(j, i + 1)
    return out


@dataclass
class Options:
    engine: str = "style"  # style (B) / rule (A)
    style: Style | None = None
    seed: int = 1
    density: float = 1.0  # ノーツ量の倍率
    slider: float | None = None  # スライダー率。None なら手本か標準値
    spread_range: tuple[float, float] = (0.6, 1.9)
    creator: str = "mapforge"


@dataclass
class Result:
    beatmap: Beatmap
    stars: float
    target: float
    issues: list[str] = field(default_factory=list)
    borrowed: float = 0.0  # 手本の形を使えたノーツの割合


def active_ticks(song: Song, g: rhythm.Grid) -> np.ndarray:
    """無音に近い所は休みにする。"""
    f = song.features
    i = np.clip((g.times * analysis.FPS).astype(int), 0, len(f.loud) - 1)
    loud = uniform_filter1d(f.loud, int(analysis.FPS * 0.5))[i]
    return (loud > np.percentile(f.loud, 90) - 32) & (g.times >= song.start - 0.03) & (g.times <= song.end)


def energy_curve(song: Song, g: rhythm.Grid) -> np.ndarray:
    f = song.features
    i = np.clip((g.times * analysis.FPS).astype(int), 0, len(f.loud) - 1)
    loud = uniform_filter1d(f.loud, int(analysis.FPS * 4))[i]
    top = np.percentile(loud, 90)
    e = np.interp(loud - top, [-14, -5, 0], [0.8, 0.95, 1.05])
    for a, b in song.kiai:
        e[(g.times >= a - 0.02) & (g.times < b - 0.02)] += 0.08
    return e


def make_map(song: Song, stars: float, opt: Options, log: Callable[[str], None] = lambda s: None) -> Result:
    stars = float(np.clip(stars, 1.0, 9.0))
    f = song.features
    g = rhythm.make_grid(song.tempo, max(0.0, song.start - 0.05), song.end, song.div)
    act = active_ticks(song, g)
    seconds = float((act * g.beat / g.div).sum())
    if seconds < 3:
        raise ValueError("譜面を置ける区間がほとんどありません")
    learned = opt.engine == "style"
    listener = rhythm.Listener(f, g, stars) if learned else None
    share = opt.slider
    if share is None:
        share = (
            opt.style.slider_share(stars)
            if learned and opt.style
            else float(np.interp(stars, [1.5, 3, 5, 7], [0.57, 0.49, 0.42, 0.38]))
        )
    energy = energy_curve(song, g)
    base = max(0.4, rhythm.target_density(stars)) * seconds * opt.density

    density, spread = 1.0, 1.0
    lo, hi = opt.spread_range if learned else (opt.spread_range[0], 2.6)
    best: Result | None = None
    cached: tuple[float, list[Note], Beatmap] | None = None
    for _ in range(9):
        if cached is None or cached[0] != density:
            rng = np.random.default_rng(opt.seed)
            count = max(8, round(base * density))
            if listener:
                labels = _slider_match(listener, listener.choose(count, act), opt.seed, share, act)
            else:
                labels = _trim_sliders(rhythm.by_rules(f, g, stars, count, act), share, rng)
            shell = timing_shell(song, stars, opt)
            cached = (density, to_notes(labels, g, song, shell, stars, energy), shell)
        _, notes, shell = cached
        placer = Placer(
            notes,
            stars,
            shell.cs,
            spread,
            np.random.default_rng(opt.seed + 1),
            opt.style if learned else None,
        )
        bm = replace(shell, objects=placer.run())
        _breaks(bm)
        got = check.stars(bm)
        log(f"★{got:.2f}（目標 {stars:.2f}）  密度×{density:.2f} 間隔×{spread:.2f}")
        if best is None or abs(got - stars) < abs(best.stars - stars):
            best = Result(bm, got, stars, borrowed=placer.from_style / max(1, len(notes)))
        if abs(got - stars) < 0.06:
            break
        # ★は間隔にも密度にもおおむねべき乗で効く。まず間隔、届かなければ密度を動かす
        want = spread * (stars / got) ** 1.4
        if lo <= want <= hi:
            spread = want
        else:
            spread = float(np.clip(want, lo, hi)) * 0.7 + 0.3
            density *= float(np.clip((stars / got) ** 1.2, 0.7, 1.4))
    best.issues = check.problems(best.beatmap, f.duration * 1000)
    return best


def timing_shell(song: Song, stars: float, opt: Options) -> Beatmap:
    """ノーツ以外（設定とタイミング）を埋めた譜面。"""
    beat = float(np.median([s.beat_length for s in song.tempo.segments]))
    how = "手本から合成" if opt.engine == "style" else "ルール"
    bm = Beatmap(
        title=song.title, artist=song.artist, creator=opt.creator, version=level_name(stars),
        tags=f"mapforge auto-generated {'style' if opt.engine == 'style' else 'rule'} 自動生成 {how}",
        ar=round(lookup("ar", stars), 1), od=round(lookup("od", stars), 1),
        cs=round(lookup("cs", stars), 1), hp=round(lookup("hp", stars), 1),
        slider_multiplier=round(float(np.clip(lookup("speed", stars) * beat / 100, 0.6, 3.4)), 2),
    )  # fmt: skip
    first = song.tempo.segments[0]
    for i, s in enumerate(song.tempo.segments):
        t = s.time
        if i == 0:  # 最初の赤線は曲頭に近い小節の頭へ
            bar = s.beat_length * song.tempo.meter
            t -= math.floor(t / bar) * bar
        bm.timing.append(TimingPoint(t * 1000, s.beat_length * 1000, song.tempo.meter))
    for a, b in song.kiai:
        for t, on in ((a, True), (b, False)):
            bm.timing.append(
                TimingPoint(round(t * 1000), -100, song.tempo.meter, 2, 70 if on else 60, False, on)
            )
    bm.timing.sort(key=lambda p: (p.time, not p.uninherited))
    peak = song.kiai[0][0] if song.kiai else first.time + (song.end - first.time) * 0.4
    bm.preview_time = round(peak * 1000)
    return bm


def _slider_match(
    m: rhythm.Listener, hits: np.ndarray, seed: int, share: float, act: np.ndarray
) -> np.ndarray:
    """スライダー率が狙いに近づくように偏りを探す。"""
    lo, hi, best = -4.0, 4.0, None
    for _ in range(5):
        mid = (lo + hi) / 2
        lab = m.label(hits, np.random.default_rng(seed), mid, active=act)
        got = (lab == rhythm.HEAD).sum() / max(1, rhythm.is_hit(lab).sum())
        if best is None or abs(got - share) < best[0]:
            best = (abs(got - share), lab)
        lo, hi = (mid, hi) if got < share else (lo, mid)
    return best[1]


def _trim_sliders(lab: np.ndarray, share: float, rng: np.random.Generator) -> np.ndarray:
    """ルール版はスライダーが多すぎるので、狙いの率まで円に戻す。"""
    heads = np.flatnonzero(lab == rhythm.HEAD)
    extra = len(heads) - int(share * rhythm.is_hit(lab).sum())
    for h in rng.permutation(heads)[: max(0, extra)]:
        lab[h] = rhythm.CIRCLE
        k = h + 1
        while k < len(lab) and lab[k] in (rhythm.HOLD, rhythm.REPEAT, rhythm.TAIL):
            stop = lab[k] == rhythm.TAIL
            lab[k] = rhythm.NONE
            k += 1
            if stop:
                break
    return lab


def to_notes(
    lab: np.ndarray, g: rhythm.Grid, song: Song, shell: Beatmap, stars: float, energy: np.ndarray
) -> list[Note]:
    out: list[Note] = []
    every = round(lookup("combo", stars) / 4) or 0.5  # 小節数。0.5 は2拍ごと
    span_ticks = max(1, int(every * song.tempo.meter * g.div))
    bar0 = g.pos[0]
    prev_end, last_combo = None, None
    kiai_at = np.array([a for a, _ in song.kiai])
    i = 0
    while i < len(lab):
        if lab[i] not in (rhythm.CIRCLE, rhythm.HEAD):
            i += 1
            continue
        beat = float(g.beat[i])
        t = float(g.times[i])
        n = Note(t * 1000, "circle", 4.0 if prev_end is None else (t - prev_end) / beat, beat * 1000)
        n.energy = float(energy[i])
        j = i
        if lab[i] == rhythm.HEAD:
            j = i + 1
            while lab[j] != rhythm.TAIL:
                j += 1
            ticks, slides = j - i, 1 + int((lab[i:j] == rhythm.REPEAT).sum())
            if ticks % slides:
                slides = 1
            n.kind, n.slides, n.duration = "slider", slides, ticks / g.div
            n.px = n.duration / n.slides * shell.slider_multiplier * 100 * shell.sv_at(n.time)
            while n.px > 330:  # 画面を横切りすぎるので折り返す
                n.slides *= 2
                n.px /= 2
            if n.px < 14:  # 見えないほど短いものは円に
                n.kind, n.slides, n.duration, n.px, j = "circle", 1, 0.0, 0.0, i
        combo = (i + bar0) // span_ticks
        rested = prev_end is None or t - prev_end > beat * 3
        n.new_combo = bool(rested or combo != last_combo)
        last_combo = combo
        # 効果音: 2・4拍目に手拍子、サビ頭にシンバル
        for k in range(n.slides + 1 if n.kind == "slider" else 1):
            at = min(len(g) - 1, i + round((j - i) * k / n.slides))
            h = 0
            if g.pos[at] % g.div == 0 and (g.pos[at] // g.div) % 2 == 1 and stars > 1.9:
                h |= CLAP
            if len(kiai_at) and np.abs(kiai_at - g.times[at]).min() < 0.02:
                h |= FINISH
            n.sounds.append(h)
        out.append(n)
        prev_end = float(g.times[j])
        i = j + 1
    return out


def _breaks(bm: Beatmap) -> None:
    pre = 1000  # 再開の前に、次のノーツが見える時間を残す
    bm.breaks = [
        (a.end + 200, b.time - pre)
        for a, b in zip(bm.objects, bm.objects[1:], strict=False)
        if b.time - a.end > 200 + pre + 2500
    ]


def splice(song: Song, old: Result, new: Result, start_ms: float, end_ms: float) -> Result:
    """start..end だけ new に差し替え、残りは old のまま使う。"""
    keep = [o for o in old.beatmap.objects if o.end < start_ms or o.time > end_ms]
    fresh = [o for o in new.beatmap.objects if o.time >= start_ms and o.end <= end_ms]
    merged: list[HitObject] = []
    for o in sorted(keep + fresh, key=lambda o: o.time):
        if not merged or o.time >= merged[-1].end + 10:
            merged.append(o)
    bm = replace(old.beatmap, objects=merged)
    _breaks(bm)
    return Result(
        bm, check.stars(bm), old.target, check.problems(bm, song.features.duration * 1000), new.borrowed
    )
