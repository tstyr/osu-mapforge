"""`.osu` / `.osz` の読み書き。osu!standard (mode 0) だけを扱う。"""

from __future__ import annotations

import math
import re
import zipfile
from dataclasses import dataclass, field, replace
from pathlib import Path

WIDTH, HEIGHT = 512, 384

NORMAL, WHISTLE, FINISH, CLAP = 1, 2, 4, 8


@dataclass
class TimingPoint:
    time: float
    beat_length: float  # 赤線: 1拍の長さ(ms)。緑線: -100/SV倍率
    meter: int = 4
    sample_set: int = 2
    volume: int = 60
    uninherited: bool = True
    kiai: bool = False

    @property
    def sv(self) -> float:
        return 1.0 if self.uninherited else min(10.0, max(0.1, -100.0 / self.beat_length))


@dataclass
class HitObject:
    time: int
    x: int
    y: int
    kind: str = "circle"  # circle / slider / spinner
    new_combo: bool = False
    hitsound: int = 0
    end_time: int = 0  # slider / spinner の終わり
    curve: str = "L"
    points: list[tuple[int, int]] = field(default_factory=list)  # 始点を除く制御点
    slides: int = 1
    length: float = 0.0
    edge_sounds: list[int] = field(default_factory=list)

    @property
    def end(self) -> int:
        return self.time if self.kind == "circle" else self.end_time


@dataclass
class Beatmap:
    title: str = "Untitled"
    artist: str = "Unknown"
    creator: str = "mapforge"
    version: str = "Normal"
    source: str = ""
    tags: str = ""
    audio_filename: str = "audio.mp3"
    background: str = ""
    preview_time: int = -1
    hp: float = 5
    cs: float = 4
    od: float = 7
    ar: float = 8
    slider_multiplier: float = 1.4
    tick_rate: float = 1
    stack_leniency: float = 0.7
    mode: int = 0
    timing: list[TimingPoint] = field(default_factory=list)
    breaks: list[tuple[int, int]] = field(default_factory=list)
    objects: list[HitObject] = field(default_factory=list)

    # ---- タイミング -------------------------------------------------------
    def red_at(self, t: float) -> TimingPoint:
        reds = [p for p in self.timing if p.uninherited]
        cur = reds[0]
        for p in reds:
            if p.time <= t + 1:
                cur = p
        return cur

    def sv_at(self, t: float) -> float:
        sv = 1.0
        for p in self.timing:
            if p.time > t + 1:
                break
            sv = p.sv
        return sv

    def slider_duration(self, o: HitObject) -> float:
        """1往復分ではなく、折り返しを含む全体の長さ(ms)。"""
        velocity = self.slider_multiplier * 100 * self.sv_at(o.time)
        return o.length / velocity * self.red_at(o.time).beat_length * o.slides

    # ---- 書き出し ---------------------------------------------------------
    def dumps(self) -> str:
        def num(v: float) -> str:
            return f"{v:.12g}"

        lines = [
            "osu file format v14",
            "",
            "[General]",
            f"AudioFilename: {self.audio_filename}",
            "AudioLeadIn: 0",
            f"PreviewTime: {self.preview_time}",
            "Countdown: 0",
            "SampleSet: Soft",
            f"StackLeniency: {num(self.stack_leniency)}",
            f"Mode: {self.mode}",
            "LetterboxInBreaks: 0",
            "WidescreenStoryboard: 1",
            "",
            "[Editor]",
            "DistanceSpacing: 1",
            "BeatDivisor: 4",
            "GridSize: 4",
            "TimelineZoom: 1",
            "",
            "[Metadata]",
            f"Title:{_ascii(self.title)}",
            f"TitleUnicode:{_oneline(self.title)}",
            f"Artist:{_ascii(self.artist)}",
            f"ArtistUnicode:{_oneline(self.artist)}",
            f"Creator:{_oneline(self.creator)}",
            f"Version:{_oneline(self.version)}",
            f"Source:{_oneline(self.source)}",
            f"Tags:{_oneline(self.tags)}",
            "BeatmapID:0",
            "BeatmapSetID:-1",
            "",
            "[Difficulty]",
            f"HPDrainRate:{num(self.hp)}",
            f"CircleSize:{num(self.cs)}",
            f"OverallDifficulty:{num(self.od)}",
            f"ApproachRate:{num(self.ar)}",
            f"SliderMultiplier:{num(self.slider_multiplier)}",
            f"SliderTickRate:{num(self.tick_rate)}",
            "",
            "[Events]",
            "//Background and Video events",
        ]
        if self.background:
            lines.append(f'0,0,"{self.background}",0,0')
        lines.append("//Break Periods")
        lines += [f"2,{a},{b}" for a, b in self.breaks]
        lines += ["", "[TimingPoints]"]
        for p in self.timing:
            lines.append(
                f"{num(p.time)},{num(p.beat_length)},{p.meter},{p.sample_set},0,{p.volume},"
                f"{int(p.uninherited)},{int(p.kiai)}"
            )
        lines += ["", "", "[Colours]"]
        for i, c in enumerate(("255,140,170", "120,200,255", "255,215,110", "150,235,170"), 1):
            lines.append(f"Combo{i} : {c}")
        lines += ["", "[HitObjects]"]
        lines += [_dump_object(o) for o in self.objects]
        return "\n".join(lines) + "\n"


def _oneline(s: str) -> str:
    return re.sub(r"[\r\n]+", " ", str(s)).strip()


def _ascii(s: str) -> str:
    """Title / Artist は ASCII だけ。日本語名などは Unicode 側に残る。"""
    out = _oneline(s).encode("ascii", "ignore").decode().strip()
    return out or "Untitled"


def _dump_object(o: HitObject) -> str:
    nc = 4 if o.new_combo else 0
    head = f"{o.x},{o.y},{o.time}"
    if o.kind == "circle":
        return f"{head},{1 | nc},{o.hitsound},0:0:0:0:"
    if o.kind == "spinner":
        return f"{head},{8 | nc},{o.hitsound},{o.end_time},0:0:0:0:"
    pts = "|".join(f"{x}:{y}" for x, y in o.points)
    edges = (o.edge_sounds + [0] * (o.slides + 1))[: o.slides + 1]
    return (
        f"{head},{2 | nc},{o.hitsound},{o.curve}|{pts},{o.slides},{o.length:.12g},"
        f"{'|'.join(map(str, edges))},{'|'.join(['0:0'] * len(edges))},0:0:0:0:"
    )


def parse(text: str) -> Beatmap:
    """`.osu` を読む。壊れた行は飛ばす（古い譜面には珍しくない）。"""
    bm = Beatmap(timing=[], objects=[])
    kv: dict[str, str] = {}
    section = ""
    raw_objects: list[str] = []
    for line in text.replace("\ufeff", "").splitlines():
        s = line.strip()
        if not s or s.startswith("//"):
            continue
        if s.startswith("[") and s.endswith("]"):
            section = s[1:-1]
        elif section in ("General", "Metadata", "Difficulty"):
            k, _, v = s.partition(":")
            kv[k.strip()] = v.strip()
        elif section == "Events":
            f = s.split(",")
            try:
                if f[0] in ("2", "Break"):
                    bm.breaks.append((int(float(f[1])), int(float(f[2]))))
                elif f[0] == "0" and len(f) > 2:
                    bm.background = f[2].strip('"')
            except (ValueError, IndexError):
                pass
        elif section == "TimingPoints":
            f = s.split(",")
            try:
                beat = float(f[1])
                red = len(f) <= 6 or f[6].strip() == "1"
                if not math.isfinite(beat) or beat == 0 or (red and beat < 0):
                    continue
                bm.timing.append(
                    TimingPoint(
                        float(f[0]),
                        beat,
                        int(f[2]) if len(f) > 2 else 4,
                        int(f[3]) if len(f) > 3 else 1,
                        int(f[5]) if len(f) > 5 else 100,
                        red,
                        bool(int(f[7]) & 1) if len(f) > 7 else False,
                    )
                )
            except (ValueError, IndexError):
                pass
        elif section == "HitObjects":
            raw_objects.append(s)

    def num(k: str, default: float) -> float:
        try:
            return float(kv[k])
        except (KeyError, ValueError):
            return default

    bm.title = kv.get("TitleUnicode") or kv.get("Title", "")
    bm.artist = kv.get("ArtistUnicode") or kv.get("Artist", "")
    bm.creator, bm.version = kv.get("Creator", ""), kv.get("Version", "")
    bm.source, bm.tags = kv.get("Source", ""), kv.get("Tags", "")
    bm.audio_filename = kv.get("AudioFilename", "")
    bm.preview_time = int(num("PreviewTime", -1))
    bm.mode = int(num("Mode", 0))
    bm.hp, bm.cs = num("HPDrainRate", 5), num("CircleSize", 5)
    bm.od = num("OverallDifficulty", 5)
    bm.ar = num("ApproachRate", bm.od)
    bm.slider_multiplier, bm.tick_rate = num("SliderMultiplier", 1.4), num("SliderTickRate", 1)
    bm.stack_leniency = num("StackLeniency", 0.7)
    # 同時刻なら赤線が先
    bm.timing.sort(key=lambda p: (p.time, not p.uninherited))
    if not any(p.uninherited for p in bm.timing):
        return bm
    for s in raw_objects:
        try:
            o = _parse_object(s)
        except (ValueError, IndexError):
            continue
        if o.kind == "slider":
            o.end_time = round(o.time + bm.slider_duration(o))
        bm.objects.append(o)
    bm.objects.sort(key=lambda o: o.time)
    return bm


def _parse_object(s: str) -> HitObject:
    f = s.split(",")
    t = int(f[3])
    o = HitObject(int(float(f[2])), int(float(f[0])), int(float(f[1])), new_combo=bool(t & 4))
    o.hitsound = int(f[4])
    if t & 1:
        return o
    if t & 8:
        return replace(o, kind="spinner", end_time=int(float(f[5])))
    if t & 2:
        curve, *pts = f[5].split("|")
        o.kind, o.curve = "slider", curve
        o.points = [(int(float(a)), int(float(b))) for a, b in (p.split(":")[:2] for p in pts if ":" in p)]
        o.slides, o.length = int(f[6]), float(f[7]) if len(f) > 7 else 0.0
        if len(f) > 8 and f[8]:
            o.edge_sounds = [int(e) for e in f[8].split("|")]
        if not o.points or o.length <= 0 or o.slides < 1:
            raise ValueError("bad slider")
        return o
    raise ValueError("unsupported object")


# ---- スライダーの形 ---------------------------------------------------------


def curve_path(o: HitObject, step: float = 4.0) -> list[tuple[float, float]]:
    """スライダーの通り道を約 step px 間隔の点列で返す。length で切る / 延長する。"""
    pts = [(float(o.x), float(o.y))] + [(float(x), float(y)) for x, y in o.points]
    raw: list[tuple[float, float]] = []
    if o.curve == "P" and len(pts) == 3:
        raw = _arc(*pts)
    if not raw:
        if o.curve in ("B", "P"):
            seg = [pts[0]]
            for a, b in zip(pts, pts[1:]):
                if a == b and len(seg) > 1:  # 赤アンカー
                    raw += _bezier(seg)
                    seg = [b]
                elif a != b:
                    seg.append(b)
            if len(seg) > 1:
                raw += _bezier(seg)
        elif o.curve == "C":
            raw = _catmull(pts)
        else:
            raw = pts
    if len(raw) < 2:
        return [pts[0], pts[0]]
    return _resample(raw, o.length, step)


def _bezier(p: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if len(p) == 2:
        return p
    n = max(8, min(64, len(p) * 8))
    out = []
    for i in range(n + 1):
        t = i / n
        q = p
        while len(q) > 1:
            q = [(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t) for a, b in zip(q, q[1:])]
        out.append(q[0])
    return out


def _catmull(p: list[tuple[float, float]]) -> list[tuple[float, float]]:
    out = []
    for i in range(len(p) - 1):
        a, b, c, d = p[max(0, i - 1)], p[i], p[i + 1], p[min(len(p) - 1, i + 2)]
        for k in range(13):
            t = k / 12
            out.append(
                tuple(
                    0.5
                    * (
                        2 * b[j]
                        + (c[j] - a[j]) * t
                        + (2 * a[j] - 5 * b[j] + 4 * c[j] - d[j]) * t * t
                        + (3 * b[j] - a[j] - 3 * c[j] + d[j]) * t**3
                    )
                    for j in (0, 1)
                )
            )
    return out


def _arc(a, b, c) -> list[tuple[float, float]]:
    d = 2 * (a[0] * (b[1] - c[1]) + b[0] * (c[1] - a[1]) + c[0] * (a[1] - b[1]))
    if abs(d) < 1e-3:
        return []
    sa, sb, sc = (p[0] ** 2 + p[1] ** 2 for p in (a, b, c))
    ux = (sa * (b[1] - c[1]) + sb * (c[1] - a[1]) + sc * (a[1] - b[1])) / d
    uy = (sa * (c[0] - b[0]) + sb * (a[0] - c[0]) + sc * (b[0] - a[0])) / d
    r = math.hypot(a[0] - ux, a[1] - uy)
    t0, tb, t1 = (math.atan2(p[1] - uy, p[0] - ux) for p in (a, b, c))
    ccw = (tb - t0) % math.tau < (t1 - t0) % math.tau
    sweep = (t1 - t0) % math.tau if ccw else -((t0 - t1) % math.tau)
    n = max(8, int(abs(sweep) * r / 6))
    return [
        (ux + r * math.cos(t0 + sweep * i / n), uy + r * math.sin(t0 + sweep * i / n)) for i in range(n + 1)
    ]


def _resample(p: list[tuple[float, float]], length: float, step: float) -> list[tuple[float, float]]:
    out, done = [p[0]], 0.0
    n = max(1, math.ceil(length / step))
    marks = [length * (i + 1) / n for i in range(n)]
    k = 0
    a = p[0]
    last = (1.0, 0.0)
    for b in p[1:]:
        d = math.dist(a, b)
        if d < 1e-9:
            continue
        last = ((b[0] - a[0]) / d, (b[1] - a[1]) / d)
        while k < n and marks[k] <= done + d:
            u = marks[k] - done
            out.append((a[0] + last[0] * u, a[1] + last[1] * u))
            k += 1
        done += d
        a = b
    while k < n:  # 制御点より長い分は直進
        u = marks[k] - done
        out.append((a[0] + last[0] * u, a[1] + last[1] * u))
        k += 1
    return out


def path_length(o: HitObject) -> float:
    """制御点だけから求めた長さ（length での切り詰めなし）。"""
    p = _raw(o)
    return sum(math.dist(a, b) for a, b in zip(p, p[1:]))


def _raw(o: HitObject) -> list[tuple[float, float]]:
    pts = [(float(o.x), float(o.y))] + [(float(x), float(y)) for x, y in o.points]
    if o.curve == "P" and len(pts) == 3:
        return _arc(*pts) or pts
    if o.curve == "B":
        return _bezier(pts)
    return pts


def fit_inside(o: HitObject) -> None:
    """画面からはみ出したノーツを内側へ寄せる。大きすぎるスライダーは縮めず、寄せるだけ。"""
    p = curve_path(o) if o.kind == "slider" else [(o.x, o.y)]
    move = []
    for k, size in ((0, WIDTH), (1, HEIGHT)):
        lo, hi = min(q[k] for q in p), max(q[k] for q in p)
        move.append(math.ceil(-lo) if lo < 0 else -math.ceil(hi - size) if hi > size else 0)
    if any(move):
        o.x, o.y = o.x + move[0], o.y + move[1]
        o.points = [(x + move[0], y + move[1]) for x, y in o.points]


# ---- .osz -------------------------------------------------------------------


def safe_name(s: str) -> str:
    s = re.sub(r'[\\/:*?"<>|\x00-\x1f]', "_", _oneline(s)).strip(" .")
    return s[:80] or "untitled"


def write_osz(path: Path, maps: list[Beatmap], files: dict[str, Path]) -> Path:
    """maps と、zip 内の名前 → 実ファイル の対応から .osz を作る。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name, src in files.items():
            z.write(src, name)
        for m in maps:  # 中のファイル名は、文字化けしないよう英数字だけにする
            name = f"{_ascii(m.artist)} - {_ascii(m.title)} ({_ascii(m.creator)}) [{_ascii(m.version)}]"
            z.writestr(safe_name(name) + ".osu", m.dumps())
    return path


def read_osz(path: Path) -> list[Beatmap]:
    with zipfile.ZipFile(path) as z:
        return [
            parse(z.read(n).decode("utf-8", "replace")) for n in z.namelist() if n.lower().endswith(".osu")
        ]
