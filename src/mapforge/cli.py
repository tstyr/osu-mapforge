"""mapforge コマンド。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import ai, audio, check, generate, paths, style
from .osufile import Beatmap, safe_name, write_osz

ENGINES = {"rule": "A ルール", "style": "B 手本＋学習リズム", "ai": "C AI"}


def package(song: generate.Song, results: list[generate.Result], out: Path) -> Path:
    """mp3 に変換して .osz にまとめる。同じ名前の難易度には★を付けて区別する。"""
    names: set[str] = set()
    maps: list[Beatmap] = []
    for r in results:
        r.beatmap.audio_filename = "audio.mp3"
        base = r.beatmap.version
        k = 2
        while r.beatmap.version in names:
            r.beatmap.version = f"{base} {k}"
            k += 1
        names.add(r.beatmap.version)
        maps.append(r.beatmap)
    path = out if out.suffix == ".osz" else out / (safe_name(f"{song.artist} - {song.title}") + ".osz")
    tmp = path.with_suffix(".tmp.mp3")
    try:
        return write_osz(path, maps, {"audio.mp3": audio.to_mp3(song.path, tmp)})
    finally:
        tmp.unlink(missing_ok=True)


def build_one(song: generate.Song, stars: float, engine: str, opt: generate.Options, log) -> generate.Result:
    if engine == "ai":
        return ai.make_map(song, stars, opt.seed, log)
    return generate.make_map(song, stars, opt, log)


def cmd_make(a: argparse.Namespace) -> None:
    print("曲を解析しています…")
    song = generate.analyze(a.audio, a.bpm, a.offset, a.title, a.artist, a.div)
    t = song.tempo
    print(
        f"BPM {t.bpm:.3f}  1拍目 {t.segments[0].time * 1000:.0f}ms  テンポ区間 {len(t.segments)}  1拍を{song.div}分割"
    )
    st = None
    if a.engine == "style" and paths.default_missing(a.style):
        print(
            "手本がまだ無いので、リズムだけ学習モデルで選び、配置はルールで作ります（README の「手本を作る」）"
        )
    elif a.engine == "style":
        st = style.Style.load(paths.find_style(a.style))
    opt = generate.Options(engine=a.engine, style=st, seed=a.seed, density=a.density)
    results = []
    for x in a.stars or list(generate.PRESETS.values()):
        r = build_one(song, x, a.engine, opt, lambda s: print("  " + s) if a.verbose else None)
        print(
            f"[{r.beatmap.version}] ★{r.stars:.2f}（目標 {x}） {len(r.beatmap.objects)} ノーツ  最大 {check.max_pp(r.beatmap):.0f}pp 相当"
        )
        for p in r.issues[:5]:
            print("  注意:", p)
        results.append(r)
    print("完成:", package(song, results, a.out))


def cmd_learn(a: argparse.Namespace) -> None:
    maps = style.collect(a.paths)
    s = style.build((check.stars(m), m) for m in maps)
    dst = paths.styles() / f"{safe_name(a.name)}.style.npz"
    s.save(dst)
    print(f"{len(s.slider_ratio)} 譜面 / {len(s)} ノーツを学習しました → {dst}")


def main(argv: list[str] | None = None) -> None:
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(prog="mapforge", description="好きな曲から osu! の譜面を作る")
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make", help="曲から .osz を作る")
    m.add_argument("audio", type=Path)
    m.add_argument("--stars", type=float, nargs="+", help="目標の★。省略すると Easy〜Extra の5つ")
    m.add_argument("--engine", choices=ENGINES, default="style")
    m.add_argument("--style", default="default", help="手本の名前か .npz のパス")
    m.add_argument("--bpm", type=float)
    m.add_argument("--offset", type=float, help="1拍目の位置(ms)")
    m.add_argument("--div", type=int, choices=(3, 4), help="1拍の分割")
    m.add_argument("--density", type=float, default=1.0)
    m.add_argument("--seed", type=int, default=1)
    m.add_argument("--title")
    m.add_argument("--artist")
    m.add_argument("--out", type=Path, default=Path("out"))
    m.add_argument("-v", "--verbose", action="store_true")
    m.set_defaults(fn=cmd_make)
    n = sub.add_parser("learn", help="好きな譜面 (.osz / .osu / フォルダ) を手本にする")
    n.add_argument("paths", type=Path, nargs="+")
    n.add_argument("--name", required=True)
    n.set_defaults(fn=cmd_learn)
    sub.add_parser("ai-setup", help="C: AIモデルを使えるようにする").set_defaults(fn=lambda a: ai.setup())
    w = sub.add_parser("ui", help="ブラウザの画面を開く")
    w.add_argument("--port", type=int, default=7270)
    w.add_argument("--no-open", action="store_true")
    w.set_defaults(fn=lambda a: __import__("mapforge.web", fromlist=["serve"]).serve(a.port, not a.no_open))
    a = p.parse_args(argv)
    try:
        a.fn(a)
    except (RuntimeError, ValueError, FileNotFoundError) as e:
        sys.exit(f"エラー: {e}")
