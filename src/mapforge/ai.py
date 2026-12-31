"""C: 公開AIモデル Mapperatorinator (MIT) を別環境で動かす。

依存が重く Python 3.10 も必要なので、本体とは別の仮想環境で、別プロセスとして呼び出す。
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import uuid
from collections.abc import Callable
from pathlib import Path

import imageio_ffmpeg

from . import check
from .audio import run_ffmpeg
from .generate import Options, Result, Song, level_name, lookup, timing_shell
from .osufile import fit_inside, parse
from .paths import home

REPO = "https://github.com/OliBomby/Mapperatorinator.git"
COMMIT = "c8f928679293794b5e22d1817a6627a809ecf242"
MODEL = "OliBomby/Mapperatorinator-v32"
SKIP = ("pywebview", "pyqtwebengine", "torch_tb_profiler", "flask", "audioop")  # 画面用など、生成に不要

Log = Callable[[str], None]


def _python() -> Path:
    v = home() / "venv-ai"
    return v / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def ready() -> bool:
    return (
        _python().is_file()
        and (home() / "mapperatorinator" / "inference.py").is_file()
        and (home() / "ai-ready").is_file()
    )


def _env() -> dict[str, str]:
    env = dict(os.environ)
    env.update(
        HF_HOME=str(home() / "hf"), HF_HUB_DISABLE_TELEMETRY="1", WANDB_MODE="disabled",
        PYTHONUTF8="1", PYTHONIOENCODING="utf-8",
        PATH=str(home() / "bin") + os.pathsep + env.get("PATH", ""),
    )  # fmt: skip
    return env


def setup(log: Log = print) -> None:
    """AI用の環境一式を用意する。合計およそ 7GB。途中で止まっても再実行で続きから。"""
    uv = shutil.which("uv") or next(
        iter(
            sorted(
                Path(os.environ.get("LOCALAPPDATA", "")).glob(
                    "Microsoft/WinGet/Packages/astral-sh.uv*/uv.exe"
                )
            )
        ),
        None,
    )
    if not uv:
        raise RuntimeError("uv が必要です: winget install astral-sh.uv")

    def run(*cmd: object, cwd: Path | None = None) -> None:
        subprocess.run([str(c) for c in cmd], check=True, env=_env(), cwd=cwd)

    root = home()
    (root / "bin").mkdir(parents=True, exist_ok=True)
    ff = root / "bin" / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")
    if not ff.exists():
        shutil.copy(imageio_ffmpeg.get_ffmpeg_exe(), ff)
    if not _python().is_file():
        log("Python 3.10 の環境を作ります")
        run(uv, "venv", "--python", "3.10", root / "venv-ai")
    repo = root / "mapperatorinator"
    if not (repo / ".git").exists():
        log("Mapperatorinator を取得します")
        run("git", "clone", "-q", REPO, repo)
    run("git", "-C", repo, "checkout", "-q", COMMIT)
    # cu126 は GTX 10 シリーズ (Pascal) も動く最後の系統。+cu126 まで指定し、CPU版に置き換わるのを防ぐ
    kind = "cu126" if shutil.which("nvidia-smi") else "cpu"
    req = root / "ai-req.txt"
    lines = (repo / "requirements.txt").read_text("utf-8").splitlines()
    wanted = [x for x in lines if not x.lower().startswith(SKIP)]
    req.write_text("\n".join([*wanted, f"torch==2.10.0+{kind}", f"torchaudio==2.10.0+{kind}"]), "utf-8")
    log("PyTorch と依存ライブラリを入れます（数分〜十数分）")
    index = f"https://download.pytorch.org/whl/{kind}"
    run(
        uv, "pip", "install", "--python", _python(), "-r", req,
        "--extra-index-url", index, "--index-strategy", "unsafe-best-match",
    )  # fmt: skip
    log("モデルを取得します（約 870MB）")
    code = (
        "from huggingface_hub import snapshot_download as d;"
        f"d({MODEL!r}, allow_patterns=['*.json','gamemode=0/*'], ignore_patterns=['gamemode=1/*','gamemode=3/*'])"
    )
    run(_python(), "-c", code)
    (root / "ai-ready").write_text(COMMIT, "utf-8")
    log("AIの準備ができました")


def _precision() -> list[str]:
    code = "import torch;print('cpu' if not torch.cuda.is_available() else 'bf16' if torch.cuda.is_bf16_supported(including_emulation=False) else 'fp16')"
    r = subprocess.run([str(_python()), "-c", code], capture_output=True, text=True, env=_env(), check=False)
    kind = (r.stdout.split() or ["cpu"])[-1]
    if kind == "cpu":
        return ["precision=fp32", "fast_decoder_loop=false", "super_timing_fast_loop=false", "device=cpu"]
    return [f"precision={kind}", "fast_decoder_loop=true"]


def make_map(
    song: Song, stars: float, seed: int = 1, log: Log = lambda s: None, retry: bool = True, **kw
) -> Result:
    """AI は★をきっちり守らないので、0.4 以上ずれたら指示をずらして1回だけやり直す。"""
    first = _generate(song, stars, stars, seed, log, **kw)
    miss = stars - first.stars
    if abs(miss) < 0.4 or not retry:
        return first
    log(f"★{first.stars:.2f} になったので、指示を変えてもう一度作ります")
    second = _generate(song, stars, min(10.0, max(1.0, stars + miss)), seed, log, **kw)
    return min(first, second, key=lambda r: abs(r.stars - stars))


def _generate(
    song: Song, stars: float, ask: float, seed: int, log: Log, year: int = 2022,
    descriptors: tuple[str, ...] = (), start_ms: float | None = None, end_ms: float | None = None,
) -> Result:  # fmt: skip
    """拍の情報はこちらから渡し、ノーツだけを AI に作らせる。"""
    if not ready():
        raise RuntimeError("AIがまだ準備できていません: uv run mapforge ai-setup")
    work = home() / "work" / uuid.uuid4().hex[:12]
    work.mkdir(parents=True)
    try:
        wav = work / "audio.wav"
        run_ffmpeg(
            ["-y", "-i", str(song.path), "-vn", "-ac", "1", "-ar", "44100", str(wav)], "音声を変換できません"
        )
        guide = timing_shell(song, stars, Options())
        guide.audio_filename = "audio.wav"
        guide.timing = [p for p in guide.timing if p.uninherited]
        (work / "timing.osu").write_text(guide.dumps(), "utf-8")
        q = lambda p: "'" + str(p).replace("\\", "/") + "'"  # noqa: E731  Hydra の引用符
        args = [
            str(_python()), "-u", "inference.py", "-cn", "v32",
            f"audio_path={q(wav)}", f"output_path={q(work / 'out')}", f"beatmap_path={q(work / 'timing.osu')}",
            "in_context=[TIMING]", "output_type=[MAP,SV]", "gamemode=0", f"difficulty={ask:.2f}", f"year={year}",
            f"seed={seed}", "max_batch_size=4", f"circle_size={lookup('cs', stars):.1f}",
            f"hydra.run.dir={q(work / 'log')}", *_precision(),
        ]  # fmt: skip
        if descriptors:
            args.append("descriptors=[" + ",".join(q(re.sub(r"[^\w/ -]", "", d)) for d in descriptors) + "]")
        if start_ms is not None:
            args.append(f"start_time={int(start_ms)}")
        if end_ms is not None:
            args.append(f"end_time={int(end_ms)}")
        _run(args, log)
        made = sorted((work / "out").glob("*.osu"))
        if not made:
            raise RuntimeError("AIの出力が見つかりません")
        bm = parse(made[0].read_text("utf-8"))
    finally:
        shutil.rmtree(work, ignore_errors=True)
    for o in bm.objects:
        fit_inside(o)
    bm.title, bm.artist, bm.creator = song.title, song.artist, "mapforge"
    bm.version, bm.source, bm.background = f"AI {level_name(stars)}", "", ""
    bm.tags = "mapforge auto-generated ai Mapperatorinator 自動生成"
    bm.preview_time = guide.preview_time
    return Result(bm, check.stars(bm), stars, check.problems(bm, song.features.duration * 1000))


def _run(args: list[str], log: Log) -> None:
    p = subprocess.Popen(
        args, cwd=home() / "mapperatorinator", env=_env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0,
    )  # fmt: skip
    tail: list[str] = []
    last = -1
    buf = ""
    while ch := p.stdout.read(1):
        if ch not in "\r\n":
            buf += ch
            continue
        line, buf = buf.strip(), ""
        if m := re.match(r"(\d+)%\|", line):
            if int(m[1]) // 5 != last:
                last = int(m[1]) // 5
                log(f"AI 生成中 {m[1]}%")
        elif line:
            tail = [*tail[-25:], line]
    if p.wait():
        raise RuntimeError("AIの実行に失敗しました:\n" + "\n".join(tail[-12:]))
