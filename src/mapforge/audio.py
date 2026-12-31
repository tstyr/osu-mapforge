"""音声の読み込みと、osu! 用 mp3 への変換。"""

from __future__ import annotations

import subprocess
from pathlib import Path

import imageio_ffmpeg
import numpy as np

SR = 22050


def run_ffmpeg(args: list[str], what: str) -> bytes:
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-nostdin", *args]
    r = subprocess.run(cmd, capture_output=True, check=False)
    if r.returncode:
        raise RuntimeError(f"{what}: {r.stderr.decode('utf-8', 'replace').strip()[-400:]}")
    return r.stdout


def load(path: str | Path, sr: int = SR) -> np.ndarray:
    """ffmpeg が読める形式なら何でもモノラル float32 にする。"""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    raw = run_ffmpeg(
        ["-i", str(path), "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
        "音声として読めないファイルです。別の形式で試してください\n詳細",
    )
    y = np.frombuffer(raw, np.float32).copy()
    if len(y) < sr * 5:
        raise ValueError("曲が短すぎます（5秒以上必要です）")
    return y


def to_mp3(src: str | Path, dst: Path) -> Path:
    """必ず再エンコードする。こうすると解析と再生で先頭のずれ方が揃う。"""
    dst.parent.mkdir(parents=True, exist_ok=True)
    run_ffmpeg(
        ["-y", "-i", str(src), "-vn", "-map_metadata", "-1", "-ar", "44100", "-ac", "2"]
        + ["-c:a", "libmp3lame", "-b:a", "192k", str(dst)],
        "mp3 に変換できません",
    )
    return dst


def tags(path: str | Path) -> dict[str, str]:
    """title / artist を取り出す（なければ空）。"""
    try:
        text = run_ffmpeg(["-i", str(path), "-f", "ffmetadata", "-"], "tags").decode("utf-8", "replace")
    except RuntimeError:
        return {}
    out: dict[str, str] = {}
    for line in text.splitlines():
        k, eq, v = line.partition("=")
        if eq and k.lower() in ("title", "artist") and v.strip():
            out.setdefault(k.lower(), v.strip())
    return out
