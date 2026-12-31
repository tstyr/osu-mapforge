import subprocess

import imageio_ffmpeg
import numpy as np
import pytest

SR = 44100


def render(bpm: float, offset: float, seconds: float, triple: bool = False) -> np.ndarray:
    """キック・スネア・ハット・和音の入った合成曲。拍の位置は正確にわかっている。"""
    rng = np.random.default_rng(0)
    y = np.zeros(int(SR * seconds))
    beat = 60 / bpm

    def add(t: float, s: np.ndarray) -> None:
        a = int(t * SR)
        if 0 <= a and a + len(s) < len(y):
            y[a : a + len(s)] += s

    k = np.arange(int(SR * 0.2)) / SR
    kick = np.sin(2 * np.pi * (50 * k + 5 * (1 - np.exp(-k * 40)))) * np.exp(-k * 18)
    snare = rng.normal(0, 1, len(k)) * np.exp(-k * 25) * 0.6
    hat = np.diff(rng.normal(0, 1, len(k) + 1)) * np.exp(-k * 90) * 0.15
    n = 0
    while offset + n * beat < seconds - 1:
        t = offset + n * beat
        add(t, kick if n % 2 == 0 else snare)
        for q in (1 / 3, 2 / 3) if triple else (0.5,):
            add(t + beat * q, hat)
        if n % 4 == 0:
            root = [220, 174.6, 261.6, 196][n // 4 % 4]
            c = np.arange(int(SR * beat * 3.9)) / SR
            loud = 0.2 if (n // 32) % 2 else 0.08
            chord = sum(np.sin(2 * np.pi * root * r * c) for r in (1, 1.26, 1.5))
            add(t, loud * chord * np.minimum(1, (c[-1] - c) / 0.05))
        n += 1
    return (y / abs(y).max() * 0.8 + rng.normal(0, 1e-4, len(y))).astype(np.float32)


@pytest.fixture(scope="session")
def wav(tmp_path_factory):
    d = tmp_path_factory.mktemp("audio")

    def make(name: str = "song", bpm: float = 172, offset: float = 0.4, seconds: float = 60, **kw):
        p = d / f"{name}.wav"
        if not p.exists():
            cmd = [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-v",
                "error",
                "-f",
                "f32le",
                "-ar",
                str(SR),
                "-ac",
                "1",
                "-i",
                "-",
                str(p),
            ]
            subprocess.run(cmd, input=render(bpm, offset, seconds, **kw).tobytes(), check=True)
        return p

    return make


@pytest.fixture(scope="session")
def song(wav):
    from mapforge.generate import analyze

    return analyze(wav())
