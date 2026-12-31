"""手元だけに置くもの（AIモデル、手本、作業ファイル）の場所。"""

import os
from pathlib import Path


def home() -> Path:
    if env := os.environ.get("MAPFORGE_HOME"):
        return Path(env)
    return Path(__file__).resolve().parents[2] / ".local"


def styles() -> Path:
    return home() / "styles"


def find_style(name: str = "default") -> Path:
    """名前かパスから手本を探す。"""
    for p in (Path(name), styles() / f"{name}.style.npz"):
        if p.is_file():
            return p
    raise FileNotFoundError(f"手本 '{name}' がありません。README の「手本を作る」を見てください")
