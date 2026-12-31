"""参考譜面から標準の手本 (.local/styles/default.style.npz) を作る。"""

import json
from pathlib import Path

from mapforge.osufile import parse
from mapforge.style import build

ROOT = Path(__file__).resolve().parents[1] / ".local"


def maps():
    for j in sorted((ROOT / "ref" / "tracks").glob("*.json")):
        for m in json.loads(j.read_text("utf-8")):
            if 0.8 < m["stars"] < 9:
                yield m["stars"], parse(m["content"])


if __name__ == "__main__":
    s = build(maps())
    s.save(ROOT / "styles" / "default.style.npz")
    print(f"{len(s.slider_ratio)} 譜面 / {len(s)} ノーツ")
