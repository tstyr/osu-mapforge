"""参考譜面の取得。公開データセットの一部だけを .local/ref に落とし、osu!standard の曲を展開する。

譜面と音源は各作者のもので、研究用途に限られる。.local/ は git 管理外なので、そのまま再配布しないこと。
"""

from __future__ import annotations

import json
import tarfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / ".local" / "ref"
URL = "https://huggingface.co/datasets/project-riz/osu-beatmaps/resolve/main/compressed/data-{:06d}.tar"
SHARDS = (29, 44, 59, 72)
SLICE = 240 * 1024 * 1024


def download(n: int) -> Path:
    dst = ROOT / "raw" / f"p{n:06d}.tar"
    if dst.exists() and dst.stat().st_size == SLICE:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(URL.format(n), headers={"Range": f"bytes=0-{SLICE - 1}"})
    with urllib.request.urlopen(req, timeout=60) as r, open(dst, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    return dst


def extract(path: Path) -> int:
    """tar は途中で切れているので、読めた所までを使う。"""
    out = ROOT / "tracks"
    out.mkdir(parents=True, exist_ok=True)
    audio: dict[str, bytes] = {}
    meta: dict[str, dict] = {}
    try:
        with tarfile.open(path, "r|") as t:
            for m in t:
                stem, _, ext = Path(m.name).name.partition(".")
                if not m.isfile() or not stem.isdigit():
                    continue
                blob = t.extractfile(m).read()
                if ext == "json":
                    meta[stem] = json.loads(blob)
                else:
                    audio[stem] = blob
    except tarfile.TarError:
        pass
    count = 0
    for stem in audio.keys() & meta.keys():
        maps = [
            {
                "stars": b["difficultyrating"],
                "date": b["approved_date"],
                "set": b["beatmapset_id"],
                "bpm": b["bpm"],
                "content": b["content"],
            }
            for b in meta[stem]["beatmaps"]
            if b["mode"] == 0 and b["approved"] in (1, 2, 4)
        ]
        if maps:
            (out / f"{stem}.opus").write_bytes(audio[stem])
            (out / f"{stem}.json").write_text(json.dumps(maps), "utf-8")
            count += 1
    return count


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as ex:
        files = list(ex.map(download, SHARDS))
        counts = list(ex.map(extract, files))
    print(f"{sum(counts)} 曲を {ROOT / 'tracks'} に展開しました")
