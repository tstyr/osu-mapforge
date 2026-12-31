"""配布物に入れるライセンス文を集める: uv run scripts/licenses.py 出力先.txt"""

import json
import subprocess
import sys
from pathlib import Path

WANTED = ("LICENSE", "LICENCE", "COPYING", "NOTICE", "COPYRIGHT", "UNLICENSE")

meta = json.loads(
    subprocess.run(
        ["cargo", "metadata", "--format-version", "1", "--filter-platform", "x86_64-pc-windows-msvc"],
        check=True, capture_output=True, encoding="utf-8",
    ).stdout
)  # fmt: skip
nodes = {n["id"]: n for n in meta["resolve"]["nodes"]}
packages = {p["id"]: p for p in meta["packages"]}

# exe に入るもの（ビルドのときだけ使うものと、テスト用は除く）
seen, todo = set(), [meta["resolve"]["root"]]
while todo:
    at = todo.pop()
    if at in seen:
        continue
    seen.add(at)
    todo += [d["pkg"] for d in nodes[at]["deps"] if any(k["kind"] is None for k in d["dep_kinds"])]

texts: dict[str, list[str]] = {}
bare = []
for p in sorted((packages[i] for i in seen if i != meta["resolve"]["root"]), key=lambda p: p["name"]):
    root = Path(p["manifest_path"]).parent
    found = [f for f in sorted(root.rglob("*")) if f.is_file() and f.name.upper().startswith(WANTED)]
    found = [f for f in found if f.suffix.lower() in ("", ".txt", ".md", ".mit", ".apache")]
    if not found:
        bare.append(f"{p['name']} {p['version']}  {p['license']}  {p['repository']}")
    for f in found:
        t = f.read_text("utf-8", "replace").replace("\r\n", "\n").strip()
        where = f.parent.relative_to(root).as_posix()
        texts.setdefault(t, []).append(f"{p['name']} {p['version']}" + ("" if where == "." else f" ({where})"))

line = "=" * 78
out = ["mapforge.exe に含まれるライブラリとライセンス\n"]
out += [f"{line}\n{', '.join(dict.fromkeys(names))}\n{line}\n{t}\n" for t, names in texts.items()]
if bare:
    out.append(f"{line}\nライセンス文が同梱されていないもの（名前、版、ライセンス、入手元）\n{line}\n" + "\n".join(bare) + "\n")
Path(sys.argv[1]).write_text("\n".join(out), "utf-8", newline="\n")
print(f"{len(seen) - 1} 個、文は {len(texts)} 種類、文なし {len(bare)} 個: {bare}")
