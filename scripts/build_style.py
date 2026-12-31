"""参考譜面から標準の手本 (.local/styles/default.style.npz) を作る。"""

from reference import ROOT, maps, tracks

from mapforge.style import build

if __name__ == "__main__":
    s = build((stars, b) for j in tracks() for stars, b in maps(j) if 0.8 < stars < 9)
    s.save(ROOT / "styles" / "default.style.npz")
    print(f"{len(s.slider_ratio)} 譜面 / {len(s)} ノーツ")
