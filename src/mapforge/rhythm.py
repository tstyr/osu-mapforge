"""どの瞬間に何を置くか。1拍を4 (または3) 等分した目盛りに、ラベルを1つずつ割り当てる。"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from importlib import resources

import numpy as np
from scipy.ndimage import maximum_filter1d

from .analysis import FPS, Features, Segment, Tempo

NONE, CIRCLE, HEAD, HOLD, REPEAT, TAIL = range(6)
N_LABELS = 6
HISTORY = 16  # 直前のラベル


@dataclass
class Grid:
    times: np.ndarray  # 秒
    pos: np.ndarray  # 小節内の位置 (0 .. 4*div-1)
    beat: np.ndarray  # その場の1拍の長さ(秒)
    div: int
    seg: np.ndarray  # テンポ区間の番号

    def __len__(self) -> int:
        return len(self.times)


def make_grid(tempo: Tempo, start: float, end: float, div: int = 4) -> Grid:
    times, pos, beat, seg = [], [], [], []
    for i, s in enumerate(tempo.segments):
        a = start if i == 0 else s.time - 1e-6
        b = tempo.segments[i + 1].time - s.beat_length / div * 0.5 if i + 1 < len(tempo.segments) else end
        step = s.beat_length / div
        k = np.arange(np.ceil((a - s.time) / step - 1e-6), np.floor((b - s.time) / step + 1e-6) + 1)
        times.append(s.time + k * step)
        pos.append(k.astype(int) % (tempo.meter * div))
        beat.append(np.full(len(k), s.beat_length))
        seg.append(np.full(len(k), i))
    return Grid(*(np.concatenate(v) for v in (times, pos, beat)), div, np.concatenate(seg))


def choose_div(f: Features, tempo: Tempo) -> int:
    """跳ねるリズム(3連)の曲かどうか。1/3 の位置が 1/4・1/2 よりはっきり強いときだけ 3。"""
    env = maximum_filter1d(np.minimum(f.mix, 8), 5)
    beats = tempo.beats(f.duration - 1)

    def level(q: float) -> float:
        b = beats[:-1] + np.diff(beats) * q
        return float(env[np.clip(np.round(b * FPS).astype(int), 0, len(env) - 1)].mean())

    triple = level(2 / 3)
    return 3 if triple > 1.12 * max(level(1 / 2), level(3 / 4)) else 4


# ---- 入力の特徴 ---------------------------------------------------------------


def tick_features(f: Features, g: Grid) -> np.ndarray:
    """(目盛り, 7): 帯域ごとの打点4つ, 周辺平均との差, 音量, 音量の変化。"""
    n = f.onset.shape[1]
    i = np.clip(np.round(g.times * FPS).astype(int), 0, n - 1)
    env = maximum_filter1d(f.onset, 7, axis=1)
    x = np.sqrt(np.clip(env[:, i], 0, 25))
    x /= np.percentile(x, 90, axis=1, keepdims=True) + 1e-6
    mix = x.mean(0)
    k = 16
    local = np.convolve(np.pad(mix, k, mode="edge"), np.ones(2 * k + 1) / (2 * k + 1), "valid")
    top = np.percentile(f.loud, 95)
    loud = np.clip((f.loud[i] - top) / 20, -3, 1)
    later = np.clip((f.loud[np.clip(i + 20, 0, n - 1)] - f.loud[np.clip(i - 6, 0, n - 1)]) / 10, -2, 2)
    return np.column_stack([*x, mix - local, loud, later]).astype(np.float32)


def static_inputs(f: Features, g: Grid, stars: float) -> np.ndarray:
    """直前ラベル以外の、あらかじめ計算できる入力。"""
    x = tick_features(f, g)
    pos = np.zeros((len(x), 16), np.float32)
    pos[np.arange(len(x)), np.round(g.pos * 4 / g.div).astype(int) % 16] = 1
    tick_ms = g.beat / g.div * 1000
    etc = np.column_stack(
        [np.full(len(x), stars / 5), tick_ms / 100, 100 / tick_ms, np.full(len(x), float(g.div == 3))]
    )
    etc = np.concatenate([etc, stars / 5 * pos[:, ::4], (stars / 5) * x[:, 4:5]], 1)
    return np.concatenate([x, pos, etc.astype(np.float32)], 1).astype(np.float32)


# ---- 学習モデル ---------------------------------------------------------------


@lru_cache(1)
def load_model() -> dict[str, np.ndarray] | None:
    p = resources.files("mapforge") / "data" / "rhythm.npz"
    if not p.is_file():
        return None
    with p.open("rb") as fh:
        return {k: v.astype(np.float32) for k, v in np.load(fh).items()}


def _encode(m: dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
    h = np.maximum(0, x @ m["inp.weight"].T + m["inp.bias"])
    for layer, dil in enumerate((1, 2, 4, 8)):
        w = m[f"conv.{layer}.weight"]  # (出力, 入力, 5)
        p = np.pad(h, ((2 * dil, 2 * dil), (0, 0)))
        y = sum(p[k * dil : k * dil + len(h)] @ w[:, :, k].T for k in range(5))
        h = h + np.maximum(0, y + m[f"conv.{layer}.bias"])
    return h


def _log_softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def min_gap_ticks(g: Grid, stars: float) -> int:
    """低い難易度では、ノーツの間隔に下限を設ける。"""
    gap = np.interp(stars, [1.2, 2.0, 2.8, 3.6], [0.5, 0.3, 0.17, 0.0])
    return max(1, int(np.ceil(gap / (float(np.median(g.beat)) / g.div) - 1e-6)))


def pick(score: np.ndarray, want: int, gap: int, block: int = 0) -> np.ndarray:
    """点の高い順に、gap 目盛り以上あけて want 個選ぶ。

    block を渡すと、その長さの区間ごとに平均の4割を先に確保する。静かな所が長く空くのを防ぐため。
    """
    chosen = np.zeros(len(score), bool)

    def take(order: np.ndarray, n: int) -> int:
        got = 0
        for i in order:
            if got >= n or not np.isfinite(score[i]):
                break
            if not chosen[max(0, i - gap + 1) : i + gap].any():
                chosen[i] = True
                got += 1
        return got

    if block:
        usable = np.isfinite(score)
        rate = 0.4 * want / max(1, usable.sum())
        for a in range(0, len(score), block):
            part = np.arange(a, min(a + block, len(score)))
            order = part[np.argsort(-score[part], kind="stable")]
            want -= take(order, round(rate * usable[part].sum()))
    take(np.argsort(-score, kind="stable"), want)
    return chosen


class Listener:
    """学習モデルを1曲・1難易度に当てはめたもの。密度を変えて何度でも引ける。"""

    def __init__(self, f: Features, g: Grid, stars: float):
        m = load_model()
        if m is None:
            raise RuntimeError("リズムモデルがありません（data/rhythm.npz）")
        self.g, self.stars = g, stars
        h = _encode(m, static_inputs(f, g, stars))
        heard = _log_softmax(h @ m["audio.weight"].T + m["audio.bias"])
        self.hit = np.logaddexp(heard[:, CIRCLE], heard[:, HEAD])  # 音だけから見た「叩く」確率(対数)
        wm = m["mix.weight"].T
        ch = h.shape[1]
        self.base = h @ wm[:ch] + m["mix.bias"]
        self.wh = wm[ch:].reshape(HISTORY, N_LABELS, -1)
        self.wo, self.bo = m["out.weight"].T, m["out.bias"]

    def choose(self, count: int, active: np.ndarray | None = None) -> np.ndarray:
        s = self.hit if active is None else np.where(active, self.hit, -np.inf)
        return pick(s, count, min_gap_ticks(self.g, self.stars), 8 * self.g.div)

    def label(
        self, hits: np.ndarray, rng: np.random.Generator, slider_bias: float = 0.0, temperature: float = 0.4,
        active: np.ndarray | None = None,
    ) -> np.ndarray:  # fmt: skip
        """叩く位置を固定したまま、円・スライダー・長さを直前の並びから決める。"""
        n = len(hits)
        bias = rng.gumbel(size=(n, N_LABELS)) * temperature
        bias[:, HEAD] += slider_bias
        out = np.zeros(n, np.int8)
        for i in range(n):
            prev = out[i - 1] if i else NONE
            opened = prev in (HEAD, HOLD, REPEAT)
            # 次の目盛りを叩く / 休むなら、スライダーはここまでに閉じる
            blocked = i + 1 >= n or hits[i + 1] or (active is not None and not active[i + 1])
            if hits[i]:
                ok = (CIRCLE,) if blocked else (CIRCLE, HEAD)
            elif opened:
                ok = (TAIL,) if blocked else (HOLD, REPEAT, TAIL)
            else:
                continue
            if len(ok) == 1:
                out[i] = ok[0]
                continue
            v = self.base[i].copy()
            for k in range(min(HISTORY, i)):
                v += self.wh[k, out[i - 1 - k]]
            s = np.maximum(v, 0) @ self.wo + self.bo + bias[i]
            out[i] = max(ok, key=lambda c: s[c])
        return out


# ---- ルール版 -----------------------------------------------------------------


def target_density(stars: float) -> float:
    """★に対する 1 秒あたりのノーツ数の目安（実譜面の中央値に合わせた式）。"""
    return DENSITY_A + DENSITY_B * stars


DENSITY_A, DENSITY_B = -0.2, 0.786


def by_rules(f: Features, g: Grid, stars: float, count: int, active: np.ndarray | None = None) -> np.ndarray:
    """学習なし。打点の強さと拍の重みだけで選ぶ。"""
    x = tick_features(f, g)
    onset = 0.9 * x[:, 0] + 0.7 * x[:, 1] + 1.0 * x[:, 2] + 0.5 * x[:, 3]
    p4 = np.round((g.pos % g.div) * 4 / g.div).astype(int)
    quarter = float(np.interp(stars, [3, 6], [-0.35, 0.15]))  # 難しいほど 1/4 も使う
    metric = np.array([1.1, quarter, 0.55, quarter])[p4] + 0.3 * (g.pos == 0)
    s = onset + metric + 0.8 * x[:, 5]
    if active is not None:
        s = np.where(active, s, -np.inf)
    chosen = pick(s, count, min_gap_ticks(g, stars), 8 * g.div)
    out = np.where(chosen, CIRCLE, NONE).astype(np.int8)
    # 間が 1/2 拍以上あき、音が伸びている所はスライダーでつなぐ
    idx = np.flatnonzero(chosen)
    k = 0
    while k < len(idx) - 1:
        a, b = idx[k], idx[k + 1]
        span = b - a
        strong = g.pos[a] % g.div == 0 or p4[a] == 2
        if 2 <= span <= g.div * 2 and strong and x[a, 6] > -0.35:
            t = b if g.pos[b] % g.div and span <= g.div else b - max(1, min(span - 1, g.div // 2))
            if t > a:
                out[a], out[a + 1 : t], out[t] = HEAD, HOLD, TAIL
            k += 2 if t == b else 1
        else:
            k += 1
    return out


# ---- 実譜面 → ラベル（学習・評価用） -------------------------------------------


def labels_from_map(bm, div: int | None = None) -> tuple[Grid, np.ndarray, float] | None:
    """譜面を目盛りのラベルに直す。3つ目は目盛りに乗ったノーツの割合。"""
    reds = [p for p in bm.timing if p.uninherited]
    if not reds or len(bm.objects) < 20 or any(p.meter != 4 for p in reds):
        return None
    if not all(150 < p.beat_length < 1500 for p in reds):
        return None
    tempo = Tempo([Segment(p.time / 1000, p.beat_length / 1000) for p in reds])
    lo, hi = bm.objects[0].time / 1000 - 0.5, max(o.end for o in bm.objects) / 1000 + 0.5
    best = None
    for d in (div,) if div else (4, 3):
        try:
            g = make_grid(tempo, lo, hi, d)
        except ValueError:
            return None
        if len(g) < 32 or (np.diff(g.times) <= 0).any():
            return None
        lab = np.zeros(len(g), np.int8)
        hit = 0

        def near(ms: float) -> int:
            t = ms / 1000
            i = int(np.clip(np.searchsorted(g.times, t), 1, len(g) - 1))
            i -= t - g.times[i - 1] < g.times[i] - t
            return i if abs(g.times[i] - t) < 0.012 else -1

        for o in bm.objects:
            i = near(o.time)
            if i < 0 or lab[i] not in (NONE, TAIL):
                continue
            hit += 1
            if o.kind != "slider":
                lab[i] = CIRCLE
                continue
            span = (o.end_time - o.time) / o.slides
            marks = [near(o.time + span * (r + 1)) for r in range(o.slides)]
            if marks[-1] <= i:  # 目盛りより短いスライダーは円として扱う
                lab[i] = CIRCLE
                continue
            lab[i], lab[i + 1 : marks[-1]] = HEAD, HOLD
            for m in marks[:-1]:
                if i < m < marks[-1]:
                    lab[m] = REPEAT
            lab[marks[-1]] = TAIL
        frac = hit / len(bm.objects)
        if best is None or frac > best[2] + 0.03:
            best = (g, lab, frac)
    return best


def is_hit(lab: np.ndarray) -> np.ndarray:
    return (lab == CIRCLE) | (lab == HEAD)
