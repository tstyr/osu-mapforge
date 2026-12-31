"""ノーツの位置とスライダーの形。"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .osufile import HEIGHT, WIDTH, HitObject, curve_path
from .style import CURVES, LEVELS, Style, note_code

MARGIN = 20
CX, CY = WIDTH / 2, HEIGHT / 2
# ルール配置で試す向きのずれと距離の倍率の全組み合わせ
_DEV = np.concatenate([[0], np.linspace(0.2, math.pi, 12), -np.linspace(0.2, math.pi, 12)])
DEVS, SCALES = np.tile(_DEV, 3), np.repeat([1.0, 0.75, 0.5], len(_DEV))


@dataclass
class Note:
    time: float  # ms
    kind: str  # circle / slider
    gap: float  # 前のノーツの終わりからの拍数
    beat: float  # ms
    duration: float = 0.0  # 拍（折り返し込み）
    slides: int = 1
    px: float = 0.0  # スライダー片道の長さ
    new_combo: bool = False
    energy: float = 1.0  # 盛り上がり (0.8..1.2)
    sounds: list[int] = field(default_factory=list)

    @property
    def code(self) -> int:
        return note_code(self.gap, int(self.kind == "slider"), self.duration, self.slides)


class Placer:
    """1つの譜面を先頭から順に置いていく。style があれば手本を優先し、無い所はルールで置く。"""

    def __init__(
        self, notes: list[Note], stars: float, cs: float, spread: float, rng: np.random.Generator,
        style: Style | None = None,
    ):  # fmt: skip
        self.notes, self.stars, self.spread, self.rng, self.style = notes, stars, spread, rng, style
        self.radius = 54.4 - 4.48 * cs
        self.out: list[HitObject] = []
        self.pos = np.array([CX + rng.uniform(-90, 90), CY + rng.uniform(-60, 60)])
        self.heading = rng.uniform(-math.pi, math.pi)
        self.recent: list[tuple[float, float, float]] = []  # (時刻, x, y)
        self.from_style = 0
        self.used: list[int] = []
        self.turn, self.sign = 0.6, 1

    def run(self) -> list[HitObject]:
        i = 0
        while i < len(self.notes):
            n = self._borrow(i) if self.style is not None else 0
            if n == 0:
                self._by_rule(self.notes[i])
                n = 1
            i += n
        return self.out

    # ---- 共通 -------------------------------------------------------------
    def _commit(self, n: Note, x: float, y: float, curve: str = "", ctrl: list | None = None) -> bool:
        o = HitObject(round(n.time), round(x), round(y), n.kind, n.new_combo)
        o.hitsound = n.sounds[0] if n.sounds else 0
        end = np.array([o.x, o.y], float)
        before = self.pos
        if n.kind == "slider":
            o.end_time = round(n.time + n.duration * n.beat)
            o.curve, o.slides, o.length = curve, n.slides, n.px
            o.points = [(round(a), round(b)) for a, b in ctrl]
            o.edge_sounds = list(n.sounds)
            path = curve_path(o, 6)
            if not _inside(np.array(path), 0) or (o.points and all(p == (o.x, o.y) for p in o.points)):
                return False
            if n.slides % 2:
                end = np.array(path[-1])
            tail = np.array(path[-1]) - np.array(path[max(0, len(path) - 4)])
            if n.slides % 2 == 0:
                tail = np.array(path[0]) - np.array(path[min(3, len(path) - 1)])
            if np.hypot(*tail) > 0.5:
                self.heading = math.atan2(tail[1], tail[0])
        elif not _inside(end[None], 0):
            return False
        else:
            d = end - before
            if np.hypot(*d) > 4:
                self.heading = math.atan2(d[1], d[0])
        self.out.append(o)
        self.pos = end
        self.recent = [*self.recent[-7:], (n.time, float(o.x), float(o.y))]
        if n.kind == "slider" and n.slides % 2:
            self.recent.append((o.end_time, float(end[0]), float(end[1])))
        return True

    # ---- 手本から ---------------------------------------------------------
    def _borrow(self, i: int) -> int:
        st = self.style
        codes = np.array([n.code for n in self.notes[i : i + LEVELS[0]]])
        for lv in LEVELS:
            if lv > len(codes):
                continue
            at = st.find(codes[:lv])
            if len(at) == 0:
                continue
            note = self.notes[i]
            cost = 1.1 * np.abs(st.stars[at] - self.stars) + 2.5 * np.abs(np.log(st.beat[at] / note.beat))
            cost = cost + self.rng.random(len(at)) * 0.8
            if self.used:
                cost = cost + 1.5 * np.isin(at, self.used[-40:])
            keep = np.argsort(cost)[:40]
            keep = keep[cost[keep] < 2.6 + 0.4 * (lv <= 2)]
            if len(keep) == 0:
                continue
            got = self._fit(i, lv, at[keep], cost[keep])
            if got:
                return got
        return 0

    def _fit(self, i: int, lv: int, at: np.ndarray, base: np.ndarray) -> int:
        """候補 × 回転 × 反転 を一度に試し、画面に収まり、つながりの良いものを置く。"""
        st, notes = self.style, self.notes[i : i + lv]
        idx = at[:, None] + np.arange(lv)
        px = np.array([n.px for n in notes])
        energy = np.array([n.energy for n in notes])
        move = st.move[idx] * (self.spread * energy)[None, :, None]
        ratio = np.where(st.length[idx] > 0, px / np.maximum(st.length[idx], 1), 0)
        worst = np.abs(np.log(np.where(ratio > 0, ratio, 1))).max(1)
        ok = worst < 0.75
        if not ok.any():
            return 0
        idx, move, ratio, base, worst = idx[ok], move[ok], ratio[ok], base[ok], worst[ok]
        span = st.span[idx] * ratio[..., None]
        mids = st.mids[idx] * ratio[..., None, None]
        odd = (st.slides[idx] % 2 == 1)[..., None]
        step = move + np.concatenate([np.zeros_like(span[:, :1]), (span * odd)[:, :-1]], 1)
        start = np.cumsum(step, 1)  # 直前の終点から見た各ノーツの始点
        pts = np.concatenate([start[:, :, None], start[:, :, None] + mids, (start + span)[:, :, None]], 2)
        flat = pts.reshape(len(idx), -1, 2)

        jitter = np.concatenate([[0.0], self.rng.uniform(-math.pi, math.pi, 11)])
        best = None
        for mirror in (1, -1):
            src = st.heading[idx[:, 0]] * mirror
            ang = (self.heading - src)[:, None] + jitter[None]
            c, s = np.cos(ang), np.sin(ang)
            fx, fy = flat[..., 0], flat[..., 1] * mirror
            x = self.pos[0] + c[..., None] * fx[:, None] - s[..., None] * fy[:, None]
            y = self.pos[1] + s[..., None] * fx[:, None] + c[..., None] * fy[:, None]
            over = np.maximum(0, np.maximum(MARGIN - x, x - (WIDTH - MARGIN)))
            over = np.maximum(over, np.maximum(0, np.maximum(MARGIN - y, y - (HEIGHT - MARGIN))))
            off = np.hypot((x - CX) / CX, (y - CY) / CY).mean(-1)
            turn = np.abs((jitter + math.pi) % math.tau - math.pi)
            total = base[:, None] + 0.35 * turn[None] + 0.6 * off + 1.2 * worst[:, None]
            total = total + np.where(over.max(-1) > 0, 50, 0)
            total += self._crowding(
                notes, x.reshape(*x.shape[:2], lv, 5), y.reshape(*y.shape[:2], lv, 5), start
            )
            k = np.unravel_index(int(total.argmin()), total.shape)
            if best is None or total[k] < best[0]:
                best = (float(total[k]), k[0], float(ang[k]), mirror)
        if best is None or best[0] > 6:
            return 0
        _, r, ang, mirror = best
        c, s = math.cos(ang), math.sin(ang)
        rot = np.array([[c, -s * mirror], [s, c * mirror]])
        done = 0
        for k in range(lv):
            j = idx[r, k]
            p = self.pos + rot @ move[r, k]  # 直前の実際の終点からつなぎ、丸め誤差をためない
            ctrl, curve = None, ""
            if notes[k].kind == "slider":
                rel = st.ctrl[st.ctrl_at[j] : st.ctrl_at[j + 1]] * ratio[r, k]
                ctrl, curve = p + rel @ rot.T, CURVES[st.curve[j]]
            if not self._commit(notes[k], *p, curve, ctrl):
                break
            done += 1
        self.from_style += done
        self.used += list(idx[r, :done])
        return done

    def _crowding(self, notes: list[Note], x: np.ndarray, y: np.ndarray, start: np.ndarray) -> np.ndarray:
        """まだ画面に残っているノーツと中途半端に重なる位置を避ける（完全な重なりは普通の技法）。"""
        cost = np.zeros(x.shape[:2])
        for t, a, b in self.recent[-6:-1]:
            for k, n in enumerate(notes[:3]):
                if n.time - t < 900:
                    d = np.hypot(x[:, :, k, 0] - a, y[:, :, k, 0] - b)
                    cost += np.where((d > 8) & (d < self.radius * 1.5), 0.5, 0)
        return cost

    # ---- ルール ------------------------------------------------------------
    def distance(self, n: Note) -> float:
        """間隔(拍)と★から、次のノーツまでの距離を決める。値は実譜面の中央値。"""
        s = self.stars
        d1 = np.interp(s, [1.2, 2.2, 2.8, 3.6, 8], [80, 100, 125, 160, 150])
        d2 = np.interp(s, [1.2, 2.2, 2.8, 3.6, 4.4, 5, 6.5, 8], [50, 54, 74, 91, 128, 157, 170, 180])
        d4 = np.interp(s, [2.2, 3.6, 5, 6.5, 8], [30, 18, 30, 47, 57])
        base = float(np.interp(n.gap, [0.25, 0.5, 1, 2], [d4, d2, d1, d1 * 1.1]))
        return base * self.spread * n.energy

    def _by_rule(self, n: Note) -> None:
        rng = self.rng
        if n.new_combo or rng.random() < 0.08:
            # まとまりごとに、流す・三角・四角・星・往復 のどれかを続ける
            self.turn = float(
                rng.choice([0.45, 0.7, math.pi / 2, 2.09, 2.51, 2.95], p=[0.25, 0.2, 0.2, 0.15, 0.12, 0.08])
            )
            self.sign = int(rng.choice([-1, 1]))
            if self.stars < 2.8:
                self.turn = min(self.turn, 1.2)
        turn = 0.18 if n.gap <= 0.3 else self.turn
        d = self.distance(n)
        stream = n.gap <= 0.3
        h = self.heading + self.sign * turn + DEVS
        p = self.pos + (d * SCALES)[:, None] * np.column_stack([np.cos(h), np.sin(h)])
        cost = np.abs(DEVS) * (1.6 if stream else 0.8) + (1 - SCALES) * 2 + rng.random(len(DEVS)) * 0.25
        cost += 0.9 * np.hypot((p[:, 0] - CX) / CX, (p[:, 1] - CY) / CY)
        out = (p < MARGIN).any(1) | (p[:, 0] > WIDTH - MARGIN) | (p[:, 1] > HEIGHT - MARGIN)
        cost += np.where(out, 100, 0)
        for t, a, b in self.recent[-6:-1]:
            if n.time - t < 1100:
                q = np.hypot(p[:, 0] - a, p[:, 1] - b)
                cost += np.where((q > 8) & (q < self.radius * 2), 1.2, 0)
        order = np.argsort(cost)
        k = order[0]
        if n.kind == "slider":  # 伸ばせる場所を優先
            k = next((j for j in order[:12] if cost[j] < 100 and self._shape(p[j], h[j], n, probe=True)), k)
        p, h = (p[k], h[k]) if cost[k] < 100 else (np.array([CX, CY]), self.heading)
        if n.kind == "circle":
            self._commit(n, *p)
            return
        shape = self._shape(p, h, n)
        if shape and self._commit(n, *p, *shape):
            return
        # どこにも伸ばせないときは、広い側へまっすぐ
        for a in np.linspace(0, math.tau, 24, endpoint=False):
            for q in (p, np.array([CX - math.cos(a) * n.px / 2, CY - math.sin(a) * n.px / 2])):
                e = q + (n.px + 1) * np.array([math.cos(a), math.sin(a)])
                if _inside(np.array([q, e]), 4) and self._commit(n, *q, "L", [e]):
                    return
        raise ValueError(f"スライダーが長すぎて置けません ({n.px:.0f}px)")

    def _shape(self, p: np.ndarray, h: float, n: Note, probe: bool = False):
        """長さ n.px の直線・弧。曲がり方を変えて画面に収まるものを選ぶ。"""
        bends = [0.0, 0.5, -0.5, 1.1, -1.1, 1.8, -1.8] if n.px > 60 else [0.0, 0.3, -0.3]
        order = bends if probe else list(self.rng.permutation(bends))
        for turn in (0.0, 0.5, -0.5, 1.1, -1.1, 1.8, -1.8, 2.6, -2.6):
            for bend in order:
                a0 = h + turn
                q = np.linspace(0, 1.03, 9)
                if abs(bend) < 1e-6:
                    pts = p + np.outer(q * n.px, [math.cos(a0), math.sin(a0)])
                else:
                    r = n.px / bend
                    ang = a0 + bend * q
                    pts = p + r * np.column_stack([np.sin(ang) - math.sin(a0), math.cos(a0) - np.cos(ang)])
                if _inside(pts, 8):
                    if probe:
                        return True
                    return ("L", [pts[-1]]) if abs(bend) < 1e-6 else ("P", [pts[4], pts[-1]])
        return None


def _inside(p: np.ndarray, m: float) -> bool:
    return bool(
        (p[:, 0] >= m).all() and (p[:, 0] <= WIDTH - m).all()
        and (p[:, 1] >= m).all() and (p[:, 1] <= HEIGHT - m).all()
    )  # fmt: skip
