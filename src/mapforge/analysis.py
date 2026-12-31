"""曲の解析: 打点の強さ、BPM と拍の位置、曲の区切り。"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import fft as sfft
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, uniform_filter1d

from .audio import SR

HOP = 110
FPS = SR / HOP
WIN = 1024
BAND_EDGES = (30, 150, 500, 2500, 10000)  # 低域(キック) / 中低域 / 中域(声・スネア) / 高域(ハット)
N_BANDS = len(BAND_EDGES) - 1
# 人の作った譜面は、検出した打点のピークより約 26ms 早い位置に置かれている（mp3 / ogg とも）。
# scripts/evaluate.py で測った値。解析結果の時刻を全部この分だけ前へずらす
LATENCY_FRAMES = 5


@dataclass
class Features:
    onset: np.ndarray  # (N_BANDS, frames) 帯域ごとの立ち上がり。平均 1 前後
    loud: np.ndarray  # (frames,) 音量 dB
    chroma: np.ndarray  # (12, frames//40) 0.2秒ごとの和音成分
    timbre: np.ndarray  # (16, frames//40)
    duration: float

    @property
    def mix(self) -> np.ndarray:
        return self.onset.mean(0)


def extract(y: np.ndarray) -> Features:
    pad = np.pad(y, WIN // 2)
    n = 1 + (len(pad) - WIN) // HOP
    window = np.hanning(WIN + 1)[:-1].astype(np.float32)
    freqs = np.fft.rfftfreq(WIN, 1 / SR)
    edges = np.geomspace(30, 10000, 41)
    fb = np.zeros((40, len(freqs)), np.float32)
    for i in range(40):
        lo, hi = edges[i], edges[i + 1]
        m = (freqs >= lo) & (freqs < hi)
        if not m.any():
            m[np.argmin(abs(freqs - (lo * hi) ** 0.5))] = True
        fb[i, m] = 1 / m.sum()
    note = np.round(12 * np.log2(np.maximum(freqs, 1) / 440.0)).astype(int) % 12
    cb = np.zeros((12, len(freqs)), np.float32)
    ok = (freqs > 100) & (freqs < 2000)
    cb[note[ok], np.flatnonzero(ok)] = 1

    frames = np.lib.stride_tricks.sliding_window_view(pad, WIN)[::HOP]
    bands, chroma, power = [], [], []
    for s in range(0, n, 4096):
        mag = np.abs(sfft.rfft(frames[s : s + 4096] * window, axis=1))
        bands.append(mag @ fb.T)
        chroma.append(mag @ cb.T)
        power.append((mag**2).mean(1))
    mel = np.concatenate(bands).T
    ref = np.percentile(mel, 95) + 1e-9
    logm = np.log1p(100 * mel / ref)
    # 3フレーム(15ms)前の近傍最大値との差。ビブラートを打点と間違えにくい
    prev = maximum_filter1d(logm, 3, axis=0)
    flux = np.zeros_like(logm)
    flux[:, 3:] = np.maximum(0, logm[:, 3:] - prev[:, :-3])
    centers = np.sqrt(edges[:-1] * edges[1:])
    onset = np.stack(
        [flux[(centers >= a) & (centers < b)].mean(0) for a, b in zip(BAND_EDGES, BAND_EDGES[1:])]
    )
    onset /= onset.mean(1, keepdims=True) + 1e-6
    onset = np.pad(onset[:, LATENCY_FRAMES:], ((0, 0), (0, LATENCY_FRAMES)))

    k = 40
    m = n // k
    ch = np.concatenate(chroma)[: m * k].reshape(m, k, 12).mean(1).T
    tb = logm[:, : m * k].reshape(40, m, k).mean(2)
    tb = tb.reshape(20, 2, m).mean(1)[:16]
    loud = 10 * np.log10(uniform_filter1d(np.concatenate(power), 20) + 1e-10)
    return Features(onset, loud.astype(np.float32), ch, tb, len(y) / SR)


# ---- テンポ -------------------------------------------------------------------


@dataclass
class Segment:
    """time から先は beat_length 秒ごとに拍が来る。time は小節の頭。"""

    time: float
    beat_length: float

    @property
    def bpm(self) -> float:
        return 60 / self.beat_length


@dataclass
class Tempo:
    segments: list[Segment]
    steady: float = 1.0  # 1 に近いほどテンポが一定
    meter: int = 4
    notes: list[str] = field(default_factory=list)

    @property
    def bpm(self) -> float:
        return self.segments[0].bpm

    def beats(self, end: float) -> np.ndarray:
        out = []
        for i, s in enumerate(self.segments):
            stop = self.segments[i + 1].time - s.beat_length * 0.3 if i + 1 < len(self.segments) else end
            start = s.time
            if i == 0:
                start -= np.floor(start / s.beat_length) * s.beat_length
            out.append(np.arange(start, stop, s.beat_length))
        return np.concatenate(out)


def _detrend(o: np.ndarray) -> np.ndarray:
    o = np.minimum(o, np.percentile(o, 99.5))
    o = o - uniform_filter1d(o, int(FPS * 1.5))
    return o / (np.sqrt(np.maximum(0, uniform_filter1d(o * o, int(FPS * 8)))) + 0.2 * o.std() + 1e-9)


HARM = np.array([1.0, 1.0, 0.35, 0.9])  # 1拍, 1/2, 1/3, 1/4


def _local_score(env: np.ndarray, bpms: np.ndarray, win_s: float = 12.0, hop_s: float = 2.0) -> np.ndarray:
    """窓ごとの BPM らしさ (windows, len(bpms))。"""
    w, h = int(win_s * FPS), int(hop_s * FPS)
    if len(env) < w:
        env = np.pad(env, (0, w - len(env)))
    fr = np.lib.stride_tricks.sliding_window_view(env, w)[::h] * np.hanning(w)
    nfft = 2**15
    F = np.abs(sfft.rfft(fr, nfft, axis=1))
    F /= np.linalg.norm(fr, axis=1, keepdims=True) + 1e-9
    out = np.zeros((len(F), len(bpms)))
    for k, wt in enumerate(HARM, 1):
        pos = bpms / 60 * k * nfft / FPS
        i = pos.astype(int)
        a = pos - i
        out += wt * (F[:, i] * (1 - a) + F[:, i + 1] * a)
    return out


def _prior(bpm: np.ndarray) -> np.ndarray:
    """譜面で使われる BPM は 170 前後に集まる。"""
    return np.exp(-0.5 * (np.log2(bpm / 165) / 0.62) ** 2)


def _dft(env: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    t = np.arange(len(env)) / FPS
    return np.exp(-2j * np.pi * np.outer(freqs, t)) @ env


def _comb(env: np.ndarray, bpm: float) -> float:
    return float((HARM * np.abs(_dft(env, bpm / 60 * np.arange(1, 5)))).sum())


def _refine(env: np.ndarray, bpm: float, span: float) -> float:
    """曲全体で位相が揃う BPM を探す。"""
    n = 2 ** int(np.ceil(np.log2(len(env) * 8)))
    F = np.abs(sfft.rfft(env, n))
    grid = np.arange(bpm * (1 - span), bpm * (1 + span), 0.002)
    s = np.zeros(len(grid))
    for k, w in enumerate(HARM, 1):
        s += w * np.interp(grid / 60 * k * n / FPS, np.arange(len(F)), F)
    best = float(grid[np.argmax(s)])
    # 打ち込み曲の BPM はたいてい切りのよい値。ほぼ同点ならそちらを取る
    top = _comb(env, best)
    for q, keep in ((1, 0.97), (0.5, 0.985), (0.1, 0.997)):
        r = round(best / q) * q
        if abs(r - best) < 0.12 and _comb(env, r) >= keep * top:
            return float(r)
    return best


def _phase(f: Features, lo: int, hi: int, beat: float) -> tuple[float, float]:
    """[lo, hi) フレームでの拍の位置（秒, 0..beat）と、その鋭さ。"""
    fr = 1 / beat * np.arange(1, 5)
    grid = np.arange(0, beat, 0.001)
    basis = np.exp(2j * np.pi * np.outer(grid, fr))
    t0 = lo / FPS
    shift = np.exp(-2j * np.pi * fr * t0)
    env = _detrend(f.mix)[lo:hi]
    low = _detrend(f.onset[0])[lo:hi]
    # 細かい位置は全帯域の 1/2・1/4 成分、表裏の区別はキックと1拍成分で決める
    full = (basis * (_dft(env, fr) * shift)[None] * np.array([0.7, 1, 0.3, 1])).real.sum(1)
    kick = (basis * (_dft(low, fr) * shift)[None] * np.array([1.6, 0.5, 0, 0.2])).real.sum(1)
    s = full + kick
    i = int(np.argmax(s))
    return float(grid[i]), float(s[i] / (hi - lo))


# 実譜面では、テンポ一定の曲の 97% がこの2つの条件の内側に入る
STEADY_MIN = 0.9
OFF_TEMPO_MAX = 0.15


def estimate_tempo(f: Features, bpm: float | None = None, offset: float | None = None) -> Tempo:
    """bpm / offset(秒) を渡すと、その値を正として残りだけ推定する。"""
    env = _detrend(f.mix)
    end = len(env)
    cands = _candidates(f, env, bpm, offset)
    X = np.array([candidate_features(f, _grid(f, b, p), b) for b, p in cands])
    best, phase = cands[int(np.argmax(X @ TEMPO_W))]
    beat = 60 / best
    steady = steadiness(env, best)
    moving = steady < STEADY_MIN or _off_tempo(env, best) > OFF_TEMPO_MAX
    if bpm is None and offset is None and moving:
        tracked = _track_variable(f, env)
        if tracked is not None:
            return Tempo(tracked, steady)
    if offset is not None:  # 指定された位置を小節の頭とみなす
        return Tempo([Segment(offset, beat)], steady)
    return Tempo([Segment(_downbeat(f, phase, beat, end), beat)], steady)


def steadiness(env: np.ndarray, bpm: float) -> float:
    """12秒窓ごとの拍の位相が、曲を通して揃っている度合い (0..1)。"""
    w = int(12 * FPS)
    z = []
    for s in range(0, max(1, len(env) - w), w // 2):
        x = env[s : s + w]
        t = np.arange(s, s + len(x)) / FPS
        z.append([np.sum(x * np.exp(-2j * np.pi * t * bpm / 60 * k)) for k in (2, 4)])
    z = np.array(z)
    return float((np.abs(z.sum(0)) / (np.abs(z).sum(0) + 1e-9)).max())


def _off_tempo(env: np.ndarray, bpm: float) -> float:
    """別のテンポのほうがよく合う時間の割合。途中で曲の速さが切り替わると大きくなる。"""
    top = _local_score(env, np.geomspace(70, 240, 480), 8.0, 2.0).max(1)
    near = [_local_score(env, np.array([bpm * r]), 8.0, 2.0)[:, 0] for r in (0.5, 1, 2) if 50 < bpm * r < 330]
    return float((np.max(near, 0) < 0.7 * top).mean())


def _grid(f: Features, bpm: float, phase: float) -> np.ndarray:
    return np.arange(phase, f.onset.shape[1] / FPS - 60 / bpm, 60 / bpm)


def _track_variable(f: Features, env: np.ndarray) -> list[Segment] | None:
    """テンポが動く曲: 局所テンポを追い、拍を1つずつ拾ってから区間ごとの直線にまとめる。"""
    grid = np.geomspace(70, 240, 480)
    loc = _local_score(env, grid, 8.0, 1.0)
    loc = loc / (loc.std() + 1e-9) + 2.0 * np.log(_prior(grid) + 1e-3)
    # Viterbi。ゆっくりした変化は安く、飛び移りは一定のコスト
    step = np.arange(-3, 4)
    score, back = loc[0].copy(), []
    for row in loc[1:]:
        near = np.stack([np.roll(score, k) - 0.15 * abs(k) for k in step])
        prev = np.stack([np.roll(np.arange(len(grid)), k) for k in step])
        i = near.argmax(0)
        val, frm = near[i, np.arange(len(grid))], prev[i, np.arange(len(grid))]
        jump = score.max() - 6.0
        frm = np.where(val >= jump, frm, score.argmax())
        score = np.maximum(val, jump) + row
        back.append(frm)
    path = [int(score.argmax())]
    for frm in reversed(back):
        path.append(int(frm[path[-1]]))
    local = grid[path[::-1]]
    centers = np.arange(len(local)) + 4.0
    period = 60 / np.interp(np.arange(len(env)) / FPS, centers, local) * FPS
    beats = _dp_beats(gaussian_filter1d(env, 1.5), period)
    if len(beats) < 16:
        return None
    # 倍・半分・裏拍の取り違えを、一定テンポの曲と同じ判定器で直す
    med = 60 / float(np.median(np.diff(beats)))
    half = (beats[:-1] + beats[1:]) / 2
    options = [(med, beats), (med, half)]
    if med * 2 <= 260:
        options.append((med * 2, np.sort(np.concatenate([beats, half]))))
    if med / 2 >= 70:
        options += [(med / 2, beats[::2]), (med / 2, beats[1::2])]
    X = np.array([candidate_features(f, t, b) for b, t in options])
    beats = options[int(np.argmax(X @ TEMPO_W))][1]
    k = int(np.argmax(bar_candidates(f, beats) @ BAR_W))
    return _piecewise(beats[k:])


def _dp_beats(env: np.ndarray, period: np.ndarray) -> np.ndarray:
    """拍間隔が period に近く、打点の強い所を通る列（Ellis の動的計画法）。"""
    n = len(env)
    cum = env.astype(np.float64).copy()
    back = np.full(n, -1)
    lag = np.arange(1, int(period.max() * 1.6) + 2)
    loglag = np.log(lag)
    for i in range(int(period[0] * 0.6) + 1, n):
        lo, hi = int(period[i] * 0.65), min(i, int(period[i] * 1.5))
        if hi <= lo:
            continue
        c = cum[i - lag[lo - 1 : hi]] - 260 * (loglag[lo - 1 : hi] - np.log(period[i])) ** 2
        j = int(c.argmax())
        cum[i] += c[j]
        back[i] = i - lag[lo - 1 + j]
    tail = max(0, n - int(period[-1] * 1.5))
    i = tail + int(cum[tail:].argmax())
    out = []
    while i >= 0:
        out.append(i)
        i = back[i]
    return np.array(out[::-1]) / FPS


def _piecewise(beats: np.ndarray, penalty: float = 0.0035, min_len: int = 8) -> list[Segment]:
    """拍の列を、できるだけ少ない等間隔の区間に分ける。"""
    n = len(beats)
    x = np.arange(n, dtype=float)
    c = [np.concatenate([[0], np.cumsum(v)]) for v in (x, beats, x * x, x * beats, beats * beats)]

    def fit(a: np.ndarray, b: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        m = b - a
        sx, sy, sxx, sxy, syy = (q[b] - q[a] for q in c)
        vx = sxx - sx * sx / m
        slope = (sxy - sx * sy / m) / vx
        icpt = (sy - slope * sx) / m
        return slope, icpt, np.maximum(0, syy - sy * sy / m - slope * slope * vx)

    cost, prev = np.full(n + 1, np.inf), np.zeros(n + 1, int)
    cost[0] = 0
    for b in range(min_len, n + 1):
        a = np.arange(0, b - min_len + 1)
        total = cost[a] + fit(a, b)[2] + penalty
        k = int(total.argmin())
        cost[b], prev[b] = total[k], k
    cuts, b = [], n
    while b > 0:
        cuts.append((prev[b], b))
        b = prev[b]
    out = []
    for a, b in reversed(cuts):
        slope, icpt, _ = fit(np.array(a), b)
        out.append(Segment(float(icpt + slope * a), float(slope)))
    return out


def _candidates(
    f: Features, env: np.ndarray, bpm: float | None, offset: float | None
) -> list[tuple[float, float]]:
    """(BPM, 拍の位置) の候補。倍・半分のテンポと裏拍も含める。"""
    if bpm is None:
        grid = np.geomspace(55, 300, 1700)
        total = _local_score(env, grid).mean(0) * _prior(grid) ** 0.5
        base = _refine(env, float(grid[np.argmax(total)]), 0.012)
        bpms = [base * r for r in (0.5, 2 / 3, 0.75, 1, 4 / 3, 1.5, 2) if 70 <= base * r <= 300]
        bpms = [b if b == base else _refine(env, b, 0.001) for b in bpms]
    else:
        bpms = [bpm]
    out = []
    for b in bpms:
        beat = 60 / b
        p = _phase(f, 0, len(env), beat)[0] if offset is None else offset % beat
        out.append((b, p))
        if offset is None:
            out.append((b, (p + beat / 2) % beat))
    return out


def candidate_features(f: Features, times: np.ndarray, bpm: float) -> np.ndarray:
    """1拍を4等分した各位置での帯域ごとの打点の強さと、BPM そのもの。"""
    n = f.onset.shape[1]
    t, gap = times[:-1], np.diff(times)
    env = maximum_filter1d(np.minimum(f.onset, 12), 5, axis=1)
    mean, std = env.mean(1), env.std(1) + 1e-6
    out = []
    for q in range(4):
        i = np.clip(np.round((t + gap * q / 4) * FPS).astype(int), 0, n - 1)
        out.append((env[:, i].mean(1) - mean) / std)
    i1, i2 = (np.clip(np.round((t[k::2]) * FPS).astype(int), 0, n - 1) for k in (0, 1))
    alt = abs(env[:, i1].mean(1) - env[:, i2].mean(1)) / std  # 1拍おきの強弱差（倍テンポの目印）
    u = np.log2(bpm / 165)
    return np.concatenate([*out, alt, [u, u * u, abs(u) ** 3]])


def beat_features(f: Features, times: np.ndarray) -> np.ndarray:
    """各拍の (打点4帯域, 和音の変化, 音色の変化, 音量の変化, 4拍単位の和音の変化)。曲内で標準化する。"""
    n, m = f.onset.shape[1], f.chroma.shape[1]
    idx = np.clip(np.round(times * FPS).astype(int), 0, n - 1)
    on = maximum_filter1d(np.minimum(f.onset, 12), 7, axis=1)[:, idx]
    c = np.clip((times * FPS / 40).astype(int), 0, m - 1)

    def change(x: np.ndarray, w: int) -> np.ndarray:
        x = x / (np.linalg.norm(x, axis=0, keepdims=True) + 1e-9)
        cs = np.concatenate([np.zeros((len(x), 1)), np.cumsum(x, 1)], 1)
        lo, hi = np.clip(c - w, 0, m), np.clip(c + 1 + w, 0, m)
        mid = np.clip(c + 1, 0, m)
        before = (cs[:, mid] - cs[:, lo]) / np.maximum(1, mid - lo)
        after = (cs[:, hi] - cs[:, mid]) / np.maximum(1, hi - mid)
        cos = (before * after).sum(0) / (
            np.linalg.norm(before, axis=0) * np.linalg.norm(after, axis=0) + 1e-9
        )
        return 1 - cos

    k = int(FPS * 0.35)
    loud = f.loud[np.clip(idx + k, 0, n - 1)] - f.loud[np.clip(idx - k, 0, n - 1)]
    X = np.stack([*on, change(f.chroma, 3), change(f.timbre, 3), loud, change(f.chroma, 9)])
    return (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-6)


def bar_candidates(f: Features, times: np.ndarray, meter: int = 4) -> np.ndarray:
    X = beat_features(f, times)
    return np.stack([X[:, k::meter].mean(1) for k in range(meter)])


def _downbeat(f: Features, phase: float, beat: float, end: int, meter: int = 4) -> float:
    """小節の頭になる最初の拍。"""
    times = np.arange(phase, end / FPS - 0.1, beat)
    if len(times) < meter * 2:
        return phase
    return float(phase + beat * int(np.argmax(bar_candidates(f, times, meter) @ BAR_W)))


# 実譜面から学習した重み（scripts/train_tempo.py）
TEMPO_W = np.array(
    [0.899, 1.355, 1.623, 1.31, -0.063, -0.742, -0.747, -0.755, 0.163, 0.369, -0.113, 0.712]
    + [-0.204, 0.146, 0.354, 0.224, 0.251, 0.27, 0.121, 0.163, 0.773, -1.142, -0.877]
)
BAR_W = np.array([2.013, -0.065, 0.369, -0.961, 2.111, 1.075, 0.901, 0.291])
