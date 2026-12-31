# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2", "torch>=2.6"]
# ///
"""リズムモデルの学習 (PyTorch, GPU)。5曲に1曲は学習に使わず、評価に回す。

.local/rhythm_data.npz（examples/corpus.rs の train-data が書き出す）→ data/rhythm.npz

音を前後 30 目盛りまで見る畳み込み層と、直前の並びを見る層を足し合わせる。半分のバッチでは並びを
隠して学習する。こうしないと、並びの真似だけで正答率が上がり、曲を聞かないモデルになる。
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
HISTORY, N_LABELS, CH = 16, 6, 128
DILATIONS = (1, 2, 4, 8)
STEPS, BATCH, CROP = 3000, 64, 256


class Net(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.inp = nn.Linear(d, CH)
        self.conv = nn.ModuleList(nn.Conv1d(CH, CH, 5, padding=2 * k, dilation=k) for k in DILATIONS)
        self.audio = nn.Linear(CH, N_LABELS)  # 音だけの予測
        self.mix = nn.Linear(CH + HISTORY * N_LABELS, 192)
        self.out = nn.Linear(192, N_LABELS)
        self.drop = nn.Dropout(0.15)

    def encode(self, x):
        h = torch.relu(self.inp(x))
        for c in self.conv:
            h = h + self.drop(torch.relu(c(h.transpose(1, 2)).transpose(1, 2)))
        return h

    def forward(self, x, hist):
        h = self.encode(x)
        return self.audio(h), self.out(self.drop(torch.relu(self.mix(torch.cat([h, hist], -1)))))


def history(y: torch.Tensor) -> torch.Tensor:
    """(B, T) → (B, T, HISTORY*N_LABELS)。k 番目は k+1 個前のラベル。"""
    one = F.one_hot(y, N_LABELS).float()
    pad = F.pad(one, (0, 0, HISTORY, 0))
    return torch.cat([pad[:, HISTORY - 1 - k : HISTORY - 1 - k + y.shape[1]] for k in range(HISTORY)], -1)


if __name__ == "__main__":
    z = np.load(ROOT / ".local" / "rhythm_data.npz")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    X = torch.from_numpy(z["X"]).to(dev)
    Y = torch.from_numpy(z["Y"].astype(np.int64)).to(dev)
    mid = z["map"]
    first = np.flatnonzero(np.r_[True, mid[1:] != mid[:-1]])
    last = np.r_[first[1:], len(mid)]
    held = z["song"][first] % 5 == 0
    starts = [
        torch.arange(a, b - CROP, device=dev) for a, b, h in zip(first, last, held) if not h and b - a > CROP
    ]
    starts = torch.cat(starts)
    net = Net(X.shape[1]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.03)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2.5e-3, total_steps=STEPS)
    offs = torch.arange(CROP, device=dev)

    def evaluate() -> str:
        net.eval()
        la = lm = n = 0.0
        f1 = []
        with torch.no_grad():
            for a, b, h in zip(first, last, held):
                if not h:
                    continue
                x, y = X[a:b].float()[None], Y[a:b][None]
                pa, pm = net(x, history(y))
                la += F.cross_entropy(pa[0], y[0], reduction="sum").item()
                lm += F.cross_entropy(pm[0], y[0], reduction="sum").item()
                n += b - a
                t = (y[0] == 1) | (y[0] == 2)
                p = pa[0].softmax(-1)
                k = (p[:, 1] + p[:, 2]).topk(int(t.sum())).indices
                f1.append(t[k].float().mean().item())
        net.train()
        return f"held-out 音のみ {la / n:.3f} / 並び込み {lm / n:.3f} / 音のみF1 {np.mean(f1):.3f}"

    t0 = time.time()
    for k in range(STEPS):
        i = starts[torch.randint(len(starts), (BATCH,), device=dev)][:, None] + offs
        x, y = X[i].float(), Y[i]
        h = history(y)
        B = len(i)
        h = h * (torch.rand(B, 1, 1, device=dev) > 0.5) * (torch.rand(B, CROP, 1, device=dev) > 0.1)
        x = x + 0.05 * torch.randn_like(x)
        pa, pm = net(x, h)
        loss = F.cross_entropy(pa.transpose(1, 2), y) + F.cross_entropy(pm.transpose(1, 2), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if (k + 1) % 1500 == 0:
            print(k + 1, f"train {loss.item() / 2:.3f}", evaluate(), f"{time.time() - t0:.0f}s", flush=True)
    out = {k: v.detach().cpu().numpy().astype(np.float16) for k, v in net.state_dict().items()}
    np.savez_compressed(ROOT / "data" / "rhythm.npz", **out)
