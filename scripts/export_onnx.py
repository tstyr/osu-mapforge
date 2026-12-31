"""Mapperatorinator V32 (osu!standard) の重みを、DirectML/CPU で動く ONNX に書き出す。

PyTorch は使わず、safetensors の重みから計算グラフを直接組み立てる。
  encoder.onnx: メルスペクトログラム -> 各層の cross attention 用 K/V（1区間に1回）
  decoder.onnx: トークン列 + K/V キャッシュ -> 最後の位置のロジット
重みそのもの (.bin) は配らず、どの重みをどこへ置くかの表 (weights.json) だけを書き出す。
利用者の手元では、この表に従って Rust 側 (src/ai/setup.rs) が .bin を組み立てる。

使い方: python scripts/export_onnx.py <gamemode=0 のフォルダ> <出力先> [--fp32]
        出力のうち *.onnx と weights.json を assets/ai/ に置く
必要なもの: pip install onnx safetensors numpy
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper as nh
from safetensors.numpy import load_file

HEADS, DIM, LAYERS, SRC, TGT = 12, 768, 12, 1024, 2560
HEAD = DIM // HEADS
MS = "com.microsoft"
EPS = float(np.finfo(np.float32).eps)


class Graph:
    def __init__(self, fp16: bool):
        self.nodes: list[onnx.NodeProto] = []
        self.inits: dict[str, onnx.TensorProto] = {}
        self.np, self.t = (np.float16, T.FLOAT16) if fp16 else (np.float32, T.FLOAT)
        self.n = 0

    def const(self, name: str, a: np.ndarray, raw: bool = False) -> str:
        if name not in self.inits:
            a = np.ascontiguousarray(a if raw else a.astype(self.np))
            self.inits[name] = nh.from_array(a, name)
        return name

    def op(self, kind: str, *inputs: str, out: list[str] | str | None = None, domain: str = "", **attrs):
        self.n += 1
        name = f"{kind}_{self.n}"
        outs = [out] if isinstance(out, str) else out or [name + "_out"]
        self.nodes.append(h.make_node(kind, list(inputs), outs, name, domain=domain, **attrs))
        return outs[0] if len(outs) == 1 else outs

    def cast(self, x: str, to: int) -> str:
        return self.op("Cast", x, to=to)

    def norm(self, x: str, name: str, w: np.ndarray) -> str:
        """RMSNorm。fp16 では2乗があふれるので、ここだけ fp32 で計算する。"""
        s = self.const(name, w.astype(np.float32), raw=True)
        y = self.op("SimplifiedLayerNormalization", self.cast(x, T.FLOAT), s, axis=-1, epsilon=EPS)
        return self.cast(y, self.t)

    def linear(self, x: str, name: str, w: np.ndarray, b: np.ndarray | None) -> str:
        y = self.op("MatMul", x, self.const(name + ".w", w.T))
        return y if b is None else self.op("Add", y, self.const(name + ".b", b))

    def rope(self, x: str, pos: str) -> str:
        f = 1.0 / 10000.0 ** (np.arange(0, HEAD, 2, dtype=np.float64) / HEAD)
        a = np.arange(TGT)[:, None] * f[None]
        cos, sin = self.const("rope.cos", np.cos(a)), self.const("rope.sin", np.sin(a))
        return self.op("RotaryEmbedding", x, pos, cos, sin, domain=MS)

    def save(self, path: Path, inputs: list, outputs: list) -> None:
        g = h.make_graph(self.nodes, path.stem, inputs, outputs, list(self.inits.values()))
        m = h.make_model(g, opset_imports=[h.make_opsetid("", 17), h.make_opsetid(MS, 1)], ir_version=8)
        data = path.with_suffix(".bin")
        data.unlink(missing_ok=True)
        onnx.save_model(m, str(path), save_as_external_data=True, location=data.name, size_threshold=1024)


def split3(w: np.ndarray, b: np.ndarray, n: int) -> list[tuple[np.ndarray, np.ndarray]]:
    return list(zip(np.split(w, n), np.split(b, n)))


def mlp(g: Graph, x: str, p: str, w: dict) -> str:
    y = g.norm(x, p + "final_layer_norm", w[p + "final_layer_norm.weight"])
    y = g.linear(y, p + "fc1", w[p + "fc1.weight"], w[p + "fc1.bias"])
    y = g.op("Gelu", y, domain=MS)
    y = g.linear(y, p + "fc2", w[p + "fc2.weight"], w[p + "fc2.bias"])
    return g.op("Add", x, y)


def qkv(g: Graph, x: str, p: str, w: dict) -> list[str]:
    parts = split3(w[p + "self_attn.Wqkv.weight"], w[p + "self_attn.Wqkv.bias"], 3)
    return [g.linear(x, p + "self_attn." + n, a, b) for n, (a, b) in zip("qkv", parts)]


def encoder(w: dict, fp16: bool, path: Path) -> None:
    g = Graph(fp16)
    e = "transformer.model.encoder."
    x = g.cast("mel", g.t)
    for i, stride in ((1, 1), (2, 2)):
        c = f"{e}conv{i}"
        x = g.op("Conv", x, g.const(c + ".w", w[c + ".weight"]), g.const(c + ".b", w[c + ".bias"]),
                 kernel_shape=[3], pads=[1, 1], strides=[stride])  # fmt: skip
        x = g.op("Gelu", x, domain=MS)
    x = g.op("Transpose", x, perm=[0, 2, 1])
    pos = g.const("pos", np.arange(SRC, dtype=np.int64)[None], raw=True)
    for i in range(LAYERS):
        p = f"{e}layers.{i}."
        y = g.norm(x, p + "self_attn_layer_norm", w[p + "self_attn_layer_norm.weight"])
        q, k, v = qkv(g, y, p, w)
        y = g.op("MultiHeadAttention", g.rope(q, pos), g.rope(k, pos), v, domain=MS, num_heads=HEADS)
        y = g.linear(y, p + "self_attn.o", w[p + "self_attn.Wo.weight"], w[p + "self_attn.Wo.bias"])
        x = mlp(g, g.op("Add", x, y), p, w)
    x = g.norm(x, e + "layer_norm", w[e + "layer_norm.weight"])
    outs = []
    for i in range(LAYERS):
        p = f"transformer.model.decoder.layers.{i}.cross_attn."
        for n, (a, b) in zip("kv", split3(w[p + "Wkv.weight"], w[p + "Wkv.bias"], 2)):
            g.op("Identity", g.linear(x, p + n, a, b), out=f"cross_{n}{i}")
            outs.append(h.make_tensor_value_info(f"cross_{n}{i}", g.t, [1, SRC, DIM]))
    g.save(path, [h.make_tensor_value_info("mel", T.FLOAT, [1, 128, SRC * 2])], outs)


def decoder(w: dict, fp16: bool, path: Path) -> None:
    g = Graph(fp16)
    d = "transformer.model.decoder."
    vi = h.make_tensor_value_info
    inputs = [
        vi("ids", T.INT64, [1, "seq"]), vi("pos", T.INT64, [1, "seq"]), vi("last", T.INT64, [1]),
        vi("past_len", T.INT32, [1]), vi("total_len", T.INT32, [1]),
    ]  # fmt: skip
    outputs = [vi("logits", T.FLOAT, [1, 1, w["transformer.proj_out.weight"].shape[0]])]
    x = g.op("Gather", g.const("embed", w["decoder_embedder.weight"]), "ids", axis=0)
    for i in range(LAYERS):
        p = f"{d}layers.{i}."
        y = g.norm(x, p + "self_attn_layer_norm", w[p + "self_attn_layer_norm.weight"])
        q, k, v = qkv(g, y, p, w)
        y = g.op(
            "GroupQueryAttention", g.rope(q, "pos"), g.rope(k, "pos"), v, f"past_k{i}", f"past_v{i}",
            "past_len", "total_len", domain=MS, num_heads=HEADS, kv_num_heads=HEADS,
            out=[f"gqa{i}", f"present_k{i}", f"present_v{i}"],
        )[0]  # fmt: skip
        for n in "kv":
            inputs.append(vi(f"past_{n}{i}", g.t, [1, HEADS, "cache", HEAD]))
            outputs.append(vi(f"present_{n}{i}", g.t, [1, HEADS, "cache", HEAD]))
        y = g.linear(y, p + "self_attn.o", w[p + "self_attn.Wo.weight"], w[p + "self_attn.Wo.bias"])
        x = g.op("Add", x, y)
        y = g.norm(x, p + "cross_attn_layer_norm", w[p + "cross_attn_layer_norm.weight"])
        y = g.linear(y, p + "cross_attn.q", w[p + "cross_attn.Wq.weight"], w[p + "cross_attn.Wq.bias"])
        for n in "kv":
            inputs.append(vi(f"cross_{n}{i}", g.t, [1, SRC, DIM]))
        y = g.op("MultiHeadAttention", y, f"cross_k{i}", f"cross_v{i}", domain=MS, num_heads=HEADS)
        y = g.linear(y, p + "cross_attn.o", w[p + "cross_attn.Wo.weight"], w[p + "cross_attn.Wo.bias"])
        x = mlp(g, g.op("Add", x, y), p, w)
    x = g.op("Gather", x, "last", axis=1)
    x = g.norm(x, d + "layer_norm", w[d + "layer_norm.weight"])
    y = g.linear(x, "proj", w["transformer.proj_out.weight"], None)
    g.op("Cast", y, to=T.FLOAT, out="logits")
    g.save(path, inputs, outputs)


def recipe(w: dict, out: Path) -> dict:
    """できた .bin の各テンソルが、元の重みのどれを・どう切って・転置したものかを調べて表にする。"""
    known: dict[bytes, dict] = {}
    for key, a in w.items():
        for n in (1, 2, 3):
            if a.ndim not in (1, 2) and n > 1 or a.shape[0] % n:
                continue
            for i, part in enumerate(np.split(a, n)):
                for t in (False, True) if a.ndim == 2 else (False,):
                    for kind, dt in (("f16", np.float16), ("f32", np.float32)):
                        b = np.ascontiguousarray((part.T if t else part).astype(dt)).tobytes()
                        known.setdefault(
                            hashlib.sha256(b).digest(), {"from": key, "part": [i, n], "t": t, "as": kind}
                        )
    files = {}
    for f in ("encoder", "decoder"):
        rows = []
        for x in onnx.load(str(out / f"{f}.onnx"), load_external_data=False).graph.initializer:
            at = {e.key: e.value for e in x.external_data}
            if not at:
                continue
            with (out / at["location"]).open("rb") as fh:
                fh.seek(int(at["offset"]))
                b = fh.read(int(at["length"]))
            how = {"rope.cos": {"make": "cos"}, "rope.sin": {"make": "sin"}, "pos": {"make": "count"}}
            rows.append({"at": int(at["offset"]), "len": len(b)} | (how.get(x.name) or known[hashlib.sha256(b).digest()]))
        files[f + ".bin"] = rows
    files["mel.bin"] = [{"at": 0, "len": 513 * 128 * 4, "from": "spectrogram.transform.mel_scale.fb",
                         "part": [0, 1], "t": False, "as": "f32"}]  # fmt: skip
    return {
        k: {"size": (out / k).stat().st_size, "sha256": hashlib.sha256((out / k).read_bytes()).hexdigest(), "tensors": v}
        for k, v in files.items()
    }


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    src, out = Path(args[0]), Path(args[1])
    fp16 = "--fp32" not in sys.argv
    out.mkdir(parents=True, exist_ok=True)
    w = load_file(str(src / "model.safetensors"))
    encoder(w, fp16, out / "encoder.onnx")
    decoder(w, fp16, out / "decoder.onnx")
    w["spectrogram.transform.mel_scale.fb"].astype("<f4").tofile(out / "mel.bin")
    (out / "weights.json").write_text(json.dumps(recipe(w, out), separators=(",", ":")), "utf-8")
    for f in sorted(out.iterdir()):
        print(f"{f.name:14} {f.stat().st_size / 1e6:8.1f} MB")


if __name__ == "__main__":
    main()
