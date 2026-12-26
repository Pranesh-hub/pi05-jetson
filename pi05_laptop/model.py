"""The parts of pi0.5 that PyTorch does, and the numbers of the model.

Same maths as LeRobot's / openpi's PyTorch code, minus the work that cannot change the result:
- only valid tokens are encoded, so no attention masks
- the time conditioning of the fixed denoising steps is computed once (time_table) and its weights are not kept
- the last backbone layer computes only its keys and values; the expert's word-output layer is never loaded
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

PG = "paligemma_with_expert.paligemma."
LM = PG + "model.language_model."
VT = PG + "model.vision_tower.vision_model."
EX = "paligemma_with_expert.gemma_expert.model."
EMBED = PG + "lm_head.weight"                      # the word embeddings (tied)
LAYERS, HEADS, HEAD_DIM, W_LM, W_EX = 18, 8, 256, 2048, 1024
CHUNK, ACT_DIM = 50, 32
EPS = 1e-6


def lin(x, w, b=None):
    return F.linear(x, w, b)


def rms(x):
    """x / rms(x) in float32."""
    x = x.float()
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS)


def rope_table(n: int, device="cpu", rounded=False):
    """cos, sin of shape (n, HEAD_DIM) for positions 0 .. n-1. Compute once, slice per call.
    rounded=True repeats a side effect of the original code: model.to(bf16) also rounds these frequencies, which moves the keys by about 7 %.
    A model fine-tuned in bf16 may have adapted to that, so the choice has to be tested in the simulator."""
    inv = 1.0 / (10000.0 ** (torch.arange(0, HEAD_DIM, 2, dtype=torch.int64).float() / HEAD_DIM))
    if rounded:
        inv = inv.bfloat16().float()
    a = torch.arange(n).float()[:, None] * inv[None]
    a = torch.cat([a, a], -1)
    return a.cos().to(device), a.sin().to(device)


def rot(x, cos, sin):
    d = HEAD_DIM // 2
    return x * cos + torch.cat([-x[..., d:], x[..., :d]], -1) * sin


def heads(x, w, n):
    """(1, T, width) -> (1, n, T, HEAD_DIM)"""
    return lin(x, w).reshape(1, -1, n, HEAD_DIM).transpose(1, 2)


class _Part(nn.Module):
    """Weights are plain buffers, loaded one tensor at a time."""

    def put(self, name, t):
        self.register_buffer(name, t, persistent=False)


def even_factors(i, device, st, file=[None, {}]):
    """Factors of layer i that even out the inputs of its 8-bit products (equal.pt). Before rounding, any factors give the same product; good ones lose less in 8-bit.
    They belong to one set of weights and are part of a file made by shrink.py. Otherwise MODEL_FOLDER/equal.pt is used first, then the one here, made for lerobot/pi05_libero_finetuned_v044."""
    if f"even.{i}.norm" in st:
        return st.tensor(f"even.{i}.norm", device=device), st.tensor(f"even.{i}.down", device=device)
    if file[0] != os.environ.get("PI05_MODEL"):
        a = [p for p in (Path(os.environ.get("PI05_MODEL", "none")) / "equal.pt", Path(__file__).parent / "equal.pt") if p.is_file()]
        file[:] = os.environ.get("PI05_MODEL"), torch.load(a[0], weights_only=True) if a else None
    if not file[1]:
        return torch.ones(W_LM, device=device), torch.ones(16384, device=device)
    return [x.to(device) for x in file[1][i]]


class BackboneLast(_Part):
    """Layer 18: nothing after its keys and values is ever used."""

    def __init__(self, st, half=torch.bfloat16, device="cuda", i=LAYERS - 1):
        super().__init__()
        p = f"{LM}layers.{i}."
        self.put("k", st.tensor(p + "self_attn.k_proj.weight", half, device))
        self.put("v", st.tensor(p + "self_attn.v_proj.weight", half, device))
        self.put("n1", 1 + st.tensor(p + "input_layernorm.weight", torch.float32, device))

    def forward(self, h, cos, sin):
        t = h.dtype
        y = (rms(h) * self.n1).to(t)
        return rot(heads(y, self.k, 1), cos.to(t), sin.to(t))[0, 0], heads(y, self.v, 1)[0, 0]


def time_table(st, steps=10, device="cuda", layers=LAYERS):
    """The conditioning of every denoising step, computed once: (steps, 2 * layers + 1, 3, 1024) float32 = scale, shift, gate.
    Row 2 i is the input norm of layer i, row 2 i + 1 its second norm, the last row the final norm. Also returns dt."""
    f = lambda n: st.tensor(n, torch.float32, device)                       # noqa: E731
    t = torch.tensor([1.0 + s * (-1.0 / steps) for s in range(steps)], dtype=torch.float32, device=device)
    period = 4e-3 * (4.0 / 4e-3) ** torch.linspace(0.0, 1.0, W_EX // 2, dtype=torch.float64, device=device)
    a = t[:, None] * (1.0 / period * 2 * math.pi)
    e = torch.cat([a.sin(), a.cos()], -1).float()
    c = F.silu(lin(F.silu(lin(e, f("time_mlp_in.weight"), f("time_mlp_in.bias"))), f("time_mlp_out.weight"), f("time_mlp_out.bias")))
    names = [f"{EX}layers.{i}.{n}.dense" for i in range(layers) for n in ("input_layernorm", "post_attention_layernorm")] + [EX + "norm.dense"]
    m = torch.stack([lin(c, f(n + ".weight"), f(n + ".bias")).reshape(steps, 3, W_EX) for n in names], 1)
    return m, -1.0 / steps
