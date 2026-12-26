"""The Gemma backbone on own 8-bit kernels; queries, keys and values in one product."""
from __future__ import annotations

import torch

import cuda_kernels as K8
import model as M
from vision import eight

D, F16, F32 = "cuda", torch.float16, torch.float32


class Backbone:
    """run(i, h, out, pk, pv, cos, sin, S, stream): layer i on h (1, S, 2048) fp16"""

    def __init__(self, st, most=968, look=()):
        t = lambda n: st.tensor(n, F32, D)                                               # noqa: E731
        self.w, self.look, self.args = [], {}, {}
        for i in range(M.LAYERS - 1):
            p = f"{M.LM}layers.{i}."; a, m = p + "self_attn.", p + "mlp."; fy, fm = M.even_factors(i, D, st); n1 = 1 + t(p + "input_layernorm.weight")
            q = lambda n, w: st.eight(p + n, lambda: eight(w()))                             # noqa: E731
            g, u, d = [q(n, lambda: t(m + n + "_proj.weight") * f[None]) for n, f in (("gate", fy), ("up", fy), ("down", fm))]
            self.w.append([n1, *q("qkv", lambda: torch.cat([t(a + f"{c}_proj.weight") for c in "qkv"])), *q("o", lambda: t(a + "o_proj.weight")), ((1 + t(p + "post_attention_layernorm.weight")) / fy).contiguous(),
                           *g, u[0], (u[1] / fm).contiguous(), *d]); torch.cuda.empty_cache()
            if i in look: self.look[i] = {"q": st.tensor(a + "q_proj.weight", F16, D).T, "n1": n1}      # for the question which picture tokens the words look at
        e = lambda k, d: torch.empty(most * k, dtype=d, device=D)                        # noqa: E731
        self.room = [*K8.room(most, 2048), e(2560, F16), torch.empty((most + 31) // 32 * 16384, dtype=F16, device=D), e(2048, F16), e(2048, F16), e(16384, F16), *K8.room(most, 16384)]

    def run(self, i, h, out, pk, pv, cos, sin, S, s):
        key = (i, *(x.data_ptr() for x in (h, out, pk, pv, cos, sin)))
        if key not in self.args:
            if len(self.args) > 400: self.args.clear()
            self.args[key] = K8.pointers(h, out, pk, pv, cos, sin, *self.w[i], *self.room)
        e = K8.backbone_layer(self.args[key], S, s.cuda_stream)
        if e:
            raise RuntimeError(f"a backbone kernel failed: {e}")
