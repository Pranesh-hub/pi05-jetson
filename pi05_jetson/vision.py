"""The vision encoder on own 8-bit kernels; queries, keys and values in one product."""
from __future__ import annotations

import torch
import torch.nn.functional as F

import cuda_kernels as K8
import model as M

D, F16, F32, PAD = "cuda", torch.float16, torch.float32, 4352


def eight(w):
    """(outputs, inputs) -> 8-bit in reading order, one scale per output"""
    m = w.abs().amax(1).clamp_min(1e-9); return K8.pack((w / m[:, None] * 127).round().to(torch.int8).T.contiguous(), m)


class Vision:
    """run(images (N, 3, 224, 224), out (N, 256, 2048) fp16, stream)"""

    def __init__(self, st, most=3, v=23):
        t = lambda n: st.tensor(M.VT + n, F32, D)                                        # noqa: E731
        self.v, self.w = v, []
        for i in range(27):
            p = f"encoder.layers.{i}."; a = p + "self_attn."; g = lambda n, x: torch.cat([t(a + f"{c}_proj.{x}") for c in n])   # noqa: E731
            q = lambda n, w: st.eight(M.VT + p + n, lambda: eight(w()))                      # noqa: E731
            self.w.append([t(p + "layer_norm1.weight"), t(p + "layer_norm1.bias"), *q("qkv", lambda: g("qkv", "weight")), g("qkv", "bias"), *q("out", lambda: t(a + "out_proj.weight")), t(a + "out_proj.bias"),
                           t(p + "layer_norm2.weight"), t(p + "layer_norm2.bias"), *q("fc1", lambda: F.pad(t(p + "mlp.fc1.weight"), (0, 0, 0, PAD - 4304))), F.pad(t(p + "mlp.fc1.bias"), (0, PAD - 4304)).contiguous(), *q("fc2", lambda: F.pad(t(p + "mlp.fc2.weight"), (0, PAD - 4304))), t(p + "mlp.fc2.bias")])
        f = lambda n: st.tensor(M.VT + n, F16, D)                                        # noqa: E731
        self.io = {"pw": f("embeddings.patch_embedding.weight"), "pb": f("embeddings.patch_embedding.bias"), "pos": t("embeddings.position_embedding.weight"), "nw": t("post_layernorm.weight"),
                   "nb": t("post_layernorm.bias"), "mw": st.tensor(M.PG + "model.multi_modal_projector.linear.weight", F32, D), "mb": st.tensor(M.PG + "model.multi_modal_projector.linear.bias", F32, D)}
        n = most * 256; e = lambda k, d: torch.empty(n * k, dtype=d, device=D)            # noqa: E731
        self.h = e(1152, F32); self.room = [*K8.room(n, 1152), e(3456, F16), e(1152, F16), *K8.room(n, PAD), e(PAD, F16)]
        self.p = [K8.pointers(self.h, *w, *self.room) for w in self.w]

    def run(self, x, out, s):
        io, n, bad = self.io, len(x), 0; h = self.h[:n * 256 * 1152].view(n, 256, 1152)
        h.copy_(F.conv2d(x.to(F16), io["pw"], io["pb"], stride=14).flatten(2).transpose(1, 2).float() + io["pos"])
        for p in self.p:
            bad |= K8.vision_layer(p, n, PAD, M.EPS, self.v, s.cuda_stream)
        if bad:
            raise RuntimeError(f"a vision kernel failed: {bad}")
        out.copy_(F.linear(F.layer_norm(h, (1152,), io["nw"], io["nb"], M.EPS), io["mw"], io["mb"]))
