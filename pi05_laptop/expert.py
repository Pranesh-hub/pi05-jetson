"""The action expert on own 8-bit kernels."""
import torch
import torch.nn.functional as F

import cuda_kernels as K8
import model as M
from gpu import doze
from vision import eight

D = "cuda"


class Expert:
    """run(x, pk, pv, cos, sin, table, dt, stream): all denoising steps. x (1, 50, 32) fp32, changed in place. pk, pv (LAYERS, S, 256) fp16"""

    def __init__(self, st):
        def f(n):
            x = st.tensor(n, torch.float32, D); return x
        self.w = []
        for i in range(M.LAYERS):
            a, b = f"{M.EX}layers.{i}.self_attn.", f"{M.EX}layers.{i}.mlp."
            q = lambda n, w: st.eight(f"{M.EX}layers.{i}.{n}", lambda: eight(w()))           # noqa: E731
            self.w.append([q("qkv", lambda: torch.cat([f(a + n + "_proj.weight") for n in "qkv"])), q("o", lambda: f(a + "o_proj.weight"))] + [q(n, lambda: f(b + n + "_proj.weight")) for n in ("gate", "up", "down")])
        self.io = {n: f(k) for n, k in (("iw", "action_in_proj.weight"), ("ib", "action_in_proj.bias"), ("ow", "action_out_proj.weight"), ("ob", "action_out_proj.bias"))}
        z = lambda *s, t=torch.float32: torch.zeros(*s, dtype=t, device=D)               # noqa: E731
        self.h, self.m, self.cos, self.sin = z(128, 1024), z(2, 2 * M.LAYERS + 1, 3, 1024), z(50, 256), z(50, 256)         # 128 rows: two steps at once, the second from row 64
        self.h1, self.m1, self.m2 = self.h[:50], self.m[0], self.m[1]; self.t1, self.t2 = K8.room(128, 1024), K8.room(128, 4096)
        self.work = (*self.t1, z(128, 2560, t=torch.float16), z(128, 2048, t=torch.float16), *self.t2, z(128, 4096, t=torch.float16), z(4 * 128, 1024, t=torch.int32)); self.key = None
        self.kv = z(M.LAYERS, 31, 8192, 2, t=torch.float16)                              # the cache in reading order, up to 968 tokens

    groups, variant = (1, 2, 2, 2, 2, 1), 23                                                       # (1, 2, 2, 2, 2, 1): two steps share one load of the weights; the second starts from a place predicted with the last direction

    def run(self, x, pk, pv, cos, sin, table, dt, s, nodes=None):
        """nodes: only these steps of the table are worked out. The direction of the ones left out is continued in a straight line from the last two that were worked out.
        The last steps matter most: (0, 3, 6, 8, 9) is 4 times closer to all 10 than 5 even steps."""
        key = (pk.data_ptr(), pv.data_ptr(), tuple(pk.shape))
        if key != self.key:
            self.args = [K8.pointers(self.h, self.m1[2 * i], self.m1[2 * i + 1], *w[0], self.kv[i], self.kv[i], self.cos, self.sin, *w[1], *w[2], *w[3], *w[4], *self.work) for i, w in enumerate(self.w)]; self.key = key
            self.next = [self.m1[2 * i + 2].data_ptr() if i + 1 < M.LAYERS else None for i in range(M.LAYERS)]; self.nextw = [self.w[(i + 1) % M.LAYERS][0][0].data_ptr() for i in range(M.LAYERS)]
        self.cos.copy_(cos); self.sin.copy_(sin); io, h, z, S, cs, bad = self.io, self.h1, self.m1[2 * M.LAYERS], pk.shape[1], s.cuda_stream, 0
        for i in range(M.LAYERS):
            bad |= K8._l.pi05_pack_cache(pk[i].data_ptr(), pv[i].data_ptr(), self.kv[i].data_ptr(), S, cs)
        if self.groups and nodes is None and sum(self.groups) == len(table):                       # groups = None: one by one
            def pace(i):                                                                     # the CPU stays at most about two groups ahead of the GPU and sleeps in between
                if i == 8:
                    marks.append(s.record_event())
                    if len(marks) > 1: doze(marks.pop(0))
            marks = []; assert self.groups[0] == 1 and max(self.groups) <= 2; at, H, ms = 0, self.h, self.m[0].numel(); end = lambda h, z: F.linear(M.rms(h) * (1 + z[0]) + z[1], io["ow"], io["ob"]) * dt      # noqa: E731
            for g in self.groups:
                self.m1.copy_(table[at]); h.copy_(F.linear(x[0], io["iw"], io["ib"]))
                if g == 1:
                    for i, a in enumerate(self.args): bad |= K8.expert_layer3(a, self.next[i], self.nextw[i], not i, 50, S, cs); pace(i)
                    old = end(h, z); x[0].add_(old)
                else:
                    self.m2.copy_(table[at + 1]); H[64:114].copy_(F.linear(x[0] + old, io["iw"], io["ib"]))
                    for i, a in enumerate(self.args): bad |= K8.expert_pair(a, self.next[i], self.nextw[i], not i, 50, S, ms, self.variant, cs); pace(i)
                    first = end(h, z); old = end(H[64:114], self.m2[2 * M.LAYERS]); x[0].add_(first).add_(old)
                at += g
            if bad: raise RuntimeError(f"an expert kernel failed: {bad}")
            return x
        nodes, old = tuple(nodes or range(len(table))), None; assert nodes[0] == 0 and list(nodes) == sorted(set(nodes)) and nodes[-1] < len(table)
        for j, at in enumerate(nodes):
            m, n = table[at], (*nodes, len(table))[j + 1] - at                             # this direction stands for n steps
            self.m1.copy_(m); h.copy_(F.linear(x[0], io["iw"], io["ib"]))
            for i, a in enumerate(self.args):
                bad |= K8.expert_layer3(a, self.next[i], self.nextw[i], not i, 50, S, cs)
            v = F.linear(M.rms(h) * (1 + z[0]) + z[1], io["ow"], io["ob"]) * dt
            x[0].add_(v if n == 1 else n * v if old is None else n * v + n * (n - 1) / 2 / (at - nodes[j - 1]) * (v - old)); old = v
        if bad:
            raise RuntimeError(f"an expert kernel failed: {bad}")
        return x
