"""The whole pi0.5 inference: camera pictures + instruction + robot state -> 50 actions.

    r = Runner(MODEL_FOLDER)
    actions, ms = r.act(images, "pick up the bowl", state, noise)      # images (N, 3, 224, 224) float in -1..1, only cameras that exist; state normalised to -1..1

All weights stay in GPU memory. Everything big runs on the kernels in kernels/pi05.cu; PyTorch does only the first and last step of each part, layer 18 of the
backbone (keys and values only) and the joining of picture and text tokens. The word rows are fetched by the CPU while the GPU runs the vision encoder.
"""
from __future__ import annotations

import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

import model as M
import plain_areas
from backbone import Backbone
from expert import Expert
from gpu import doze, memory
from prompt import Embeddings, Prompt
from vision import Vision
from weights import SMALL, SafeTensors

D, F16, MOST = "cuda", torch.float16, 968                                # MOST: 3 pictures of 256 tokens + 200 tokens of text


class Runner:
    LOOK = (6, 9, 12)                                                     # layers whose attention tells where the task is
    RESERVE = 16                                                          # squares kept only because the task looks at them, at least

    def __init__(self, folder, tokenizer=None, compress=True, steps=10, nodes=None, rounded_rope=False, log=print, made_up=False):
        """compress: plain surfaces (table, wall) get fewer picture tokens. nodes: the denoising steps that are worked out (None: all)."""
        self.compress, self.nodes = compress, nodes
        if made_up:
            import made_up as X
            st, self.prompt = X.Weights(), X.Prompt(); self.embed = Embeddings(st, M.EMBED, F16)
        else:
            st, self.prompt = SafeTensors(next((p for p in (Path(folder) / SMALL, Path(folder) / "model.safetensors") if p.is_file()), Path(folder) / SMALL)), Prompt(tokenizer or Path(folder) / "tokenizer"); self.embed = Embeddings(st, M.EMBED, F16)
            self.embed.warm(self.prompt)
        self.stream = torch.cuda.Stream()
        with torch.inference_mode():
            self.room = torch.empty(2 * MOST * M.W_LM + 2 * M.LAYERS * MOST * 256 + 3 * 256 * 2048, dtype=F16, device=D)      # hidden states, cache, picture tokens at their largest
            self.vision, self.expert = Vision(st), Expert(st)
            self.backbone = Backbone(st, look=self.LOOK)
            self.last = M.BackboneLast(st, F16, D)
            table, self.dt = M.time_table(st, steps)
            self.mod = [table[i].contiguous() for i in range(steps)]
        self.cos, self.sin = M.rope_table(MOST + M.CHUNK, D, rounded_rope)
        f = lambda *sh: torch.empty(*sh, dtype=torch.float32, device=D)                             # noqa: E731
        self.fix = {"cos": f(MOST, 256), "sin": f(MOST, 256), "x": f(1, M.CHUNK, M.ACT_DIM)}        # fixed places, nothing is allocated for these in an answer
        torch.cuda.empty_cache()
        self.S = self.N = self.full = 0
        self.pool, self.pic = ThreadPoolExecutor(4), None
        self.roi, self.roi_task = None, None                              # how much the instruction looked at each picture token in the last answer
        self.extra = []
        log("weights loaded, " + memory())

    def _buffers(self, N, S, full):
        """Views into the block reserved at start, set again only when the number of cameras or tokens changes."""
        if (N, S, full) == (self.N, self.S, self.full):
            return
        pos = 0

        def cut(*sh):
            nonlocal pos
            n = math.prod(sh); pos += n
            return self.room[pos - n:pos].reshape(sh)
        self.seen = cut(N, 256, M.W_LM)
        self.h = [cut(1, S, M.W_LM) for _ in range(2)]
        self.pk, self.pv = cut(M.LAYERS, S, 256), cut(M.LAYERS, S, 256)
        self.rs = self.cos[full:full + M.CHUNK], self.sin[full:full + M.CHUNK]          # the actions follow the full length, as if nothing was removed
        self.N, self.S, self.full = N, S, full

    def _choose(self, lab, n_text, full):
        """Which picture tokens stay: everything that is not a plain surface, a thin grid on the surfaces, and then the squares the task looked at most in the
        last answer, as many as fit up to the next multiple of 128 tokens. The GPU works in blocks of 128, so those are free."""
        keep = np.concatenate([plain_areas.tidy(q, self.roi[256 * i:256 * i + 256].reshape(16, 16), True).reshape(-1) for i, q in enumerate(lab)])
        room = min(full, -(-(int(keep.sum()) + n_text + self.RESERVE) // 128) * 128) - n_text - int(keep.sum())
        gone = np.flatnonzero(~keep)
        keep[gone[np.argsort(-self.roi[gone])[:room]]] = True
        return np.flatnonzero(keep)

    @torch.inference_mode()
    def act(self, images, task, state, noise, profile=False, more=()):
        """noise (1, 50, 32) or a function that makes it. more: further starting noises; the action expert answers again for each, from the same look (self.extra).
        profile: wait after every part, for measuring; a little slower."""
        t0, ms, s = time.perf_counter(), {}, self.stream

        def mark(name):
            if profile:
                s.synchronize()
            ms[name] = (time.perf_counter() - t0) * 1000
        ids = self.prompt.ids(task, state)
        words = self.prompt.words(task)
        N = len(images); full = 256 * N + len(ids)
        if not 1 <= N <= 3:
            raise ValueError("1 to 3 pictures")
        if N != self.N:
            self._buffers(N, full, full)
        x = images.to(D, torch.float32).contiguous()
        now, flat = torch.cuda.current_stream(), []
        if self.compress:                                                 # the picture goes to the CPU while the vision encoder already starts; one CPU core per picture
            if self.pic is None or self.pic.shape != x.shape:
                self.pic = torch.empty(x.shape, dtype=torch.float32, pin_memory=True)
            self.pic.copy_(x, non_blocking=True); there = now.record_event()

            def find(i):
                doze(there); there.synchronize(); return plain_areas.surfaces(((self.pic[i].numpy() + 1) * 127.5).transpose(1, 2, 0))
            flat = [self.pool.submit(find, i) for i in range(N)]
        s.wait_stream(now)
        up = lambda t: t.pin_memory().to(D, non_blocking=True)            # noqa: E731    queued like a kernel; a plain .to() makes the CPU wait for everything before it
        with torch.cuda.stream(s):
            self.vision.run(x, self.seen, s); x = self.seen
            known = self.compress and self.roi is not None and self.roi_task == task and len(self.roi) == 256 * N      # the first answer to a task keeps all tokens
            pick = self._choose([f.result() for f in flat], len(ids), full) if known else np.arange(256 * N)
            S = len(pick) + len(ids)
            self._buffers(N, S, full)
            txt = (self.embed(ids).float() * math.sqrt(M.W_LM)).half()                              # CPU work while the GPU is busy
            pos = up(torch.from_numpy(pick))
            x = x.reshape(-1, M.W_LM)[pos]
            c, n = self.fix["cos"][:S], self.fix["sin"][:S]
            for to, b in ((c, self.cos), (n, self.sin)):
                torch.index_select(b, 0, pos, out=to[:len(pick)]); to[len(pick):] = b[256 * N:full]
            h, look = self.h[0], 0
            h[0, :len(pick)] = x; h[0, len(pick):] = up(txt)
            if callable(noise):
                noise = noise()
            mark("vision + text")
            for i in range(M.LAYERS - 1):
                o = self.h[(i + 1) % 2]
                self.backbone.run(i, h, o, self.pk[i], self.pv[i], c, n, S, s)
                if i == 12:
                    late = s.record_event()                               # the action expert is queued only when the GPU has come this far
                if self.compress and i in self.LOOK:                      # which picture tokens do the words of the task attend to in this layer?
                    a, z, w = S - len(ids) + 3, S - len(ids) + words, self.backbone.look[i]
                    q = M.rot(M.heads((M.rms(h[:, a:z]) * w["n1"]).half(), w["q"].T, M.HEADS), c[a:z].half(), n[a:z].half())
                    look = look + torch.softmax((q @ self.pk[i].T).float() / 16, -1)[0, :, :, :len(pick)].mean(1).amax(0)
                h = o
            self.pk[-1], self.pv[-1] = self.last(h, c, n)
            mark("backbone")
            x, (c, n) = self.fix["x"].copy_(noise), self.rs
            doze(late)
            self.expert.run(x, self.pk, self.pv, c, n, self.mod, self.dt, s, self.nodes); doze(s.record_event())
            out, self.extra = x.cpu(), []
            for q in more:
                self.expert.run(x.copy_(q), self.pk, self.pv, c, n, self.mod, self.dt, s, self.nodes); self.extra.append(x.cpu())
            if self.compress:
                r = self.roi * 0.9 if known else np.zeros(256 * N, np.float32)                      # squares that were left out keep their old score for a while
                r[pick] = look.cpu().numpy(); self.roi, self.roi_task = r, task
        ms["total"] = (time.perf_counter() - t0) * 1000
        return out, ms
