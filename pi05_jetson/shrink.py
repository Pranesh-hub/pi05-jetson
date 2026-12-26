"""Makes the small model file: only what this code uses, the big weights already in 8-bit, in the order in which the kernels read them.

    python shrink.py model [OUT_FOLDER]        needs model.safetensors (7.5 GB); writes pi05_8bit.safetensors, the answers stay the same bit for bit

It starts the model once as usual and writes down what was read; every finished 8-bit part goes straight to the disk. Everything else is copied as it is."""
import gc
import hashlib
import json
import os
import shutil
import struct
import sys
from pathlib import Path

import torch

import model as M
import pipeline
from weights import DTYPES, SMALL, SafeTensors


ROOM = 1 << 18                                                                            # for the list of parts at the start of the file


class Recorder(SafeTensors):
    def __init__(self, path, out):
        super().__init__(path); self.raw, self.out, self.head2, self.pos, self.inside = {}, out, {}, 0, False

    def write(self, name, dtype, shape, blocks):
        a = self.pos
        for b in blocks:
            if shutil.disk_usage(Path(self.out.name).parent).free < 4 << 30: raise SystemExit("less than 4 GB free on the disk, stopped")
            self.pos += self.out.write(b)
        self.head2[self.prefix + name if not name.startswith(self.prefix) else name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [a, self.pos]}

    def new(self, name, x):
        self.write(name, KIND[x.dtype], x.shape, [memoryview(x.cpu().contiguous().reshape(-1).view(torch.uint8).numpy())])

    def copy(self, name):
        v = self.head[name]; a, b = v["data_offsets"]
        with open(self.path, "rb") as g:
            g.seek(self.base + a); self.write(name, v["dtype"], v["shape"], (g.read(min(1 << 24, b - q)) for q in range(a, b, 1 << 24)))

    def tensor(self, name, dtype=None, device="cpu"):
        if not self.inside: self.raw[self.prefix + name] = None
        return super().tensor(name, dtype, device)

    def rows(self, name, ids, dtype=None):
        self.raw[self.prefix + name] = None; return super().rows(name, ids, dtype)

    def eight(self, name, make):
        self.inside = True; w, s = make(); self.inside = False
        self.new(name + ".i8", w); self.new(name + ".scale", s); return w, s


KIND = {v: k for k, v in DTYPES.items()}
if __name__ == "__main__":
    src = Path(sys.argv[1]); to = Path(sys.argv[2] if len(sys.argv) > 2 else src); to.mkdir(parents=True, exist_ok=True); part = to / (SMALL + ".new")
    if (src / SMALL).is_file(): raise SystemExit(f"{src / SMALL} is there already")
    with open(part, "wb") as f:
        f.write(b" " * (8 + ROOM)); seen = []; pipeline.SafeTensors = lambda p: seen.append(Recorder(p, f)) or seen[0]
        os.environ["PI05_MODEL"] = str(src); r = pipeline.Runner(src); st = seen[0]
        for i in range(M.LAYERS - 1):
            for n, x in zip(("norm", "down"), M.even_factors(i, "cuda", st)): st.new(f"even.{i}.{n}", x)
        del r; gc.collect(); torch.cuda.empty_cache()
        for n in st.raw: st.copy(n)
        h = json.dumps({"__metadata__": {"format": "pi05 8-bit, github.com/ERA-IITK/robot-learning"}, **st.head2}).encode(); assert len(h) <= ROOM
        f.seek(0); f.write(struct.pack("<Q", ROOM) + h.ljust(ROOM))
    SafeTensors(part); os.replace(part, to / SMALL); sha = hashlib.sha256()
    with open(to / SMALL, "rb") as f:
        while b := f.read(1 << 24): sha.update(b)
    for q in src.glob("policy_*processor_step_*.safetensors"):
        if to != src: shutil.copy(q, to)
    print(f"{to / SMALL}: {(to / SMALL).stat().st_size / 1e9:.2f} GB, {len(st.raw)} parts copied, {len(st.head2) - len(st.raw)} new, sha256 {sha.hexdigest()}")
