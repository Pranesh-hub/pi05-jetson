"""Reads single tensors out of a .safetensors file without ever having the whole file in memory (on the Jetson, CPU and GPU share 8 GB).
Four threads read at once; a file that is too short raises an error. Works on Linux and Windows."""
from __future__ import annotations

import json
import os
import struct
import threading
from concurrent.futures import ThreadPoolExecutor

import torch

BLOCK, SMALL = 8 << 20, "pi05_8bit.safetensors"      # SMALL: the file made by shrink.py, used instead of model.safetensors if it is there
DTYPES = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16, "F64": torch.float64, "I64": torch.int64,
          "I32": torch.int32, "I8": torch.int8, "U8": torch.uint8, "BOOL": torch.bool}
_pool, _mine = ThreadPoolExecutor(4, thread_name_prefix="read"), threading.local()


class SafeTensors:
    def __init__(self, path):
        self.path = str(path)
        with open(self.path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            self.head = json.loads(f.read(n))
        self.head.pop("__metadata__", None)
        self.base = 8 + n
        end = self.base + max(v["data_offsets"][1] for v in self.head.values())
        if os.path.getsize(self.path) != end:
            raise OSError(f"{self.path} has {os.path.getsize(self.path)} bytes instead of {end}: download it again")
        self.prefix = "model." if all(k.startswith("model.") for k in self.head) else ""      # some checkpoints carry an extra "model." in front of every name

    def _read(self, buf: memoryview, offset: int) -> None:
        def one(a):
            files = _mine.__dict__.setdefault("files", {})                                    # every thread has its own open file
            f = files.get(self.path) or files.setdefault(self.path, open(self.path, "rb", buffering=0))
            part, pos = buf[a:a + BLOCK], offset + a
            f.seek(pos)
            while len(part):
                n = f.readinto(part)
                if not n:
                    raise OSError(f"short read at byte {pos} of {self.path}")
                part = part[n:]
            if hasattr(os, "posix_fadvise"):
                os.posix_fadvise(f.fileno(), pos, min(BLOCK, len(buf) - a), os.POSIX_FADV_DONTNEED)      # the pages would only take memory away from the GPU
        list(_pool.map(one, range(0, len(buf), BLOCK)))

    def _info(self, name):
        v = self.head[self.prefix + name]
        a, b = v["data_offsets"]
        return DTYPES[v["dtype"]], v["shape"], self.base + a, b - a

    def __contains__(self, name) -> bool:
        return self.prefix + name in self.head

    def tensor(self, name, dtype=None, device="cpu") -> torch.Tensor:
        dt, shape, off, n = self._info(name)
        raw = torch.empty(n, dtype=torch.uint8)
        self._read(memoryview(raw.numpy()), off)
        return raw.view(dt).reshape(shape).to(device=device, dtype=dtype or dt)

    def eight(self, name, make):
        """8-bit weights and their scales: ready from the file (made by shrink.py), or worked out by make() from the original ones"""
        if name + ".i8" not in self:
            return make()
        return self.tensor(name + ".i8", device="cuda"), self.tensor(name + ".scale", device="cuda")

    def rows(self, name, ids, dtype=None) -> torch.Tensor:
        """Only some rows of a 2-D table (the word embeddings)"""
        dt, shape, off, n = self._info(name)
        w = n // shape[0]
        raw = torch.empty(len(ids) * w, dtype=torch.uint8)
        mv = memoryview(raw.numpy())
        for j, i in enumerate(ids):
            if not 0 <= int(i) < shape[0]:
                raise IndexError(f"row {i} outside {name} {shape}")
            self._read(mv[j * w:(j + 1) * w], off + int(i) * w)
        return raw.view(dt).reshape(len(ids), shape[1]).to(dtype or dt)
