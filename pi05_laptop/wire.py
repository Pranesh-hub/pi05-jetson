"""Messages between laptop and Jetson: 4-byte length, JSON header, then the raw bytes of the arrays it lists. Standard library and numpy only."""
import json
import struct

import numpy as np

LIMIT = 64 << 20


def send(f, head: dict, **arrays) -> None:
    head = {**head, "arrays": {k: [v.dtype.str, list(v.shape)] for k, v in arrays.items()}}
    h = json.dumps(head).encode()
    f.write(struct.pack("<I", len(h)) + h + b"".join(np.ascontiguousarray(v).tobytes() for v in arrays.values()))
    f.flush()


def _read(f, n):
    out = bytearray()
    while len(out) < n:
        b = f.read(n - len(out))
        if not b:
            raise ConnectionError("the other side closed the connection")
        out += b
    return bytes(out)


def recv(f):
    n = struct.unpack("<I", _read(f, 4))[0]
    if n > 1 << 20:
        raise ConnectionError("not a valid message")
    head, arrays = json.loads(_read(f, n)), {}
    for k, (t, shape) in head.pop("arrays").items():
        d = np.dtype(t)
        size = int(np.prod(shape, dtype=np.int64)) * d.itemsize
        if d.hasobject or not 0 <= size <= LIMIT:
            raise ConnectionError("array not accepted")
        arrays[k] = np.frombuffer(_read(f, size), d).reshape(shape)
    return head, arrays
