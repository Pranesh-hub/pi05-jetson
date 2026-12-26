"""pi0.5 as a server.     python server.py --model model [--tokenizer FOLDER] [--port 5555]

Listens on 127.0.0.1 only, so nothing is open to the network; other computers reach it through SSH (client.py).
In:  images (N, H, W, 3) uint8, state in the robot's own units, task text, seed.   Out: actions (50, 7) in the robot's own units.
"""
import argparse
import io
import socket
import threading
import time
import traceback
from pathlib import Path

import numpy as np
from PIL import Image

from policy import NODES, Policy
from wire import recv, send

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--model", default=str(HERE / "model"), help="folder with model.safetensors and the two processor files")
ap.add_argument("--tokenizer", help="folder with tokenizer.json; default: MODEL/tokenizer")
ap.add_argument("--port", type=int, default=5555)
ap.add_argument("--all-tokens", action="store_true", help="do not compress plain surfaces: slower, closer to the original")
ap.add_argument("--steps", type=int, default=10, choices=sorted(NODES), help="so many of the 10 denoising steps are worked out, the others filled in")
ap.add_argument("--one-by-one", action="store_true", help="every denoising step loads the weights itself: slower; without it two steps share one load, movements change by about 0.002")
ap.add_argument("--state8", action="store_true", help="do not fill the state up to 32 numbers in the prompt (checkpoints from LeRobot versions after 0.4.4)")
ap.add_argument("--rounded-rope", action="store_true", help="round the position frequencies as the original code does by accident; no better in our tests")
ap.add_argument("--made-up", action="store_true", help="random weights, no model needed: only for trying the connection and the speed")
a = ap.parse_args()
door = socket.socket()
door.bind(("127.0.0.1", a.port))                                                         # before loading: a second server stops here, not after filling the memory
p = Policy(a.model, a.tokenizer, not a.all_tokens, a.steps, not a.one_by_one, 0 if a.state8 else 32, a.rounded_rope, made_up=a.made_up)
door.listen(4)
info = {k: v for k, v in vars(a).items() if k not in ("model", "tokenizer")}
print("READY", info, flush=True)
busy = threading.Lock()                                                                  # several robots or simulators may connect; the model answers one at a time


def pictures(arr):
    if "png0" not in arr:
        return arr["images"]
    n = sum(k.startswith("png") for k in arr)
    return np.stack(list(p.r.pool.map(lambda i: np.asarray(Image.open(io.BytesIO(arr[f"png{i}"].tobytes()), formats=["PNG"]).convert("RGB")), range(n))))      # one core per picture


def serve(c):
    f, seen = c.makefile("rwb"), (None, None)                                            # what this robot's task looked at in its last answer
    try:
        while True:
            head, arr = recv(f)
            try:
                if head.get("op") == "info":
                    send(f, {"ok": True, **info}); continue
                images = pictures(arr)
                with busy:
                    t = time.perf_counter()
                    p.r.roi, p.r.roi_task = (None, None) if head.get("new") else seen
                    act, ms = p(images, arr["state"], head["task"], head.get("seed"), bool(head.get("profile")), max(1, min(16, int(head.get("votes") or 1)))); extra = p.extra
                    took, tokens = (time.perf_counter() - t) * 1000, p.r.S
                    seen = p.r.roi, p.r.roi_task
                if not np.isfinite(act).all():
                    raise RuntimeError("the actions are not finite")
                send(f, {"ok": True, "ms": ms, "server_ms": took, "tokens": tokens}, actions=act.astype(np.float32), **({} if extra is None else {"extra": extra}))
            except (KeyError, ValueError, RuntimeError, IndexError, OSError) as e:
                if isinstance(e, ConnectionError):
                    raise
                traceback.print_exc(); send(f, {"ok": False, "error": f"{type(e).__name__}: {e}"})
    except (ConnectionError, OSError):
        pass
    finally:
        c.close()


try:
    while True:
        c, _ = door.accept()
        c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        c.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        threading.Thread(target=serve, args=(c,), daemon=True).start()
except KeyboardInterrupt:
    pass
