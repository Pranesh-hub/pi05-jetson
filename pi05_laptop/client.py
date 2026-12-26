"""The other side of server.py.

    with Client() as c: ...                       # server on this computer
    with Client("user@jetson") as c: ...          # server on another computer, through SSH with a key; no port has to be opened
        actions, info = c.act(images, state, "put the bowl on the plate", seed=0)

    python client.py [--host user@jetson] PHOTO [PHOTO] [PHOTO]        a test with photos and an average robot state
"""
import argparse
import io
import shutil
import socket
import subprocess
import time

import numpy as np

from wire import recv, send


class Client:
    def __init__(self, host=None, port=5555):
        self.p = self.s = None
        if host:
            exe = shutil.which("ssh.exe") or shutil.which("ssh")
            self.p = subprocess.Popen([exe, "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=10", "-W", f"127.0.0.1:{port}", host], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            self.out, self.inp = self.p.stdin, self.p.stdout
        else:
            self.s = socket.create_connection(("127.0.0.1", port)); self.s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.out = self.inp = self.s.makefile("rwb")
        self.info = self._ask({"op": "info"})[0]

    def _ask(self, head, **arrays):
        send(self.out, head, **arrays)
        h, a = recv(self.inp)
        if not h.pop("ok"):
            raise RuntimeError("server: " + h["error"])
        return h, a

    def act(self, images, state, task, seed=None, png=None, new=False, votes=1, profile=False):
        """images (N, H, W, 3) uint8, all of one size. png: send them as PNG, nothing is lost and it is much less data (default: only over SSH). new: a new task begins.
        votes: so many answers from the same look; the further ones are in info["extra"]."""
        t = time.perf_counter()
        im = {"images": np.asarray(images, np.uint8)}
        if self.p is not None if png is None else png:
            from PIL import Image
            im = {}
            for i, x in enumerate(np.asarray(images, np.uint8)):
                b = io.BytesIO(); Image.fromarray(np.ascontiguousarray(x)).save(b, "PNG", compress_level=6); im[f"png{i}"] = np.frombuffer(b.getvalue(), np.uint8)
        h, a = self._ask({"op": "act", "task": task, "seed": seed, "profile": profile, "new": new, "votes": votes}, state=np.asarray(state, np.float32), **im)
        h["round_trip_ms"] = (time.perf_counter() - t) * 1000
        if "extra" in a:
            h["extra"] = a["extra"]
        return a["actions"], h

    def close(self):
        if self.p:
            self.p.stdin.close(); self.p.terminate(); self.p.wait(5)
        else:
            self.out.close(); self.s.close()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


if __name__ == "__main__":
    from PIL import Image
    ap = argparse.ArgumentParser(); ap.add_argument("photos", nargs="+"); ap.add_argument("--host"); ap.add_argument("--port", type=int, default=5555); ap.add_argument("--task", default="pick up the black bowl and place it on the plate"); a = ap.parse_args()
    im = np.stack([np.asarray(Image.open(q).convert("RGB").resize((256, 256))) for q in a.photos])
    state = np.array([-0.0465, 0.0344, 0.7646, 2.9722, -0.2205, -0.1256, 0.0269, -0.0272], np.float32)
    with Client(a.host, a.port) as c:
        print("server:", c.info)
        x, i = c.act(im, state, a.task, seed=1, new=True)
        y, _ = c.act(im, state, a.task, seed=1, new=True)
        t = [c.act(im, state, a.task, seed=s)[1] for s in range(12)][2:]
        print("same question twice, same answer:", np.array_equal(x, y), "| shape", x.shape, "| tokens", i["tokens"], "at first, then", t[-1]["tokens"])
        print(f"model {np.median([q['ms']['total'] for q in t]):.0f} ms, with network {np.median([q['round_trip_ms'] for q in t]):.0f} ms (slowest {max(q['round_trip_ms'] for q in t):.0f})")
        print("first action:", x[0].round(3))
