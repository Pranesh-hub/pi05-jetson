"""Finds the middle of every object in the picture of the fixed camera and works out its place on the table.
    python finder.py train TRAIN_FOLDER CHECK_FOLDER OUT.pt [STEPS]        folders from make_pictures.py; needs an NVIDIA card
    Finder("finder.pt")(picture) -> {name: (x, y, z, sureness)}"""
import json, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from camera import Camera

NAMES = ["akita_black_bowl_1", "cream_cheese_1", "wine_bottle_1", "plate_1"]


def block(a, b, s=1):
    return nn.Sequential(nn.Conv2d(a, b, 3, s, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU(True), nn.Conv2d(b, b, 3, 1, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU(True))


class Net(nn.Module):
    """A map of 128 x 128 squares per object; its centre of mass is the point. About 1 million weights."""

    def __init__(self, w=24, k=len(NAMES)):
        super().__init__(); self.d = nn.ModuleList([block(3, w, 2), block(w, 2 * w, 2), block(2 * w, 4 * w, 2), block(4 * w, 6 * w, 2), block(6 * w, 6 * w, 2)])
        self.u = nn.ModuleList([block(12 * w, 4 * w), block(8 * w, 2 * w), block(4 * w, w), block(2 * w, w)]); self.out = nn.Conv2d(w, k, 1)

    def forward(self, x):
        S = []
        for d in self.d:
            x = d(x); S.append(x)
        for u, s in zip(self.u, S[-2::-1]):
            x = u(torch.cat([F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False), s], 1))
        h = self.out(x).float(); n = h.shape[-1]; p = h.flatten(2).softmax(-1).view_as(h); g = (torch.arange(n, device=h.device) + .5) * (256 / n) - .5
        return torch.stack([(p.sum(2) * g).sum(-1), (p.sum(3) * g).sum(-1)], -1), p          # picture points (right, down), maps


def light(x):
    """other lamps: brightness, contrast, colour, light from one side, noise, shift by a few points is NOT done (the camera is fixed)"""
    n, d = len(x), x.device; r = lambda a, b, *s: torch.rand(n, *(s or (1, 1, 1)), device=d) * (b - a) + a      # noqa: E731
    x = (x / 255).clamp(0, 1) ** torch.exp(r(-.5, .5)) * torch.exp(r(-.8, .4)) * torch.exp(r(-.15, .15, 3, 1, 1)); a = r(0, 6.283); q = torch.linspace(-1, 1, 256, device=d)
    x = x * (1 + r(0, .5) * (a.cos() * q[None, None, None, :] + a.sin() * q[None, None, :, None])); return (x + torch.randn_like(x) * r(0, .04)).clamp(0, 1)


def load(d, most=None):
    from PIL import Image
    T = [json.loads(l) for l in open(Path(d) / "truth.jsonl")][:most]; X = np.stack([np.asarray(Image.open(Path(d) / f"{t['i']:06d}.png")) for t in T]); P = np.array([[t["at"][n] for n in NAMES] for t in T])
    return torch.from_numpy(X).permute(0, 3, 1, 2), P, Camera(**json.load(open(Path(d) / "camera.json")))


def report(net, X, P, C, z, change=None):
    net.eval(); U = []
    with torch.inference_mode():
        for i in range(0, len(X), 64): x = X[i:i + 64].cuda().float(); U.append(net(change(x) if change else x / 255)[0].cpu().numpy())
    E = np.linalg.norm(C.place(np.concatenate(U), z[None].repeat(len(P), 0))[..., :2] - P[..., :2], axis=-1) * 1000; net.train(); return E


class Finder:
    def __init__(self, file, device="cuda"):
        q = torch.load(file, map_location=device, weights_only=True); self.net = Net().to(device).eval(); self.net.load_state_dict(q["net"]); self.C, self.z, self.dev = Camera(**q["camera"]), np.array(q["z"]), device

    @torch.inference_mode()
    def __call__(self, im):
        u, p = self.net(torch.from_numpy(np.array(im)).to(self.dev).permute(2, 0, 1)[None].float() / 255); x = self.C.place(u[0].cpu().numpy(), self.z); s = p[0].flatten(1).amax(1).cpu().numpy(); return {n: (*x[i], float(s[i])) for i, n in enumerate(NAMES)}


if __name__ == "__main__":
    X, P, C = load(sys.argv[2]); Y, Q, _ = load(sys.argv[3]); steps = int(sys.argv[5]) if len(sys.argv) > 5 else 3000; z = np.median(P[..., 2], 0); up = np.abs(P[..., 2] - z) < .01; print(len(X), "pictures,", len(Y), "to check; heights", z.round(4), "standing elsewhere", (~up).sum(0), flush=True)
    X = X.cuda(); u = torch.from_numpy(C.point(P)).float().cuda(); ok = torch.from_numpy(up).cuda(); torch.manual_seed(0); net = Net().cuda(); o = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4); L = torch.optim.lr_scheduler.OneCycleLR(o, 2e-3, total_steps=steps, pct_start=.1); t = time.time()
    g = (torch.arange(128, device="cuda") + .5) * 2 - .5; print(sum(p.numel() for p in net.parameters()), "weights")
    for i in range(steps):
        k = torch.randint(len(X), (32,), device="cuda"); x = X[k].float(); x = light(x) if i % 4 else x / 255
        with torch.autocast("cuda", torch.bfloat16): a, p = net(x)
        q = u[k]; w = torch.exp(-((g[None, None, None, :] - q[..., 0, None, None]) ** 2 + (g[None, None, :, None] - q[..., 1, None, None]) ** 2) / (2 * 3 ** 2)); w = w / w.sum((2, 3), keepdim=True).clamp_min(1e-9)
        loss = (((a - q).abs().sum(-1) - (w * (p + 1e-9).log()).sum((2, 3)) * .3) * ok[k]).mean(); o.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); o.step(); L.step()
        if (i + 1) % (steps // 4) == 0: E = report(net, Y, Q, C, z); print(f"step {i + 1}, {time.time() - t:.0f} s: error in mm, middle value {np.median(E, 0).round(1)}, 95 % below {np.quantile(E, .95, 0).round(1)}", flush=True)
    good = np.abs(Q[..., 2] - z) < .01
    for name, c in (("same light", None), ("other light", light)):
        E = report(net, Y, Q, C, z, c); print(name)
        for j, n in enumerate(NAMES): e = E[good[:, j], j]; print(f"  {n:<20} middle {np.median(e):5.1f} mm, 95 % below {np.quantile(e, .95):5.1f}, worst {e.max():6.1f}, under 10 mm {np.mean(e < 10):6.1%}  ({len(e)})")
    torch.save({"net": net.state_dict(), "camera": json.load(open(Path(sys.argv[2]) / "camera.json")), "z": z.tolist()}, sys.argv[4]); print("saved", sys.argv[4])
