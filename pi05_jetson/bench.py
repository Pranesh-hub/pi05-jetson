"""How long does one answer take?     python bench.py --model model [--tokenizer FOLDER] [--pictures 2]
            python bench.py --made-up          without the 7.5 GB model, with random weights
The pictures are drawn: only the time means something."""
import argparse
from pathlib import Path

import numpy as np
import torch

from policy import Policy

ap = argparse.ArgumentParser(); ap.add_argument("--model", default=str(Path(__file__).resolve().parent / "model")); ap.add_argument("--tokenizer"); ap.add_argument("--made-up", action="store_true"); ap.add_argument("--pictures", type=int, default=2); ap.add_argument("--answers", type=int, default=200); a = ap.parse_args()
p = Policy(a.model, a.tokenizer, made_up=a.made_up); rng = np.random.default_rng(0)
y, x = np.mgrid[:256, :256]; im = np.stack([np.stack([110 + 20 * np.sin(x / 90 + i), 90 + y / 12, 70 + x / 16], -1) for i in range(a.pictures)]).astype(np.uint8)      # a plain table ...
for i in range(a.pictures):
    for _ in range(12): u, v = rng.integers(0, 216, 2); im[i, u:u + 40, v:v + 40] = rng.integers(0, 255, (40, 40, 3)) // 2 + rng.integers(0, 127, 3)      # ... with colourful things on it
T = [p(im, p.state_mean, "put the bowl on the plate", k)[1]["total"] for k in range(a.answers + 10)][10:]
P = [p(im, p.state_mean, "put the bowl on the plate", k, profile=True)[1] for k in range(20)]; m = {k: float(np.median([q[k] for q in P])) for k in P[0]}
print(f"{torch.cuda.get_device_name()}, {a.pictures} pictures, {p.r.S} tokens, {a.answers} answers: median {np.median(T):.1f} ms, 99 % below {np.quantile(T, .99):.1f}, slowest {max(T):.1f}")
print(f"measured part by part: vision + text {m['vision + text']:.1f}, backbone {m['backbone'] - m['vision + text']:.1f}, action expert {m['total'] - m['backbone']:.1f} ms")
