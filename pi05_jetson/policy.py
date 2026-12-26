"""pi0.5 in the robot's own units.

    p = Policy("model")
    actions, ms = p(images, state, "put the bowl on the plate", seed=0)     # images (N, H, W, 3) uint8, state (8,) -> actions (50, 7)

The scaling numbers come from the checkpoint's own processor files (mean and standard deviation, as in lerobot/pi05_libero_finetuned_v044)."""
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from pipeline import Runner
from weights import SafeTensors

NODES = {10: None, 5: (0, 3, 6, 8, 9), 4: (0, 4, 8, 9)}                                   # which of the 10 denoising steps are worked out


def prepare_images(x: np.ndarray) -> torch.Tensor:
    """uint8 (N, H, W, 3) -> (N, 3, 224, 224) in -1..1, black bars if not square. Same steps as LeRobot: 0..1, bilinear, then to -1..1."""
    t = torch.from_numpy(np.array(x)).to("cuda").permute(0, 3, 1, 2).float() / 255
    h, w = t.shape[2:]
    if (h, w) != (224, 224):
        r = max(w / 224, h / 224)
        nh, nw = int(h / r), int(w / r)
        t = F.interpolate(t, size=(nh, nw), mode="bilinear", align_corners=False).clamp(0, 1)
        a, b = (224 - nh) // 2, (224 - nw) // 2
        t = F.pad(t, (b, 224 - nw - b, a, 224 - nh - a))
    return t * 2 - 1


class Policy:
    def __init__(self, folder, tokenizer=None, compress=True, steps=10, pairs=True, state_numbers=32, rounded_rope=False, log=print, made_up=False):
        """compress: fewer tokens for plain surfaces. pairs: two denoising steps share one load of the weights (faster, movements change by about 0.002).
        state_numbers: LeRobot v0.4.4 fills the state up to 32 numbers in the prompt, newer versions do not (0).
        made_up: random weights, no files needed, only for measuring the speed."""
        folder = Path(folder); os.environ["PI05_MODEL"] = str(folder)
        if made_up:
            from made_up import NORMAL as n
        else:
            a, b = SafeTensors(folder / "policy_preprocessor_step_2_normalizer_processor.safetensors"), SafeTensors(folder / "policy_postprocessor_step_0_unnormalizer_processor.safetensors")
            n = {k: s.tensor(k, torch.float32).numpy() for s, k in ((a, "observation.state.mean"), (a, "observation.state.std"), (b, "action.mean"), (b, "action.std"))}
        self.state_mean, self.state_std, self.action_mean, self.action_std = n["observation.state.mean"], n["observation.state.std"], n["action.mean"], n["action.std"]
        self.pad = state_numbers
        self.r = Runner(folder, tokenizer, compress, 10, NODES[steps], rounded_rope, log, made_up)
        if not pairs:
            self.r.expert.groups = None
        self.extra = None
        self(np.full((2, 256, 256, 3), 90, np.uint8), self.state_mean, "warm up", 0)
        self.new_task()

    def new_task(self):
        """Forget where the last task was. The next answer looks at all picture tokens."""
        self.r.roi = self.r.roi_task = None

    def state(self, s):
        n = (np.asarray(s, np.float32) - self.state_mean) / (self.state_std + 1e-8)
        return np.pad(n, (0, max(0, self.pad - len(n)))).astype(np.float32)

    def __call__(self, images, state, task, seed=None, profile=False, votes=1):
        g = None if seed is None else torch.Generator("cuda").manual_seed(int(seed))
        noise = lambda: torch.randn(1, 50, 32, device="cuda", generator=g)                 # noqa: E731    drawn while the vision encoder runs
        if votes > 1:
            noise = noise()
        more = [torch.randn(1, 50, 32, device="cuda", generator=g) for _ in range(votes - 1)]                          # further opinions from the same look
        out, ms = self.r.act(prepare_images(images), task, self.state(state), noise, profile=profile, more=more)
        real = lambda x: x[0, :, :len(self.action_mean)].numpy() * self.action_std + self.action_mean                  # noqa: E731
        self.extra = np.stack([real(q) for q in self.r.extra]).astype(np.float32) if more else None
        return real(out), ms
