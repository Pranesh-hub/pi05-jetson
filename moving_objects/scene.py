"""The LIBERO simulator, as pi0.5 needs it."""
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np                                                            # noqa: E402
import torch                                                                  # noqa: E402
from libero.libero import benchmark, get_libero_path                          # noqa: E402
from libero.libero.envs import OffScreenRenderEnv                             # noqa: E402

STILL = [0, 0, 0, 0, 0, 0, -1]


def task_and_starts(suite, number):
    t = benchmark.get_benchmark_dict()[suite]().get_task(number)
    return t, torch.load(Path(get_libero_path("init_states")) / t.problem_folder / t.init_states_file, weights_only=False)


class Scene:
    def __init__(self, suite="libero_goal", task=8, horizon=1000):
        t, self.starts = task_and_starts(suite, task); self.text = t.language
        self.env = OffScreenRenderEnv(bddl_file_name=str(Path(get_libero_path("bddl_files")) / t.problem_folder / t.bddl_file), camera_heights=256, camera_widths=256, control_freq=20, horizon=horizon)

    def begin(self, start):
        self.env.seed(start); self.env.reset(); self.env.set_init_state(self.starts[start % len(self.starts)])
        for _ in range(10):                                                   # the objects fall onto the table
            o, *_ = self.env.step(STILL)
        return o


def fixed_picture(o):
    return o["agentview_image"][::-1, ::-1]


def look(o):
    """what pi0.5 gets: both pictures turned by 180 degrees; place of the hand, its rotation as axis times angle, both fingers"""
    x, y, z, w = o["robot0_eef_quat"]; w = float(np.clip(w, -1, 1)); s = np.sqrt(max(0.0, 1 - w * w))
    turn = np.zeros(3) if s < 1e-10 else np.array([x, y, z]) / s * 2 * np.arccos(w)
    return np.stack([fixed_picture(o), o["robot0_eye_in_hand_image"][::-1, ::-1]]), np.concatenate([o["robot0_eef_pos"], turn, o["robot0_gripper_qpos"]]).astype(np.float32)
