"""Training pictures for finder.py: the libero_goal scene with every loose object moved by 0 to 15 cm and the hand somewhere above the table; the picture of the
fixed camera and the true places.

    python make_pictures.py train 0 4000 16 17 18 19 20         # folder, first number, how many, start scenes to begin from
"""
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from scene import STILL, Scene, fixed_picture, task_and_starts


def move_objects(env, cm, seed):
    """Moves every loose object by the same distance, each in its own random direction, with 1 cm of room to everything but the table."""
    sim, rng = env.sim, np.random.default_rng(1000 + seed); m, d = sim.model, sim.data
    root = np.asarray(m._model.body_rootid)[np.asarray(m._model.geom_bodyid)]
    thing = lambda b: not any(x in (m.body_id2name(b) or "") for x in ("table", "floor"))                                           # noqa: E731
    for name, obj in env.env.objects_dict.items():
        q = m.get_joint_qpos_addr(obj.joints[0])[0]; was = d.qpos[q:q + 2].copy(); mine = m._model.body_rootid[env.env.obj_body_id[name]]
        for _ in range(200):
            w = rng.uniform(0, 2 * np.pi); to = was + cm / 100 * np.array([np.cos(w), np.sin(w)]); free = True
            for room in ((0, 0), (.01, 0), (-.01, 0), (0, .01), (0, -.01)):
                d.qpos[q:q + 2] = to + room; mujoco.mj_kinematics(m._model, d._data); mujoco.mj_collision(m._model, d._data)
                if any((a == mine) != (b == mine) and thing(b if a == mine else a) for a, b in root[d._data.contact.geom]):
                    free = False; break
            d.qpos[q:q + 2] = to
            if free:
                break
        else:
            raise RuntimeError(f"no room for {name}")
    sim.forward()


if __name__ == "__main__":
    out, first, count, starts = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), [int(x) for x in sys.argv[4:]]
    out.mkdir(parents=True, exist_ok=True); states = [task_and_starts("libero_goal", t)[1] for t in range(10)]
    env = Scene(task=6, horizon=10**7).env; env.seed(0); env.reset(); sim = env.sim; c = sim.model.camera_name2id("agentview"); n = 0
    (out / "camera.json").write_text(json.dumps({"pos": sim.data.cam_xpos[c].tolist(), "mat": sim.data.cam_xmat[c].tolist(), "fovy": float(sim.model.cam_fovy[c]), "size": 256}))
    with open(out / "truth.jsonl", "a") as f:
        for i in range(first, first + count):
            r = np.random.default_rng(700000 + i); env.set_init_state(states[int(r.integers(10))][starts[int(r.integers(len(starts)))]])
            for _ in range(6):
                env.step(STILL)
            try:
                move_objects(env, float(r.uniform(0, 15)), 700000 + i)
            except RuntimeError:
                continue
            a = [*r.uniform(-1, 1, 2), r.uniform(-.6, .8), 0, 0, r.uniform(-.5, .5), -1] if r.random() < .6 else STILL              # the hand is not always at its starting place
            for _ in range(8):
                o, *_ = env.step(a)
            at = {k: sim.data.body_xpos[env.env.obj_body_id[k]].round(5).tolist() for k in env.env.objects_dict}
            Image.fromarray(fixed_picture(o)).save(out / f"{i:06d}.png"); f.write(json.dumps({"i": i, "hand": o["robot0_eef_pos"].round(4).tolist(), "at": at}) + "\n"); f.flush(); n += 1
    env.close(); print(n, "pictures")
