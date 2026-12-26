"""An object on a belt in the LIBERO simulator: it starts on one side of its usual place, runs through it in a straight line and on to the other side,
and never comes back. It stops moving on its own as soon as the fingers hold it."""
import mujoco
import numpy as np


class Belt:
    def __init__(self, env, name, speed, side=14, seed=0, least=16):
        """speed in cm/s. side: at most so many cm before and behind the usual place, shorter if there is no room; together at least `least`."""
        sim = env.sim; m, d = sim.model, sim.data; self.env, self.name, self.d, self.speed = env, name, d, speed / 100
        joint = env.env.objects_dict[name].joints[0]; self.q, self.w = m.get_joint_qpos_addr(joint)[0], m.get_joint_qvel_addr(joint)[0]
        self.home, self.dt, self.t = d.qpos[self.q:self.q + 3].copy(), float(m._model.opt.timestep), 0.0
        self.on, self.held, self.caught, self.end = speed > 0, 0, None, None  # caught: step in which it was held and lifted;  end: step in which the belt was over
        root = np.asarray(m._model.body_rootid)[np.asarray(m._model.geom_bodyid)]; mine = m._model.body_rootid[env.env.obj_body_id[name]]
        thing = lambda b: not any(x in (m.body_id2name(b) or "") for x in ("table", "floor"))                                       # noqa: E731

        def free(p):
            """nothing but the table touches the object at this place"""
            d.qpos[self.q:self.q + 2] = p; mujoco.mj_kinematics(m._model, d._data); mujoco.mj_collision(m._model, d._data)
            return not any((a == mine) != (b == mine) and thing(b if a == mine else a) for a, b in root[d._data.contact.geom])

        keep, ways = d.qpos.copy(), []
        for angle in np.random.default_rng(5000 + seed).permutation(np.arange(0, 360, 10)):              # every direction: how far is the way free on both sides?
            u = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))]); n = [0, 0]
            for i, sign in enumerate((-1, 1)):
                while n[i] < side and free(self.home[:2] + sign * (n[i] + 1) / 100 * u):
                    n[i] += 1
            ways.append((sum(n) if min(n) >= 4 else 0, n, u))
        d.qpos[:] = keep; best = max(w[0] for w in ways)
        if best < least:
            sim.forward(); raise RuntimeError(f"no room for a belt: {best} cm")
        _, n, self.u = next(w for w in ways if w[0] == best); self.before, self.behind = n[0] / 100, n[1] / 100     # the first of the longest: always the same for the same start
        d.qpos[self.q:self.q + 2] = self.home[:2] - self.before * self.u; sim.forward(); step = sim.step

        def driven(*a, **k):
            self._drive(); return step(*a, **k)
        sim.step = driven

    def place(self):
        return self.d.qpos[self.q:self.q + 3].copy()

    def _drive(self):
        """in every step of the physics (2 ms)"""
        if not self.on or self.held or self.caught is not None:
            return
        self.t += self.dt; s = -self.before + self.speed * self.t
        if s >= self.behind:
            self.on = False; self.d.qvel[self.w:self.w + 2] = 0; return
        gap = self.home[:2] + s * self.u - self.d.qpos[self.q:self.q + 2]
        self.d.qvel[self.w:self.w + 2] = self.speed * self.u + 5 * gap * min(1, .01 / max(np.linalg.norm(gap), 1e-9))

    def after(self, step):
        """once per step of the arm"""
        e = self.env.env; grasp = bool(e._check_grasp(gripper=e.robots[0].gripper, object_geoms=e.objects_dict[self.name])); self.held = 5 if grasp else max(0, self.held - 1)
        if grasp and self.caught is None and self.place()[2] - self.home[2] > .05:
            self.caught = step
        if not self.on and self.end is None:
            self.end = step
