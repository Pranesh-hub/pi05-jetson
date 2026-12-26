"""Place in the room <-> point in the picture, for a fixed camera whose position is known. Picture as the model sees it (turned by 180 degrees)."""
import numpy as np


class Camera:
    def __init__(self, pos, mat, fovy, size=256):
        self.p, self.R, self.n = np.array(pos, float), np.array(mat, float).reshape(3, 3), size; self.f = size / 2 / np.tan(np.radians(fovy) / 2)

    def point(self, x):
        """(..., 3) m -> (..., 2) picture points (right, down)"""
        q = (np.asarray(x, float) - self.p) @ self.R; u, v = self.n / 2 + self.f * q[..., 0] / -q[..., 2], self.n / 2 - self.f * q[..., 1] / -q[..., 2]; return np.stack([u, v], -1) - .5 if not self.turned else np.stack([self.n - u, v], -1) - .5

    turned = True                                                                         # raw picture upside down, then both axes reversed: left and right are swapped

    def place(self, uv, z):
        """(..., 2) picture points and the height z -> (..., 3) m: where the line of sight reaches this height"""
        uv = np.asarray(uv, float) + .5; u, v = self.n - uv[..., 0] if self.turned else uv[..., 0], uv[..., 1]
        d = np.stack([(u - self.n / 2) / self.f, -(v - self.n / 2) / self.f, -np.ones_like(u)], -1) @ self.R.T; return self.p + d * ((np.asarray(z) - self.p[2]) / d[..., 2])[..., None]
