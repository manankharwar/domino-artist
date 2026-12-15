"""Reachability check: can the SO-101 put a domino at (x, y, yaw) gripper-down?"""
from __future__ import annotations

import numpy as np
import mujoco

from .so101 import SO101IK

# A domino is symmetric, so yaw and yaw + pi are the same placement.
# The gripper closes across the tile's width, i.e. the gripper y-axis is perpendicular to the run.
GRIP_Z = 0.020   # gripper site height when the domino's base touches the table (tile 30 mm tall)


class Reach:
    def __init__(self, model: mujoco.MjModel, grip_z: float = GRIP_Z):
        self.ik = SO101IK(model)
        self.grip_z = grip_z
        self.cache: dict = {}

    def solve(self, x, y, yaw, z=None, strict=True, q0=None):
        """strict: gripper must point straight down. Not strict: only position matters
        (used for travel moves, where the wrist may tilt to reach higher)."""
        z = self.grip_z if z is None else z
        best = None
        for flip in (0.0, np.pi):
            seed = q0 if q0 is not None else [np.arctan2(y, x - 0.0388), -0.3, 0.6, 1.3, 0.0]
            if strict:
                q, ep, er = self.ik.solve([x, y, z], yaw + flip, q0=seed)
            else:
                q, ep, er = self.ik.solve([x, y, z], yaw + flip, q0=seed, w_rot=0.01, tol=(1e-3, 10.0))
                er = 0.0
            score = ep + 0.05 * er
            if best is None or score < best[0]:
                best = (score, q, ep, er, flip)
        _, q, ep, er, flip = best
        return q, ep < 2e-3 and er < 3e-2

    def __call__(self, pose) -> bool:
        key = tuple(np.round(pose, 4))
        if key not in self.cache:
            x, y, yaw = pose
            # the gripper turns 90 deg to the run so it grips the tile across its width
            self.cache[key] = self.solve(x, y, yaw + np.pi / 2)[1]
        return self.cache[key]
