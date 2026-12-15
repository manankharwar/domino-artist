"""SO-101 kinematics helpers on top of the MuJoCo Menagerie model.

The arm is 5-DOF plus a gripper. For top-down placement the tool axis points
straight down, and with a vertical tool axis the wrist roll sets the yaw freely,
so 5 joints are enough for "position + point down + yaw".
"""
from __future__ import annotations

import numpy as np
import mujoco

ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]


def down_rotation(yaw: float) -> np.ndarray:
    """Target rotation for the gripper site: x (tool axis) points down, y follows yaw."""
    x = np.array([0.0, 0.0, -1.0])
    y = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    z = np.cross(x, y)
    return np.column_stack([x, y, z])


def _rot_err(R: np.ndarray, Rd: np.ndarray) -> np.ndarray:
    """Orientation error as a rotation vector (world frame)."""
    Re = Rd @ R.T
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, Re.flatten())
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, q, 1.0)
    return v


class SO101IK:
    def __init__(self, model: mujoco.MjModel, site: str = "gripperframe"):
        self.m = model
        self.d = mujoco.MjData(model)
        self.site = model.site(site).id
        self.qadr = np.array([model.joint(j).qposadr[0] for j in ARM_JOINTS])
        self.dadr = np.array([model.joint(j).dofadr[0] for j in ARM_JOINTS])
        self.lo = np.array([model.joint(j).range[0] for j in ARM_JOINTS])
        self.hi = np.array([model.joint(j).range[1] for j in ARM_JOINTS])

    def fk(self, q: np.ndarray):
        self.d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()

    def solve(self, pos, yaw, q0=None, iters=300, w_rot=0.15, tol=(1e-3, 2e-2)):
        """Damped least squares. Returns (q, pos_err_m, rot_err_rad)."""
        Rd = down_rotation(yaw)
        q = np.array(q0 if q0 is not None else [0.0, -0.6, 0.9, 1.2, 0.0], float)
        jp = np.zeros((3, self.m.nv))
        jr = np.zeros((3, self.m.nv))
        lam = 1e-3
        for _ in range(iters):
            p, R = self.fk(q)
            ep = np.asarray(pos) - p
            er = _rot_err(R, Rd)
            if np.linalg.norm(ep) < tol[0] and np.linalg.norm(er) < tol[1]:
                break
            mujoco.mj_jacSite(self.m, self.d, jp, jr, self.site)
            J = np.vstack([jp[:, self.dadr], w_rot * jr[:, self.dadr]])
            e = np.concatenate([ep, w_rot * er])
            dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6), e)
            q = np.clip(q + np.clip(dq, -0.2, 0.2), self.lo, self.hi)
        p, R = self.fk(q)
        return q, float(np.linalg.norm(np.asarray(pos) - p)), float(np.linalg.norm(_rot_err(R, Rd)))
