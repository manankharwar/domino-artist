"""The SO-101 builds a planned run in simulation, then knocks over the first tile.

Motion: IK waypoints (feeder -> above target -> place -> lift), smooth joint-space moves.
The arm is driven kinematically and the tile in the gripper rides with it; once released,
every tile is a normal physics body.
"""
from __future__ import annotations

import numpy as np
import mujoco

from .planner import Plan, Domino
from .reach import Reach
from .sim import scene_xml, tilt, load

ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
GRIP_OPEN, GRIP_CLOSED = 0.55, 0.12
TRAVEL_Z = 0.10      # travel height (wrist allowed to tilt)
APPROACH = 0.022     # straight-down approach above the final grip height
FEEDER = (0.124, 0.147)
FEEDER_TOP = 0.03


class Builder:
    def __init__(self, plan: Plan, dom: Domino, frame_cb=None, fps=30):
        self.plan, self.dom = plan, dom
        self.m = load(scene_xml(plan, dom, with_arm=True, feeder=FEEDER), with_arm=True)
        self.d = mujoco.MjData(self.m)
        self.reach = Reach(self.m)
        self.qadr = np.array([self.m.joint(j).qposadr[0] for j in ARM])
        self.dadr = np.array([self.m.joint(j).dofadr[0] for j in ARM])
        self.gq = self.m.joint("gripper").qposadr[0]
        self.gd = self.m.joint("gripper").dofadr[0]
        self.site = self.m.site("gripperframe").id
        self.q = np.array([0.0, -1.2, 1.3, 1.2, 0.0])
        self.grip = GRIP_OPEN
        self.held = None
        self.frame_cb = frame_cb
        self.dt_frame = 1.0 / fps
        self.next_frame = 0.0
        self.grip_z = self.reach.grip_z
        self.status = ""
        self.trajectory = []          # (t, q[5], gripper) every 10 ms, replayable on a real or Cyberwave twin
        self._apply()
        mujoco.mj_forward(self.m, self.d)

    # ------------------------------------------------------------ low level
    def _tile_adr(self, i):
        j = self.m.body(f"d{i}").jntadr[0]
        return self.m.jnt_qposadr[j], self.m.jnt_dofadr[j]

    def _set_tile(self, i, pos, R):
        qa, da = self._tile_adr(i)
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, R.flatten())
        self.d.qpos[qa:qa + 3] = pos
        self.d.qpos[qa + 3:qa + 7] = quat
        self.d.qvel[da:da + 6] = 0

    def _apply(self):
        self.d.qpos[self.qadr] = self.q
        self.d.qvel[self.dadr] = 0
        self.d.qpos[self.gq] = self.grip
        self.d.qvel[self.gd] = 0
        if self.held is not None:
            mujoco.mj_kinematics(self.m, self.d)
            Rg = self.d.site_xmat[self.site].reshape(3, 3)
            # jaws close across the tile's width (perpendicular to the run), so the fingers
            # never reach into the 10 mm gaps between neighbouring tiles
            y_t = Rg[:, 1]
            z_t = -Rg[:, 0]
            x_t = np.cross(y_t, z_t)
            R = np.column_stack([x_t, y_t, z_t])
            pos = self.d.site_xpos[self.site] - z_t * (self.grip_z - self.dom.height / 2)
            self._set_tile(self.held, pos, R)

    def _step_for(self, seconds):
        n = max(1, int(seconds / self.m.opt.timestep))
        for _ in range(n):
            self._apply()
            mujoco.mj_step(self.m, self.d)
            if self.frame_cb and self.d.time >= self.next_frame:
                self.next_frame += self.dt_frame
                self._apply(); mujoco.mj_forward(self.m, self.d)
                self.frame_cb(self.m, self.d, self)

    def _move(self, q_target, seconds, grip=None):
        q0, g0 = self.q.copy(), self.grip
        dq = q_target - q0
        n = max(2, int(seconds / 0.01))
        for k in range(1, n + 1):
            s = 0.5 - 0.5 * np.cos(np.pi * k / n)          # smooth start and stop
            self.q = q0 + s * dq
            if grip is not None:
                self.grip = g0 + s * (grip - g0)
            self._step_for(0.01)
            self.trajectory.append((self.d.time, self.q.copy(), self.grip))

    def _ik(self, x, y, z, yaw, strict=True):
        """yaw is the tile's run direction; the gripper is turned 90 deg to grip across the width."""
        q, ok = self.reach.solve(x, y, yaw + np.pi / 2, z=z, strict=strict, q0=self.q if not strict else None)
        if not ok:
            raise RuntimeError(f"unreachable: {x:.3f} {y:.3f} {z:.3f}")
        # keep the wrist roll on the branch closest to where it is now
        for alt in (q[4] + np.pi, q[4] - np.pi):
            if abs(alt - self.q[4]) < abs(q[4] - self.q[4]) and -2.74 < alt < 2.84:
                q[4] = alt
        return q

    def _collide(self, i, on):
        g = self.m.body(f"d{i}").geomadr[0]
        self.m.geom_contype[g] = 2 if on else 0
        self.m.geom_conaffinity[g] = 2 if on else 0

    # ------------------------------------------------------------ actions
    def place(self, i, speed=1.0):
        x, y, yaw = self.plan.poses[i]
        fx, fy = FEEDER
        fz = FEEDER_TOP + self.grip_z
        feed_yaw = np.arctan2(fy, fx)
        # a fresh tile appears standing on the feeder
        R0 = np.array([[np.cos(feed_yaw), -np.sin(feed_yaw), 0], [np.sin(feed_yaw), np.cos(feed_yaw), 0], [0, 0, 1]])
        self._set_tile(i, np.array([fx, fy, FEEDER_TOP + self.dom.height / 2 + 1e-4]), R0)
        T = lambda s: s / speed
        self._move(self._ik(fx, fy, fz + APPROACH, feed_yaw), T(0.6), grip=GRIP_OPEN)
        self._move(self._ik(fx, fy, fz, feed_yaw), T(0.35))
        self._move(self.q, T(0.15), grip=GRIP_CLOSED)
        self.held = i
        self._collide(i, False)
        self._move(self._ik(fx, fy, fz + APPROACH, feed_yaw), T(0.3))
        self._move(self._ik(fx, fy, TRAVEL_Z, feed_yaw, strict=False), T(0.35))
        self._move(self._ik(x, y, TRAVEL_Z, yaw, strict=False), T(0.7))
        self._move(self._ik(x, y, self.grip_z + APPROACH, yaw), T(0.35))
        self._move(self._ik(x, y, self.grip_z + 0.0015, yaw), T(0.35))
        # release: put the tile exactly where the plan says, standing
        self.held = None
        R = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
        self._set_tile(i, np.array([x, y, self.dom.height / 2 + 1e-4]), R)
        self._collide(i, True)
        self._move(self.q, T(0.15), grip=GRIP_OPEN)
        self._move(self._ik(x, y, self.grip_z + APPROACH, yaw), T(0.3))

    def build(self, speed_fn=lambda n: 1.0, status_fn=None):
        for n, i in enumerate(self.plan.build_order):
            self.status = status_fn(n, i) if status_fn else ""
            self.place(i, speed=speed_fn(n))

    def tap_first(self):
        """Arm moves behind tile 0 and flicks it along the path."""
        x, y, yaw = self.plan.poses[0]
        back = np.array([x, y]) - 0.02 * np.array([np.cos(yaw), np.sin(yaw)])
        self._move(self._ik(back[0], back[1], TRAVEL_Z, yaw, strict=False), 0.8, grip=GRIP_CLOSED)
        self._move(self._ik(back[0], back[1], self.grip_z + 0.012, yaw), 0.5)
        tip = np.array([x, y]) - 0.008 * np.array([np.cos(yaw), np.sin(yaw)])
        self._move(self._ik(tip[0], tip[1], self.grip_z + 0.012, yaw), 0.12)
        b = self.m.body("d0").id
        self.d.xfrc_applied[b, 3:] = self.d.xmat[b].reshape(3, 3)[:, 1] * 4e-4
        self._step_for(0.08)
        self.d.xfrc_applied[b, :] = 0
        self._move(self._ik(back[0], back[1], TRAVEL_Z, yaw, strict=False), 0.6)

    def watch(self, seconds):
        self._step_for(seconds)

    def fallen(self):
        return np.array([tilt(self.d, self.m, i) > 30 for i in range(len(self.plan.poses))])
