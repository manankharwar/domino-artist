"""MuJoCo scenes: a physics topple check, and the SO-101 building the run.

Collision bits: dominoes only touch each other and the table (contype/conaffinity 2),
so in the build animation the arm is moved kinematically and can't knock tiles over.
The topple check itself is plain rigid-body physics.
"""
from __future__ import annotations

import os
import numpy as np
import mujoco

from .planner import Plan, Domino

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "..", "assets", "so101")

PLA_DENSITY = 1240.0


def scene_xml(plan: Plan, dom: Domino, with_arm: bool, feeder=(0.12, 0.17), park=True) -> str:
    hx, hy, hz = dom.thick / 2, dom.width / 2, dom.height / 2
    bodies = []
    for i, (x, y, yaw) in enumerate(plan.poses):
        if park and with_arm:
            # start every tile out of sight; the build script moves them in one by one
            x, y, yaw = 2.0 + 0.05 * (i % 20), 2.0 + 0.05 * (i // 20), 0.0
        q = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        col = "0.78 0.06 0.18 1" if i in plan.firebreaks else ("0.88 0.54 0.18 1" if plan.is_connector[i] else "0.96 0.95 0.92 1")
        if i == 0:
            col = "0.13 0.55 0.85 1"
        bodies.append(
            f'<body name="d{i}" pos="{x} {y} {hz + 1e-4}" quat="{q[0]} {q[1]} {q[2]} {q[3]}">'
            f'<freejoint/><geom type="box" size="{hx} {hy} {hz}" density="{PLA_DENSITY}" rgba="{col}" '
            f'contype="2" conaffinity="2" friction="0.35 0.005 0.0001" solref="0.004 1"/></body>')
    arm = '<include file="so101.xml"/>' if with_arm else ""
    feeder_geom = ""
    if with_arm:
        fx, fy = feeder
        feeder_geom = (f'<body name="feeder" pos="{fx} {fy} 0.02"><geom type="box" size="0.022 0.022 0.02" '
                       f'rgba="0.25 0.28 0.32 1" contype="0" conaffinity="0"/></body>')
    return f"""
<mujoco model="domino_artist">
  {arm}
  <option timestep="0.0005" integrator="implicitfast" cone="elliptic" impratio="10"/>
  <visual><headlight diffuse="0.35 0.35 0.35" ambient="0.25 0.25 0.25"/><quality shadowsize="4096"/>
    <global offwidth="1920" offheight="1080"/></visual>
  <asset>
    
    <material name="table" rgba="0.62 0.60 0.57 1" reflectance="0.0"/>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.16 0.18 0.22" rgb2="0.05 0.05 0.07" width="512" height="512"/>
  </asset>
  <worldbody>
    <light pos="0.3 -0.3 1.2" dir="-0.2 0.2 -1" directional="false" diffuse="0.55 0.55 0.55" castshadow="true"/>
    <light pos="-0.4 0.4 1.0" dir="0.3 -0.3 -1" diffuse="0.3 0.3 0.35" castshadow="false"/>
    <geom name="table" type="plane" size="1 1 0.05" material="table" contype="1" conaffinity="3" friction="0.5 0.005 0.0001"/>
    {feeder_geom}
    {''.join(bodies)}
  </worldbody>
</mujoco>"""


def tilt(d: mujoco.MjData, m: mujoco.MjModel, i: int) -> float:
    R = d.xmat[m.body(f"d{i}").id].reshape(3, 3)
    return float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))


def push_first(m, d, plan: Plan, seconds=0.08, torque=4e-4):
    """A finger flick: torque domino 0 forward about its own y axis for a moment."""
    b = m.body("d0").id
    axis = d.xmat[b].reshape(3, 3)[:, 1]
    d.xfrc_applied[b, 3:] = axis * torque
    t_end = d.time + seconds
    while d.time < t_end:
        mujoco.mj_step(m, d)
    d.xfrc_applied[b, :] = 0


def topple_check(plan: Plan, dom: Domino, seconds=6.0, record=None):
    """Push the first tile and report which ones fell. `record(m, d, t)` is called every 1/60 s."""
    m = mujoco.MjModel.from_xml_string(scene_xml(plan, dom, with_arm=False))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    for _ in range(400):            # let everything settle
        mujoco.mj_step(m, d)
    push_first(m, d, plan)
    n = len(plan.poses)
    fell_at = np.full(n, np.nan)
    steps = int(seconds / m.opt.timestep)
    every = int(1 / 60 / m.opt.timestep)
    for k in range(steps):
        mujoco.mj_step(m, d)
        if k % 40 == 0:
            for i in range(n):
                if np.isnan(fell_at[i]) and tilt(d, m, i) > 30:
                    fell_at[i] = d.time
        if record and k % every == 0:
            record(m, d, d.time)
    fallen = ~np.isnan(fell_at)
    first_standing = int(np.argmin(fallen)) if not fallen.all() else None
    return fallen, fell_at, first_standing


def load(xml: str, with_arm: bool) -> mujoco.MjModel:
    """Meshes resolve relative to the model file, so arm scenes are written next to so101.xml."""
    if not with_arm:
        return mujoco.MjModel.from_xml_string(xml)
    path = os.path.join(ASSETS, "_scene.xml")
    with open(path, "w") as f:
        f.write(xml)
    return mujoco.MjModel.from_xml_path(path)
