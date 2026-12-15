"""Replay a planned build on a Cyberwave SO-101 twin.

    pip install cyberwave
    export CYBERWAVE_API_KEY=...            # Profile -> Access in the Cyberwave dashboard
    python -m domino_artist.cyberwave_bridge heart --mode playground --twin-id <SO-101 twin id>

Modes (Cyberwave's `cw.affect`):
  playground  free kinematic browser sim, good for checking the motion on the twin
  simulation  Cyberwave's MuJoCo run for the environment (billable)
  live        the physical SO-101 through Cyberwave Edge

STATUS: written against the documented SDK (cw.twin, robot.joints.set); not yet run against a
live account. Before going live, check joint signs/zeros with JOINT_SIGN / JOINT_OFFSET below:
the Menagerie model and the twin may not share the same zero pose.
"""
from __future__ import annotations

import argparse
import time

import numpy as np

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
# Cyberwave's SO-101 twin names its joints _1.._6, base to gripper
TWIN_NAME = {"shoulder_pan": "_1", "shoulder_lift": "_2", "elbow_flex": "_3",
             "wrist_flex": "_4", "wrist_roll": "_5", "gripper": "_6"}
JOINT_SIGN = {j: 1.0 for j in JOINTS + ["gripper"]}
JOINT_OFFSET = {j: 0.0 for j in JOINTS + ["gripper"]}
# Offsets are set from --match A/B/C screenshots taken in Simulate (Playground) mode.


# reference poses (radians) used to line up the twin with the MuJoCo model
MATCH_POSES = {
    "A": ([0.0, 0.0, 0.0, 0.0, 0.0], 0.0),              # all zero
    "B": ([0.0, 0.0, 1.5708, 0.0, 0.0], 0.0),           # elbow +90 only
    "C": ([0.8, -0.3, 0.6, 1.3, 0.0], 0.5),             # a working pose: reaching down to the arm's right
}


def to_twin(name, value):
    return JOINT_SIGN[name] * value + JOINT_OFFSET[name]


def send(robot, name, value):
    robot.joints.set(TWIN_NAME[name], float(to_twin(name, value)))


def replay(trajectory, robot, rate_hz=20.0, speed=1.0, max_seconds=None):
    """Send the joint trajectory recorded by Builder to the twin, downsampled to rate_hz."""
    period = 1.0 / rate_hz
    t0_sim, t0 = trajectory[0][0], time.monotonic()
    last = -1e9
    for t, q, g in trajectory:
        if max_seconds is not None and t - t0_sim > max_seconds:
            break
        if t - last < period * speed:
            continue
        last = t
        wait = (t - t0_sim) / speed - (time.monotonic() - t0)
        if wait > 0:
            time.sleep(wait)
        for name, v in zip(JOINTS, q):
            send(robot, name, v)
        send(robot, "gripper", g)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("shape", default="heart", nargs="?")
    ap.add_argument("--mode", default="playground", choices=["playground", "simulation", "live"])
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--seconds", type=float, default=None, help="only replay the first N seconds (quick test)")
    ap.add_argument("--zero", action="store_true", help="just put every joint at 0 and exit (to compare poses)")
    ap.add_argument("--pose-test", action="store_true", help="move one joint at a time and say what you should see")
    ap.add_argument("--match", choices=["A", "B", "C"], help="send reference pose A/B/C; compare with media/match_A.png etc.")
    ap.add_argument("--twin-id", default=None, help="UUID or slug of the SO-101 twin already in your environment")
    ap.add_argument("--env-id", default=None, help="environment UUID (else CYBERWAVE_ENVIRONMENT_ID)")
    a = ap.parse_args()

    from cyberwave import Cyberwave
    from .planner import plan_shape, Domino
    from .build import Builder

    tile = Domino(height=0.030, width=0.015, thick=0.005)
    plan = plan_shape(a.shape, dom=tile, size=0.12, rotate=np.pi)
    b = Builder(plan, tile)           # plans the motion in local MuJoCo first
    b.build()

    cw = Cyberwave()
    if a.twin_id:
        robot = cw.twin(twin_id=a.twin_id)          # use the arm that's already in the scene
    elif a.env_id:
        robot = cw.twin("the-robot-studio/so101", environment_id=a.env_id)
    else:
        robot = cw.twin("the-robot-studio/so101")
    if a.env_id:
        cw.affect(a.mode, environment_id=a.env_id)    # "simulation" needs the environment to start MuJoCo
    else:
        cw.affect(a.mode)
    print("twin joints:", robot.joints.list())
    if a.match:
        q, g = MATCH_POSES[a.match]
        for name, v in zip(JOINTS, q):
            send(robot, name, v)
        send(robot, "gripper", g)
        print(f"pose {a.match} sent: compare with media/match_{a.match}.png")
        return
    if a.pose_test:
        import time as _t
        checks = [
            (None, 0.0, "ZERO: upper arm straight up, forearm straight forward, gripper pointing forward"),
            ("shoulder_pan", 0.5, "_1 +29 deg: the whole arm swings to the ROBOT'S RIGHT"),
            ("shoulder_lift", 0.5, "_2 +29 deg: the upper arm tips FORWARD, gripper goes DOWN"),
            ("elbow_flex", 0.5, "_3 +29 deg: the forearm bends DOWN"),
            ("wrist_flex", 0.5, "_4 +29 deg: the gripper tilts DOWN"),
            ("wrist_roll", 0.8, "_5 +46 deg: the gripper ROTATES about its own axis"),
            ("gripper", 0.8, "_6 +46 deg: the gripper OPENS"),
        ]
        for name, val, say in checks:
            for j in JOINTS + ["gripper"]:
                send(robot, j, val if j == name else 0.0)
            print(say)
            _t.sleep(4)
        for j in JOINTS + ["gripper"]:
            send(robot, j, 0.0)
        print("done: tell Claude which lines did NOT match")
        return
    if a.zero:
        for name in JOINTS + ["gripper"]:
            send(robot, name, 0.0)
        print("all joints at 0: compare with media/so101_zero.png")
        return
    print(f"replaying {len(b.trajectory)} waypoints on the twin ({a.mode})")
    replay(b.trajectory, robot, speed=a.speed, max_seconds=a.seconds)


if __name__ == "__main__":
    main()
