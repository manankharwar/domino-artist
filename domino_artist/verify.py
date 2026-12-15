"""Plan -> simulate the topple -> if the wave stops, re-plan softer -> simulate again.

Each failed round makes the plan more forgiving: bigger corner radius and tighter spacing on
bends; if the wave still dies at one spot, add tiles right there.
"""
from __future__ import annotations

from .planner import Plan, Domino, insert_before
from .sim import topple_check

LEVELS = [  # (corner_scale, base_ratio, min_ratio)
    (1.2, 0.62, 0.45),
    (2.0, 0.58, 0.40),
    (3.0, 0.55, 0.36),
    (4.0, 0.52, 0.33),
]


def verify_and_repair(replan, dom: Domino, log=print):
    """replan(corner_scale, base_ratio, min_ratio) -> Plan."""
    history, plan, stop = [], None, None
    for r, (cs, br, mr) in enumerate(LEVELS, 1):
        plan = replan(cs, br, mr)
        fallen, _, stop = topple_check(plan, dom)
        history.append((len(plan.poses), int(fallen.sum()), stop))
        if stop is None:
            log(f"check {r}: all {len(plan.poses)} fall -> ship it")
            plan.notes.append(f"physics check passed in round {r}")
            return plan, history
        log(f"check {r}: wave stops at #{stop} ({int(fallen.sum())}/{len(plan.poses)} fell) -> softer corners, tighter bends")
    # last resort: patch the exact spot
    for extra in range(2):
        plan = insert_before(plan, [stop, stop + 1])
        fallen, _, stop = topple_check(plan, dom)
        history.append((len(plan.poses), int(fallen.sum()), stop))
        if stop is None:
            log(f"patch {extra + 1}: all {len(plan.poses)} fall -> ship it")
            plan.notes.append("physics check passed after a local patch")
            return plan, history
        log(f"patch {extra + 1}: still stops at #{stop}")
    plan.notes.append("physics check failing: simplify the shape")
    return plan, history
