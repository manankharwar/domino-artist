"""Turn a word (or any polyline) into a domino layout the SO-101 can actually build.

Pipeline:
  text -> single-stroke font strokes -> one continuous chain (connectors between strokes)
  -> rounded corners -> resample every `spacing` -> domino poses (x, y, yaw)
  -> checks: reachable by the arm, no unintended neighbours, spacing within topple limits
  -> build order with firebreak gaps (so one knock can't flatten the whole run)
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np


@dataclass
class Domino:
    """Standard double-six domino, metres."""
    height: float = 0.048
    width: float = 0.024
    thick: float = 0.0075


@dataclass
class Plan:
    poses: np.ndarray                  # (N, 3) x, y, yaw  in chain order (0 is pushed first)
    is_connector: np.ndarray           # (N,) bool, True for dominoes linking two strokes
    build_order: list[int]             # indices in placement order
    firebreaks: list[int]              # indices left empty until the end
    spacing: np.ndarray                # (N,) local spacing used at each domino
    notes: list[str] = field(default_factory=list)


# ---------------------------------------------------------------- strokes

def text_strokes(text: str, font: str = "cursive") -> list[np.ndarray]:
    from HersheyFonts import HersheyFonts
    f = HersheyFonts()
    f.load_default_font(font)
    f.normalize_rendering(1.0)
    return [np.array(s, float) for s in f.strokes_for_text(text) if len(s) >= 2]


def _length(p: np.ndarray) -> float:
    return float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1)))


def chain_strokes(strokes: list[np.ndarray], keep_order: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Order strokes into one path. Returns points and a per-segment connector flag.

    keep_order=True follows the writing order (right for cursive, where each letter ends
    where the next begins); otherwise strokes are chained greedily by nearest endpoint.
    """
    if keep_order:
        P, C = [strokes[0][0]], []
        for k, s in enumerate(strokes):
            if k and np.linalg.norm(s[0] - P[-1]) > 1e-6:
                P.append(s[0]); C.append(True)
            for q in s[1:]:
                P.append(q); C.append(False)
        return np.array(P), np.array(C)
    left = [s.copy() for s in strokes]
    # start from the stroke whose end is furthest left-bottom (reading order)
    left.sort(key=lambda s: (min(s[0, 0], s[-1, 0]), min(s[0, 1], s[-1, 1])))
    cur = left.pop(0)
    if (cur[-1, 0], cur[-1, 1]) < (cur[0, 0], cur[0, 1]):
        cur = cur[::-1]
    pts, seg_conn = [cur], [np.zeros(len(cur) - 1, bool)]
    while left:
        end = pts[-1][-1]
        best = None
        for i, s in enumerate(left):
            for rev in (False, True):
                ss = s[::-1] if rev else s
                d = np.linalg.norm(ss[0] - end)
                if best is None or d < best[0]:
                    best = (d, i, ss)
        _, i, ss = best
        left.pop(i)
        pts.append(np.vstack([end, ss[0]]))          # connector segment
        seg_conn.append(np.array([True]))
        pts.append(ss)
        seg_conn.append(np.zeros(len(ss) - 1, bool))
    # merge, dropping duplicated joints
    P, C = [pts[0][0]], []
    for p, c in zip(pts, seg_conn):
        for k in range(1, len(p)):
            P.append(p[k])
            C.append(c[k - 1])
    return np.array(P), np.array(C)


def round_corners(P: np.ndarray, C: np.ndarray, radius: float, n_arc: int = 8):
    """Replace sharp corners by circular arcs so the falling wave can turn."""
    out, conn = [P[0]], []
    for i in range(1, len(P) - 1):
        a, b, c = P[i - 1], P[i], P[i + 1]
        u, v = b - a, c - b
        lu, lv = np.linalg.norm(u), np.linalg.norm(v)
        if lu < 1e-9 or lv < 1e-9:
            continue
        u, v = u / lu, v / lv
        turn = np.arccos(np.clip(u @ v, -1, 1))
        if turn < np.radians(10):
            out.append(b); conn.append(C[i - 1]); continue
        t = min(radius * np.tan(turn / 2), 0.45 * lu, 0.45 * lv)
        p0, p1 = b - u * t, b + v * t
        out.append(p0); conn.append(C[i - 1])
        # quadratic Bezier through the corner approximates the fillet well enough
        for s in np.linspace(0, 1, n_arc)[1:]:
            q = (1 - s) ** 2 * p0 + 2 * (1 - s) * s * b + s ** 2 * p1
            out.append(q); conn.append(C[i - 1] and C[i])
    out.append(P[-1]); conn.append(C[-1])
    return np.array(out), np.array(conn)


def resample(P: np.ndarray, C: np.ndarray, spacing_fn) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Walk the path placing a domino every spacing_fn(curvature) metres."""
    seg = np.diff(P, axis=0)
    L = np.linalg.norm(seg, axis=1)
    keep = L > 1e-9
    P = np.vstack([P[0], P[1:][keep]]); C = C[keep]; seg = seg[keep]; L = L[keep]
    cum = np.concatenate([[0], np.cumsum(L)])
    head = np.arctan2(seg[:, 1], seg[:, 0])

    def at(s):
        k = min(np.searchsorted(cum, s, side="right") - 1, len(L) - 1)
        f = (s - cum[k]) / L[k]
        return P[k] + f * seg[k], head[k], C[k], k

    def curvature(s, window=0.02):
        _, h0, _, _ = at(max(0, s - window)); _, h1, _, _ = at(min(cum[-1] - 1e-9, s + window))
        dh = (h1 - h0 + np.pi) % (2 * np.pi) - np.pi
        return abs(dh) / (2 * window)

    xs, yaws, conns, sp = [], [], [], []
    s = 0.0
    while s <= cum[-1] + 1e-9:
        p, h, c, _ = at(min(s, cum[-1] - 1e-9))
        k = curvature(s)
        ds = spacing_fn(k)
        xs.append(p); yaws.append(h); conns.append(c); sp.append(ds)
        s += ds
    return np.array(xs), np.array(yaws), np.array(conns), np.array(sp)


def _densify(s: np.ndarray, step: float) -> np.ndarray:
    """Add points along straight font segments so they bend smoothly onto the arc."""
    out = [s[0]]
    for a, b in zip(s[:-1], s[1:]):
        n = max(1, int(np.linalg.norm(b - a) / step))
        out += [a + (b - a) * t for t in np.linspace(0, 1, n + 1)[1:]]
    return np.array(out)


# ---------------------------------------------------------------- main entry

def plan_text(text: str, dom: Domino = Domino(), letter_height=0.11, center=(0.0388, 0.0),
              arc_radius=0.14, base_ratio=0.62, min_ratio=0.45, firebreak_every=8, reach=None,
              local_tighten: dict[int, float] | None = None) -> Plan:
    """Plan a word bent around the arm's reach.

    The SO-101 can only place top-down in a fan about 13-27 cm from its shoulder, so a straight
    word would be tiny. Instead the baseline is an arc of radius `arc_radius` around the shoulder
    and letters grow outward, so the word wraps around the robot like a rainbow and reads left
    to right for a camera standing behind the arm.
    """
    strokes = text_strokes(text)
    allp = np.vstack(strokes)
    lo, hi = allp.min(0), allp.max(0)
    scale = letter_height / max(hi[1] - lo[1], 1e-9)
    u_mid = (lo[0] + hi[0]) / 2
    r_mid = arc_radius + letter_height / 2
    def to_world(p):
        u = (p[:, 0] - u_mid) * scale            # along the baseline
        v = (p[:, 1] - lo[1]) * scale            # letter height, outward
        th = -u / r_mid                          # left of the word sits at +y
        r = arc_radius + v
        return np.column_stack([center[0] + r * np.cos(th), center[1] + r * np.sin(th)])
    strokes_w = [to_world(np.repeat(s, 1, axis=0)) for s in [_densify(s, 0.02) for s in strokes]]
    P, C = chain_strokes(strokes_w, keep_order=True)
    return plan_path(P, C, dom, base_ratio=base_ratio, min_ratio=min_ratio,
                     firebreak_every=firebreak_every, reach=reach, local_tighten=local_tighten,
                     label=f"'{text}'")


# ---------------------------------------------------------------- shapes

def shape_points(name: str, n: int = 400) -> np.ndarray:
    """Single-stroke shapes in a unit box, drawn so one push topples the whole run."""
    t = np.linspace(0, 1, n)
    if name == "heart":
        a = np.pi + 2 * np.pi * t * 0.985            # start at the bottom tip, stop just short of closing
        x = 16 * np.sin(a) ** 3
        y = 13 * np.cos(a) - 5 * np.cos(2 * a) - 2 * np.cos(3 * a) - np.cos(4 * a)
        p = np.column_stack([x, y])
    elif name == "spiral":
        a = 4.2 * np.pi * t
        r = 0.15 + 0.85 * t
        p = np.column_stack([r * np.cos(a), r * np.sin(a)])[::-1]   # push from the outside in
    elif name == "star":
        k = np.arange(11) % 10
        ang = np.pi / 2 + k * 2 * np.pi / 10
        rad = np.where(k % 2 == 0, 1.0, 0.45)
        p = np.column_stack([rad * np.cos(ang), rad * np.sin(ang)])
        p = p[:-1]                                    # leave the loop open so the last one has room to fall
    elif name == "wave":
        x = -1 + 2 * t
        p = np.column_stack([x, 0.35 * np.sin(3 * np.pi * x)])
    elif name == "bolt":
        p = np.array([[0.2, 1], [-0.45, 0.05], [0.1, 0.05], [-0.3, -1]], float)
    else:
        raise ValueError(f"unknown shape {name!r}")
    p = p - (p.min(0) + p.max(0)) / 2
    return p / np.abs(p).max()


def plan_shape(name: str, dom: Domino = Domino(), size=0.12, center=(0.235, 0.0), rotate=0.0,
               reach=None, **kw) -> Plan:
    """Place a unit-box shape at `center` with half-size `size`/2 (metres)."""
    p = shape_points(name)
    c, s_ = np.cos(rotate), np.sin(rotate)
    # shape "up" points away from the robot (+x); shape "right" is the viewer's right (-y)
    w = np.column_stack([center[0] + size / 2 * (c * p[:, 1] + s_ * p[:, 0]),
                         center[1] - size / 2 * (c * p[:, 0] - s_ * p[:, 1])])
    w = _densify(w, 0.01)
    return plan_path(w, np.zeros(len(w) - 1, bool), dom, reach=reach, label=name, **kw)


def plan_path(P: np.ndarray, C: np.ndarray, dom: Domino = Domino(), base_ratio=0.62, min_ratio=0.45,
              firebreak_every=8, reach=None, local_tighten=None, label="path", corner_scale=1.2) -> Plan:
    """Generic: any world-frame polyline -> domino poses + checks + build order."""
    P, C = round_corners(P, C, radius=corner_scale * base_ratio * dom.height)

    H = dom.height
    def spacing_fn(k):
        # tighter where the path bends: at curvature k (1/m) shrink towards min_ratio
        r = base_ratio - (base_ratio - min_ratio) * min(1.0, k * 0.04)
        return r * H
    xy, yaw, conn, sp = resample(P, C, spacing_fn)

    notes = [f"{label}: {len(xy)} dominoes, "
             f"spacing {sp.min()*1000:.0f}-{sp.max()*1000:.0f} mm"]

    # optional local tightening from a failed physics check: insert extra dominoes
    if local_tighten:
        xy, yaw, conn, sp, extra = _tighten(xy, yaw, conn, sp, local_tighten)
        notes.append(f"tightened after physics check: +{extra} dominoes")

    poses = np.column_stack([xy, yaw])

    # reachability
    if reach is not None:
        bad = [i for i, p in enumerate(poses) if not reach(p)]
        if bad:
            notes.append(f"UNREACHABLE: {len(bad)} dominoes ({bad[:6]}...)")
        else:
            notes.append("all dominoes inside the arm's reach")

    # unintended neighbours: two dominoes far apart in the chain but close in space
    D = np.linalg.norm(xy[:, None] - xy[None], axis=2)
    idx = np.arange(len(xy))
    far = np.abs(idx[:, None] - idx[None]) > 3
    clash = np.argwhere(far & (D < 0.9 * H))
    if len(clash):
        notes.append(f"WARNING: {len(clash)//2} close pairs that could cross-trigger")

    fire = list(range(firebreak_every, len(xy) - 1, firebreak_every))
    order = [i for i in range(len(xy)) if i not in fire] + fire
    notes.append(f"build order: {len(order) - len(fire)} first, then {len(fire)} firebreaks closed last")
    return Plan(poses, conn, order, fire, sp, notes)


def _tighten(xy, yaw, conn, sp, where: dict[int, float]):
    """Insert a domino halfway before each index in `where` (index -> unused)."""
    out_xy, out_yaw, out_c, out_sp, extra = [xy[0]], [yaw[0]], [conn[0]], [sp[0]], 0
    for i in range(1, len(xy)):
        if i in where:
            m = (xy[i - 1] + xy[i]) / 2
            dy = (yaw[i] - yaw[i - 1] + np.pi) % (2 * np.pi) - np.pi
            out_xy.append(m); out_yaw.append(yaw[i - 1] + dy / 2); out_c.append(conn[i]); out_sp.append(sp[i] / 2)
            extra += 1
        out_xy.append(xy[i]); out_yaw.append(yaw[i]); out_c.append(conn[i]); out_sp.append(sp[i])
    return np.array(out_xy), np.array(out_yaw), np.array(out_c), np.array(out_sp), extra


def insert_before(plan: Plan, ks: list[int], firebreak_every=8) -> Plan:
    """Repair: add a tile halfway before each index in ks (closer tiles carry the wave round a bend)."""
    P, conn, sp = plan.poses, plan.is_connector, plan.spacing
    xy, yaw, c, s = [P[0, :2]], [P[0, 2]], [conn[0]], [sp[0]]
    for i in range(1, len(P)):
        if i in ks:
            dy = (P[i, 2] - P[i - 1, 2] + np.pi) % (2 * np.pi) - np.pi
            xy.append((P[i - 1, :2] + P[i, :2]) / 2); yaw.append(P[i - 1, 2] + dy / 2)
            c.append(conn[i]); s.append(sp[i] / 2)
        xy.append(P[i, :2]); yaw.append(P[i, 2]); c.append(conn[i]); s.append(sp[i])
    poses = np.column_stack([np.array(xy), np.array(yaw)])
    fire = list(range(firebreak_every, len(poses) - 1, firebreak_every))
    order = [i for i in range(len(poses)) if i not in fire] + fire
    return Plan(poses, np.array(c), order, fire, np.array(s), list(plan.notes))
