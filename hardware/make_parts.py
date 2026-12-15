"""Printable parts for the real build (units: mm). Run: python hardware/make_parts.py

tiles_20.stl   20 toppling tiles, 30 x 15 x 5 mm, printed flat. Print it twice (40 tiles).
               Corners rounded r=0.6 so tiles don't snag in the rack. 4 perimeters + 50% infill
               keeps every tile the same weight (~2.5 g PLA), so they all fall the same way.
tile_rack.stl  Holds 28 tiles upright in 2 rows of 14 (tiles face to face, like books), so the
               arm always picks from a known spot. Pockets have a 1 mm lead-in chamfer so tiles
               drop in easily; a tick every 5 slots for counting; an arrow that points at the
               robot; two 4.5 mm holes to screw or pin it to the table.
"""
import numpy as np
import trimesh
from shapely.geometry import box as sbox

TILE_W, TILE_T, TILE_H = 15.0, 5.0, 30.0
CLEAR = 0.6


def box(sx, sy, sz, x=0, y=0, z=0):
    b = trimesh.creation.box((sx, sy, sz))
    b.apply_translation((x + sx / 2, y + sy / 2, z + sz / 2))
    return b


def rounded_slab(w, l, h, r, x=0, y=0, z=0):
    poly = sbox(r, r, w - r, l - r).buffer(r, resolution=8)
    m = trimesh.creation.extrude_polygon(poly, h)
    m.apply_translation((x, y, z))
    return m


def frustum(w0, l0, w1, l1, h, cx, cy, z):
    """Pocket lead-in: rectangle w0 x l0 at z, growing to w1 x l1 at z + h."""
    v = []
    for (w, l, zz) in ((w0, l0, z), (w1, l1, z + h)):
        v += [(cx - w / 2, cy - l / 2, zz), (cx + w / 2, cy - l / 2, zz),
              (cx + w / 2, cy + l / 2, zz), (cx - w / 2, cy + l / 2, zz)]
    return trimesh.convex.convex_hull(np.array(v))


def tiles(nx=5, ny=4, gap=4.0):
    parts = [rounded_slab(TILE_W, TILE_H, TILE_T, 0.6, i * (TILE_W + gap), j * (TILE_H + gap))
             for i in range(nx) for j in range(ny)]
    return trimesh.util.concatenate(parts)


def rack(slots=14, rows=2, pitch=12.0, row_pitch=42.0, height=10.0, depth=8.0, margin=10.0):
    pw, pl = TILE_T + CLEAR, TILE_W + CLEAR          # pocket: thin side along x, width along y
    L = (slots - 1) * pitch + pw + 2 * margin
    Wd = (rows - 1) * row_pitch + pl + 2 * margin
    body = rounded_slab(L, Wd, height, 4.0)
    cuts = []
    for r in range(rows):
        cy = margin + pl / 2 + r * row_pitch
        for s in range(slots):
            cx = margin + pw / 2 + s * pitch
            cuts.append(box(pw, pl, depth + 1, cx - pw / 2, cy - pl / 2, height - depth))
            cuts.append(frustum(pw, pl, pw + 4, pl + 4, 2.0, cx, cy, height - 1.0))
            if s % 5 == 0:                               # counting tick between the rows
                cuts.append(box(1.0, 4.0, 1.8, cx - 0.5, Wd / 2 - 2, height - 0.8))
    # arrow towards the robot (+y side of the part is the robot side when placed as in the README)
    cuts.append(box(26, 3, 1.8, L / 2 - 13, Wd - 7, height - 0.8))
    cuts.append(box(3, 3, 1.8, L / 2 - 1.5, Wd - 4.5, height - 0.8))
    for hx in (5.0, L - 5.0):                             # mounting holes
        cuts.append(trimesh.creation.cylinder(radius=2.25, height=height + 2,
                                              transform=trimesh.transformations.translation_matrix((hx, Wd / 2, height / 2))))
    out = body
    for c in cuts:                       # one at a time keeps the boolean clean
        out = out.difference(c)
    return out, L, Wd


if __name__ == "__main__":
    t = tiles()
    t.export("hardware/tiles_20.stl")
    r, L, Wd = rack()
    r.export("hardware/tile_rack.stl")
    print(f"tiles_20: {np.ptp(t.bounds, axis=0).round(1)} mm, {t.volume / 1000:.1f} cm3, watertight={all(p.is_watertight for p in t.split())}")
    print(f"tile_rack: {L:.0f} x {Wd:.0f} x 10 mm, {r.volume / 1000:.1f} cm3, watertight={r.is_watertight}")
