"""Printable parts for the real build (units: mm).

tiles_20.stl   20 toppling tiles, 30 x 15 x 5 mm, printed flat. Print it twice (40 tiles).
               4 perimeters + 50% infill keeps every tile the same weight (~2.5 g PLA),
               so they all fall the same way. About 2.5-3 h per plate.
tile_rack.stl  Holds 28 tiles upright in 2 rows of 14 so the arm always picks from known spots.
               Tiles stand face to face like books; the jaws close across the tile's width,
               in the open space above the rack, so neighbours never get bumped.
"""
import numpy as np
import trimesh

TILE = (15.0, 5.0, 30.0)      # width, thickness, height
CLEAR = 0.6                   # pocket clearance


def box(sx, sy, sz, x=0, y=0, z=0):
    b = trimesh.creation.box((sx, sy, sz))
    b.apply_translation((x + sx / 2, y + sy / 2, z + sz / 2))
    return b


def tiles(nx=5, ny=4, gap=4.0):
    w, t, h = TILE
    parts = [box(w, h, t, i * (w + gap), j * (h + gap), 0) for i in range(nx) for j in range(ny)]
    return trimesh.util.concatenate(parts)


def rack(slots=14, rows=2, pitch=12.0, row_pitch=42.0, height=10.0, depth=8.0, margin=8.0):
    w, t, _ = TILE
    L = (slots - 1) * pitch + t + CLEAR + 2 * margin
    Wd = (rows - 1) * row_pitch + w + CLEAR + 2 * margin
    body = box(L, Wd, height)
    cuts = []
    for r in range(rows):
        for s in range(slots):
            x = margin + s * pitch
            y = margin + r * row_pitch
            cuts.append(box(t + CLEAR, w + CLEAR, depth + 1, x, y, height - depth))
    # arrow pointing at the robot, engraved 1 mm
    cuts.append(box(30, 4, 1.2, L / 2 - 15, Wd / 2 - 2, height - 1))
    cuts.append(box(4, 12, 1.2, L / 2 + 11, Wd / 2 - 6, height - 1))
    out = body.difference(trimesh.util.concatenate(cuts))
    return out, L, Wd


if __name__ == "__main__":
    t = tiles()
    t.export("hardware/tiles_20.stl")
    r, L, Wd = rack()
    r.export("hardware/tile_rack.stl")
    print(f"tiles plate {t.bounds[1] - t.bounds[0]} mm, volume {t.volume / 1000:.1f} cm3")
    print(f"rack {L:.0f} x {Wd:.0f} x 10 mm, watertight={r.is_watertight}, volume {r.volume / 1000:.1f} cm3")
