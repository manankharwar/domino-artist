"""Top-down picture of a plan: dominoes, connectors, firebreaks, the arm's reach."""
import sys
import numpy as np
import mujoco
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, ".")
from domino_artist.planner import plan_text, Domino
from domino_artist.reach import Reach

TILE = Domino(height=0.030, width=0.015, thick=0.005)


def draw(plan, dom, out, title):
    fig, ax = plt.subplots(figsize=(8, 5.2), dpi=120)
    th = np.linspace(-1.9, 1.9, 200)
    for r in (0.13, 0.27):   # rough reach band
        ax.plot(-(r * np.sin(th)), 0.0388 + r * np.cos(th), color="#9ab", lw=0.8, ls="--")
    for i, ((x, y, yw), c) in enumerate(zip(plan.poses, plan.is_connector)):
        dx, dy = np.cos(yw), np.sin(yw)
        nx, ny = -dy, dx
        pts = [(x + a * dx * dom.thick / 2 + b * nx * dom.width / 2,
                y + a * dy * dom.thick / 2 + b * ny * dom.width / 2) for a, b in [(1, 1), (1, -1), (-1, -1), (-1, 1)]]
        pts = np.array(pts)
        col = "#c8102e" if i in plan.firebreaks else ("#e08a2e" if c else "#1b1f24")
        ax.fill(-pts[:, 1], pts[:, 0], color=col)
    x0, y0, _ = plan.poses[0]
    ax.annotate("push", (-y0, x0), xytext=(-y0 + 0.03, x0 - 0.03), arrowprops=dict(arrowstyle="->"), fontsize=9)
    ax.add_patch(plt.Circle((0, 0.02), 0.045, color="#ccd", zorder=0))
    ax.text(0, 0.02, "SO-101", ha="center", va="center", fontsize=8)
    ax.set_aspect("equal"); ax.set_title(title, fontsize=10)
    ax.set_xlabel("m"); ax.grid(alpha=0.2)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


if __name__ == "__main__":
    word = sys.argv[1] if len(sys.argv) > 1 else "hello"
    m = mujoco.MjModel.from_xml_path("assets/so101/scene.xml")
    plan = plan_text(word, dom=TILE, letter_height=0.10, reach=Reach(m))
    print("\n".join(plan.notes))
    draw(plan, TILE, f"/tmp/plan_{word}.png", f"{word}: black = letters, orange = connectors, red = firebreaks")
