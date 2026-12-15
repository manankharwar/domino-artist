import sys
sys.path.insert(0, ".")
import mujoco
from domino_artist.planner import plan_shape
from domino_artist.reach import Reach
from tools.plot_plan import draw, TILE
m = mujoco.MjModel.from_xml_path("assets/so101/scene.xml")
R = Reach(m)
for name, size in [("heart", 0.13), ("star", 0.14), ("spiral", 0.14), ("bolt", 0.13)]:
    p = plan_shape(name, dom=TILE, size=size, reach=R)
    print(" | ".join(p.notes))
    draw(p, TILE, f"/tmp/shape_{name}.png", name)
