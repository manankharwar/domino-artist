"""Render the work-in-progress demo video: plan -> physics check -> SO-101 builds -> topple.

    MUJOCO_GL=egl python tools/make_video.py heart out.mp4
"""
import os
import subprocess
import sys

import numpy as np
import mujoco
from PIL import Image, ImageDraw, ImageFont
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, ".")
from domino_artist.planner import plan_shape, Domino
from domino_artist.verify import verify_and_repair
from domino_artist.build import Builder
from domino_artist.reach import Reach
from domino_artist.sim import scene_xml, push_first, tilt, load

W, H, FPS = (320, 180, 30) if os.environ.get("SMOKE") else (1280, 720, 30)
TILE = Domino(height=0.030, width=0.015, thick=0.005)
FONT = "/usr/share/fonts/opentype/inter/Inter-SemiBold.otf"
FONT_R = "/usr/share/fonts/opentype/inter/Inter-Regular.otf"
MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
BG = (18, 22, 27)
ACC = (217, 137, 79)


def f(path, size):
    return ImageFont.truetype(path, size)


class Video:
    def __init__(self, out):
        self.p = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
             "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "19",
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
        self.n = 0

    def add(self, img: Image.Image, repeat=1):
        b = img.convert("RGB").resize((W, H)).tobytes()
        for _ in range(repeat):
            self.p.stdin.write(b); self.n += 1

    def close(self):
        self.p.stdin.close(); self.p.wait()


def label(img, text, sub=None, corner="tl"):
    d = ImageDraw.Draw(img, "RGBA")
    ft, fs = f(FONT, 30), f(FONT_R, 22)
    tw = d.textlength(text, font=ft)
    sw = d.textlength(sub, font=fs) if sub else 0
    w = int(max(tw, sw)) + 36
    h = 56 + (32 if sub else 0)
    x, y = (24, 24) if corner == "tl" else (W - w - 24, 24)
    d.rounded_rectangle([x, y, x + w, y + h], 10, fill=(12, 14, 18, 190))
    d.text((x + 18, y + 12), text, font=ft, fill=(245, 242, 237))
    if sub:
        d.text((x + 18, y + 52), sub, font=fs, fill=ACC)
    return img


def tag(img, text="SIMULATION"):
    d = ImageDraw.Draw(img, "RGBA")
    ft = f(FONT, 18)
    w = d.textlength(text, font=ft) + 24
    d.rounded_rectangle([W - w - 24, H - 52, W - 24, H - 22], 6, fill=(12, 14, 18, 170))
    d.text((W - w - 12, H - 48), text, font=ft, fill=(200, 200, 200))
    return img


def card(title, lines, mono=False, image=None):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((80, 70), title, font=f(FONT, 46), fill=(245, 242, 237))
    d.rectangle([80, 135, 160, 139], fill=ACC)
    y = 170
    for ln in lines:
        col = ACC if ln.startswith("->") or "ship it" in ln else (215, 215, 215)
        if "stops" in ln or "simplify" in ln:
            col = (230, 120, 120)
        d.text((80, y), ln, font=f(MONO if mono else FONT_R, 20 if mono else 28), fill=col)
        y += 34 if mono else 46
    if image is not None:
        im = image.copy(); im.thumbnail((540, 560))
        img.paste(im, (W - im.width - 40, (H - im.height) // 2 + 30))
    return img


def plan_figure(plan, dom):
    fig, ax = plt.subplots(figsize=(6, 5.6), dpi=110, facecolor="#12161b")
    ax.set_facecolor("#12161b")
    for i, ((x, y, yw), c) in enumerate(zip(plan.poses, plan.is_connector)):
        dx, dy = np.cos(yw), np.sin(yw); nx, ny = -dy, dx
        pts = np.array([(x + a * dx * dom.thick / 2 + b * nx * dom.width / 2,
                         y + a * dy * dom.thick / 2 + b * ny * dom.width / 2) for a, b in [(1, 1), (1, -1), (-1, -1), (-1, 1)]])
        col = "#2b8bd9" if i == 0 else ("#c8102e" if i in plan.firebreaks else "#f5f2ed")
        ax.fill(pts[:, 1], -pts[:, 0], color=col)      # viewer stands in front of the robot
        if i in (0,):
            ax.annotate("push", (y, -x), xytext=(y + 0.025, -x - 0.012), color="#d9894f",
                        arrowprops=dict(arrowstyle="->", color="#d9894f"), fontsize=11)
    ax.add_patch(plt.Circle((0, -0.02), 0.03, color="#3a4048"))
    ax.text(0, -0.02, "arm", color="#ccc", ha="center", va="center", fontsize=9)
    ax.set_aspect("equal"); ax.axis("off")
    ax.text(0.0, 0.02, "blue: pushed first   red: firebreaks (placed last)", color="#9aa", fontsize=9,
            ha="center", transform=ax.transAxes)
    fig.canvas.draw()
    im = Image.frombuffer("RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba()).convert("RGB")
    plt.close(fig)
    return im


def cam(az, el, dist, look):
    c = mujoco.MjvCamera(); c.azimuth, c.elevation, c.distance = az, el, dist; c.lookat[:] = look
    return c


def main(shape="heart", out="domino_artist_wip.mp4"):
    v = Video(out)
    reach = Reach(mujoco.MjModel.from_xml_path("assets/so101/scene.xml"))

    # 1 title
    t = card("Domino Artist", ["Tell the robot a shape. It plans the run, checks the physics,",
                               "builds it tile by tile, then knocks it over.", "",
                               "SO-101  ·  MuJoCo  ·  Cyberwave Builders, Cohort 3",
                               "-> work in progress: simulation first, real arm next"])
    v.add(t, int(4.0 * FPS))

    # 2 planner + physics check, including a shape that fails
    log = []
    log.append("> plan star")
    _, hist = verify_and_repair(lambda cs, br, mr: plan_shape("star", dom=TILE, size=0.12, rotate=np.pi,
                                corner_scale=cs, base_ratio=br, min_ratio=mr), TILE, log=lambda s: None)
    n0, f0, s0 = hist[0]
    log.append(f"  check 1: wave stops at #{s0} ({f0}/{n0} fell)")
    log.append(f"  re-planned {len(hist) - 1}x, softer corners: still stops")
    log.append("-> rejected: tips too sharp for 3 cm tiles")
    log.append("")
    log.append(f"> plan {shape}")
    plan, hist = verify_and_repair(lambda cs, br, mr: plan_shape(shape, dom=TILE, size=0.12, rotate=np.pi,
                                   corner_scale=cs, base_ratio=br, min_ratio=mr, reach=reach), TILE, log=lambda s: None)
    n1, f1, _ = hist[-1]
    log.append(f"  {n1} tiles, {plan.spacing.min()*1000:.0f}-{plan.spacing.max()*1000:.0f} mm apart, all reachable")
    log.append(f"  check {len(hist)}: all {f1} fall -> ship it")
    log.append(f"  {len(plan.firebreaks)} firebreaks, closed last")
    pf = plan_figure(plan, TILE)
    for k in range(1, len(log) + 1):
        v.add(card("1  Plan  ->  check the physics", log[:k], mono=True, image=pf), int(0.55 * FPS))
    v.add(card("1  Plan  ->  check the physics", log, mono=True, image=pf), int(3.0 * FPS))

    # 3 the physics check itself, seen from above
    m = mujoco.MjModel.from_xml_string(scene_xml(plan, TILE, with_arm=False))
    d = mujoco.MjData(m); r = mujoco.Renderer(m, H, W)
    mujoco.mj_forward(m, d)
    for _ in range(400): mujoco.mj_step(m, d)
    c_top = cam(180, -78, 0.33, [plan.poses[:, 0].mean(), plan.poses[:, 1].mean(), 0.0])
    def snap(sub):
        r.update_scene(d, c_top)
        img = Image.fromarray(r.render())
        return tag(label(img, "Physics check, before the robot moves", sub))
    v.add(snap("push tile 1 in simulation..."), int(1.0 * FPS))
    push_first(m, d, plan)
    every = int(1 / FPS / m.opt.timestep)
    for k in range(int(1.6 / m.opt.timestep)):
        mujoco.mj_step(m, d)
        if k % every == 0:
            v.add(snap("push tile 1 in simulation..."))
    nf = sum(tilt(d, m, i) > 30 for i in range(len(plan.poses)))
    v.add(snap(f"{nf}/{len(plan.poses)} fell -> safe to build"), int(1.5 * FPS))

    # 4 the SO-101 builds it
    cx, cy = plan.poses[:, 0].mean(), plan.poses[:, 1].mean()
    c_build = cam(150, -38, 0.47, [cx - 0.02, cy, 0.04])
    c_close = cam(150, -30, 0.33, [cx, cy, 0.012])
    c_hero = cam(180, -84, 0.36, [cx, cy, 0.0])
    state = {"cam": c_build, "title": "2  The SO-101 builds it", "sub": ""}
    b = None

    def on_frame(m_, d_, bld):
        rr = on_frame.r
        rr.update_scene(d_, state["cam"])
        img = Image.fromarray(rr.render())
        v.add(tag(label(img, state["title"], bld.status or state["sub"])))

    b = Builder(plan, TILE, frame_cb=on_frame, fps=FPS)
    on_frame.r = mujoco.Renderer(b.m, H, W)
    nfire = len(plan.firebreaks); N = len(plan.build_order)

    def status(n, i):
        sp = "real time" if n < 2 else "4x speed"
        what = "closing firebreak" if i in plan.firebreaks else "placing tile"
        return f"{what} {n + 1}/{N}  ·  {sp}"
    b.build(speed_fn=lambda n: 1.0 if n < 2 else 4.0, status_fn=status)
    b.status = ""
    state["sub"] = f"{N} tiles placed, firebreaks closed"
    b.watch(1.0)

    # 5 tap + topple (slow motion)
    state["title"] = "3  Knock it over"
    state["sub"] = "the arm taps tile 1"
    x, y, yaw = plan.poses[0]
    back = np.array([x, y]) - 0.02 * np.array([np.cos(yaw), np.sin(yaw)])
    b._move(b._ik(back[0], back[1], 0.10, yaw, strict=False), 0.8, grip=0.12)
    state["cam"] = c_close
    b._move(b._ik(back[0], back[1], b.grip_z + 0.012, yaw), 0.6)
    tip = np.array([x, y]) - 0.008 * np.array([np.cos(yaw), np.sin(yaw)])
    b._move(b._ik(tip[0], tip[1], b.grip_z + 0.012, yaw), 0.15)
    state["sub"] = "4x slow motion"
    b.dt_frame = 1.0 / (FPS * 4); b.next_frame = b.d.time
    bid = b.m.body("d0").id
    b.d.xfrc_applied[bid, 3:] = b.d.xmat[bid].reshape(3, 3)[:, 1] * 4e-4
    b._step_for(0.08)
    b.d.xfrc_applied[bid, :] = 0
    b._move(np.array([1.5, -1.4, 1.2, 0.8, 0.0]), 0.35)     # arm swings out of the way
    b._step_for(1.0)
    b.dt_frame = 1.0 / FPS; b.next_frame = b.d.time
    fallen = b.fallen()
    state["cam"] = c_hero
    state["title"] = "Done"
    state["sub"] = f"{int(fallen.sum())}/{len(fallen)} tiles fell"
    b.watch(2.5)

    # 6 next
    v.add(card("Next", ["Real SO-101 Pro + a 3D-printed tile feeder",
                        "Phone sketch -> plan (draw any shape)",
                        "Camera checks each tile after placing it",
                        "Run it as a Cyberwave workflow, twin in sync with the real arm", "",
                        f"This run: {len(fallen)} tiles planned, checked, built, {int(fallen.sum())} fell."]),
          int(4.0 * FPS))
    v.close()
    print(f"wrote {out}: {v.n} frames ({v.n / FPS:.1f} s)")


if __name__ == "__main__":
    main(*(sys.argv[1:3]))
