# Domino Artist

**Tell a robot arm a shape. It plans the domino run, checks the physics, builds it tile by tile, then knocks it over.**

Built on an SO-101 for the [Cyberwave](https://cyberwave.com) Builders Program, Cohort 3.

> **Status (Dec 15): work in progress.** The planner, the physics check and the full build run in simulation (MuJoCo + the official SO-101 model). Next up: the real SO-101 Pro, a 3D-printed tile rack, a camera check after every placement, and running the whole thing through Cyberwave.

`media/domino_artist_wip.mp4`: plan → physics check → the SO-101 builds a 27-tile heart → it taps tile 1 → 26/27 fall. Simulation only.

## Why this is harder than it looks

A domino run is unforgiving. One tile 3 mm off, or a bend a little too sharp, and the wave stops halfway. An arm knocks a tile over while placing the next one, and everything goes. So the robot has to think before it moves:

1. **Plan for the arm it has.** An SO-101 can only place top-down in a band 13–27 cm from its shoulder. So shapes are sized and placed to fit that band, and every tile is checked with inverse kinematics before anything moves.
2. **Check the physics first.** The planned run gets knocked over in a physics sim *before* the robot builds it. If the wave dies, the planner re-plans: softer corners, tighter spacing on bends. If it still dies, it says so ("star tips too sharp for 3 cm tiles: simplify the shape") instead of spending 10 minutes building something that won't work.
3. **Build it so mistakes stay small.** Every 8th tile is left out until the end ("firebreaks", like real domino builders use), so one accidental knock can't flatten the whole run.
4. **Grip so you don't hit the neighbours.** Tiles sit 14–19 mm apart. The gripper closes across the tile's width, perpendicular to the run, so the fingers never reach into the 10 mm gaps between tiles.

## Results so far (simulation)

| Shape | Tiles | Physics check | Built and toppled |
|---|---|---|---|
| heart | 27 | passes, round 1 (27/27 fall) | built by the arm, 26/27 fell (one tile stayed up; investigating) |
| spiral | 42 | passes, round 1 | not built yet |
| star | 30–40 | wave stops at a tip in every round → rejected | n/a |
| lightning bolt | 12–20 | wave stops at the sharp corner → rejected | n/a |

The physics check catching the star and the bolt is the point: those are exactly the runs that fail on a real table.

<p float="left"><img src="media/plan_heart.png" width="45%"/> <img src="media/plan_spiral.png" width="45%"/></p>

## How it works

```
shape ("heart", or a phone sketch)          domino_artist/planner.py
  -> fit into the arm's reach band           domino_artist/reach.py  (IK on the SO-101 model)
  -> round the corners, space tiles by curvature
  -> physics check: push tile 1, did all fall?   domino_artist/sim.py + verify.py
       no  -> softer corners / tighter bends, check again
       still no -> reject, ask for a simpler shape
  -> build order with firebreaks
  -> pick from the rack, place, release, repeat   domino_artist/build.py
  -> tap tile 1
  -> replay the same joint trajectory on the Cyberwave twin   domino_artist/cyberwave_bridge.py
```

## Run it

```bash
pip install mujoco numpy matplotlib pillow Hershey-Fonts trimesh manifold3d
python tools/plot_shapes.py                                  # plan four shapes, check reach
MUJOCO_GL=egl python tools/make_video.py heart out.mp4       # full plan -> check -> build -> topple video
python hardware/make_parts.py                                # regenerate the printable parts
python -m domino_artist.cyberwave_bridge heart --mode playground   # needs CYBERWAVE_API_KEY
```

## Hardware

| Part | Notes |
|---|---|
| SO-101 Pro (leader + follower) | the follower builds; the leader is for teleop recovery |
| `hardware/tiles_20.stl` ×2 | 40 tiles, 30 × 15 × 5 mm. Sized for the SO-101's reach: standard 48 mm dominoes would make shapes too small to read. 4 perimeters, 50% infill, so every tile weighs the same. |
| `hardware/tile_rack.stl` | 28 tiles standing like books, 2 rows × 14, so the arm always picks from a known spot. Lead-in chamfers, count ticks every 5 slots, arrow toward the robot, 2 mounting holes. Print settings: `hardware/PRINT.md` |
| Overhead camera + LED ring | placement check after each tile (next step) |

## Honest notes on the simulation

- The arm is moved kinematically along its IK path, and the tile in the gripper rides with it. Once released, every tile is a normal rigid body, and the topple is real rigid-body physics (MuJoCo, PLA density, friction 0.35).
- In the sim the arm doesn't collide with tiles, and tiles appear on a single feeder block. The real build uses the printed rack.
- The tap is a short torque on tile 1, timed with the arm's tap motion.
- The Cyberwave bridge drives a real Cyberwave SO-101 twin: tested Dec 15 in Playground mode (joints `_1`..`_6`). Joint directions checked one by one with `--pose-test`: all match the MuJoCo model.

## Roadmap to Dec 31

- [ ] Real SO-101: calibrate the table with printed markers, place 10 tiles in a straight line
- [ ] Camera check after each placement (tile standing? within 2 mm?), re-place if not
- [ ] Rack picking with real slot positions
- [ ] Run the build as a Cyberwave workflow; twin mirrors the real arm
- [ ] Phone sketch → plan
- [ ] Final demo: plan, check, build, topple, on the real table

## Credits

SO-101 model: [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (Apache-2.0, see `assets/so101/LICENSE`). Stroke font: Hershey fonts. Robot: [The Robot Studio](https://github.com/TheRobotStudio/SO-ARM100) SO-101.
