"""Seeded scene generator. Pure python + numpy (simulator, offline eval and
previews all call it). Same seed -> same scene, always.

World frame: metres, arena centred at the origin, z up, yaw CCW from +x.

Usage (no simulator needed):
  python3 sim/scene_gen.py --seed 7 --plot results/scene_7.png   # top-down preview
  python3 sim/scene_gen.py --check 100                           # validate seeds 0..99
"""
import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C  # noqa: E402
from sim.geometry import first_collision, footprint_distance  # noqa: E402

COLORS = {
    # target / distractors
    "red": (0.80, 0.05, 0.05),
    # decoy chairs
    "blue": (0.10, 0.20, 0.80),
    "grey": (0.50, 0.50, 0.50),
    "green": (0.15, 0.55, 0.20),
    "yellow": (0.85, 0.75, 0.10),
    # neutral obstacles (deliberately no red/orange hues)
    "wood": (0.55, 0.42, 0.28),
    "white": (0.85, 0.85, 0.80),
    "dark": (0.25, 0.25, 0.28),
    "teal": (0.10, 0.45, 0.45),
    # environment
    "floor": (0.62, 0.62, 0.60),
    "wall": (0.90, 0.90, 0.88),
}
OBSTACLE_COLORS = ["wood", "white", "dark", "teal"]


# ------------------------------------------------------------ object makers
def _box(oid, role, color, x, y, yaw, sx, sy, sz):
    return dict(id=oid, role=role, shape="box", color=color, rgb=COLORS[color],
                x=x, y=y, yaw=yaw, size=[sx, sy, sz], half_extents=[sx / 2, sy / 2],
                r_bound=math.hypot(sx, sy) / 2)


def _cyl(oid, role, color, x, y, r, h):
    return dict(id=oid, role=role, shape="cylinder", color=color, rgb=COLORS[color],
                x=x, y=y, yaw=0.0, radius=r, height=h, r_bound=r)


def _chair(oid, role, color, x, y, yaw):
    hw = C.CHAIR_W / 2
    return dict(id=oid, role=role, shape="chair", color=color, rgb=COLORS[color],
                x=x, y=y, yaw=yaw, half_extents=[hw, hw], height=C.CHAIR_H,
                r_bound=hw * math.sqrt(2))


def chair_parts():
    """Chair as boxes in its local frame: list of (name, (sx,sy,sz), (cx,cy,cz)).
    +x is the chair's front; the backrest is at -x."""
    w, leg, sh, st = C.CHAIR_W, C.CHAIR_LEG, C.CHAIR_SEAT_H, C.CHAIR_SEAT_T
    o = w / 2 - leg / 2
    leg_h = sh - st
    parts = [("seat", (w, w, st), (0.0, 0.0, sh - st / 2))]
    for i, (lx, ly) in enumerate([(o, o), (o, -o), (-o, o), (-o, -o)]):
        parts.append((f"leg{i}", (leg, leg, leg_h), (lx, ly, leg_h / 2)))
    parts.append(("back", (C.CHAIR_BACK_T, w, C.CHAIR_BACK_H),
                  (-w / 2 + C.CHAIR_BACK_T / 2, 0.0, sh + C.CHAIR_BACK_H / 2)))
    return parts


def _walls():
    a, t, h = C.ARENA_SIZE, C.WALL_THICKNESS, C.WALL_HEIGHT
    half = a / 2 + t / 2
    return [
        _box("wall_n", "wall", "wall", 0.0, half, 0.0, a + 2 * t, t, h),
        _box("wall_s", "wall", "wall", 0.0, -half, 0.0, a + 2 * t, t, h),
        _box("wall_e", "wall", "wall", half, 0.0, 0.0, t, a, h),
        _box("wall_w", "wall", "wall", -half, 0.0, 0.0, t, a, h),
    ]


# ---------------------------------------------------------------- sampling
def _sample_xy(rng, r_bound, placed, tries=400, extra=None):
    """Uniform position whose bounding circle keeps MIN_GAP to everything placed
    and 0.3 m to the walls. `extra(x, y)` is an optional additional test."""
    lim = C.ARENA_SIZE / 2 - r_bound - 0.3
    for _ in range(tries):
        x, y = rng.uniform(-lim, lim, size=2)
        ok = all(math.hypot(x - o["x"], y - o["y"]) >= r_bound + o["r_bound"] + C.MIN_GAP
                 for o in placed)
        if ok and (extra is None or extra(x, y)):
            return float(x), float(y)
    return None


def standoff_ring_free(target, objects, n=36):
    """How many of n candidate stopping positions around the target are free.
    Robot centre ~ (half chair depth + 1.0 m + camera offset) from chair centre."""
    ring = C.CHAIR_W / 2 + C.TARGET_RANGE + C.CAM_FORWARD
    lim = C.ARENA_SIZE / 2 - C.ROBOT_RADIUS - 0.1
    free = 0
    for k in range(n):
        a = 2 * math.pi * k / n
        px, py = target["x"] + ring * math.cos(a), target["y"] + ring * math.sin(a)
        if abs(px) > lim or abs(py) > lim:
            continue
        if first_collision(px, py, C.ROBOT_RADIUS + 0.15, objects,
                           ignore_ids=(target["id"],)) is None:
            free += 1
    return free


def _lighting(rng):
    """Every scene gets mild lighting randomisation; ~1/3 get a strong lighting
    change and ~1/3 get image noise (brief: 'some trials must include ...')."""
    condition = str(rng.choice(["nominal", "lighting", "noise"], p=[0.4, 0.3, 0.3]))
    light = dict(
        sun_intensity=float(2500 * rng.uniform(0.8, 1.2)),
        sun_color_temp=float(rng.uniform(5500, 6500)),
        sun_elevation_deg=float(rng.uniform(35, 75)),
        sun_azimuth_deg=float(rng.uniform(0, 360)),
        dome_intensity=float(800 * rng.uniform(0.8, 1.2)),
    )
    noise_sigma = 0.0
    if condition == "lighting":
        if rng.random() < 0.5:   # dim + warm (tungsten-like)
            k = rng.uniform(0.25, 0.5)
            light["sun_color_temp"] = float(rng.uniform(2800, 3800))
        else:                    # bright + cool
            k = rng.uniform(1.6, 2.2)
            light["sun_color_temp"] = float(rng.uniform(7500, 9500))
        light["sun_intensity"] *= float(k)
        light["dome_intensity"] *= float(k)
    elif condition == "noise":
        noise_sigma = float(rng.uniform(8, 15))   # in 0..255 pixel units
    return condition, light, noise_sigma


def _odom_noise(rng):
    def signed(lo_hi):
        return float(rng.uniform(*lo_hi) * rng.choice([-1.0, 1.0]))
    return dict(scale_err_left=signed(C.ODOM_SCALE_ERR),
                scale_err_right=signed(C.ODOM_SCALE_ERR),
                heading_drift=signed(C.ODOM_HEADING_DRIFT))


# ------------------------------------------------------------------ public
def generate_scene(seed):
    rng = np.random.default_rng(seed)
    for attempt in range(200):
        walls = _walls()
        placed = []

        # robot start (bounding circle with 0.6 m clearance)
        p = _sample_xy(rng, C.ROBOT_RADIUS + 0.6, placed)
        if p is None:
            continue
        robot = dict(id="robot", x=p[0], y=p[1], yaw=float(rng.uniform(-math.pi, math.pi)),
                     r_bound=C.ROBOT_RADIUS + 0.6)
        placed.append(robot)

        def far_from_robot(x, y):
            return math.hypot(x - robot["x"], y - robot["y"]) >= C.MIN_TARGET_START_DIST

        objs = []

        def add(maker_args, maker, extra=None):
            r_bound = maker(*maker_args(0.0, 0.0))["r_bound"]
            xy = _sample_xy(rng, r_bound, placed, extra=extra)
            if xy is None:
                return False
            o = maker(*maker_args(*xy))
            placed.append(o)
            objs.append(o)
            return True

        ok = True
        # target first, so it gets the most room
        yaw = float(rng.uniform(-math.pi, math.pi))
        ok &= add(lambda x, y: ("target", "target", "red", x, y, yaw), _chair, far_from_robot)
        # decoy chairs: blue + grey always, sometimes a third
        decoys = ["blue", "grey"] + ([str(rng.choice(["green", "yellow"]))] if rng.random() < 0.5 else [])
        for i, col in enumerate(decoys):
            yaw = float(rng.uniform(-math.pi, math.pi))
            ok &= add(lambda x, y, c=col, i=i, yw=yaw: (f"decoy{i}", "decoy", c, x, y, yw), _chair)
        # red non-chairs: a red barrel always, a red box sometimes
        ok &= add(lambda x, y: ("red_barrel", "red_distractor", "red", x, y, 0.28, 0.9), _cyl)
        if rng.random() < 0.5:
            yaw = float(rng.uniform(-math.pi, math.pi))
            ok &= add(lambda x, y: ("red_box", "red_distractor", "red", x, y, yaw, 0.5, 0.5, 0.6), _box)
        # >= 6 neutral obstacles
        for i in range(int(rng.integers(6, 9))):
            col = str(rng.choice(OBSTACLE_COLORS))
            if rng.random() < 0.6:
                sx, sy, sz = rng.uniform(0.4, 0.9), rng.uniform(0.4, 0.9), rng.uniform(0.5, 1.0)
                yaw = float(rng.uniform(-math.pi, math.pi))
                ok &= add(lambda x, y, a=(sx, sy, sz), yw=yaw, c=col, i=i:
                          (f"obs{i}", "obstacle", c, x, y, yw, float(a[0]), float(a[1]), float(a[2])), _box)
            else:
                r, h = rng.uniform(0.15, 0.3), rng.uniform(0.6, 1.1)
                ok &= add(lambda x, y, r=r, h=h, c=col, i=i:
                          (f"obs{i}", "obstacle", c, x, y, float(r), float(h)), _cyl)
        if not ok:
            continue

        all_objs = walls + objs
        target = objs[0]
        if standoff_ring_free(target, all_objs) < 8:
            continue

        condition, light, noise_sigma = _lighting(rng)
        robot.pop("r_bound")
        return dict(seed=int(seed), attempt=attempt, arena_size=C.ARENA_SIZE,
                    robot=robot, objects=all_objs, condition=condition,
                    lighting=light, image_noise_sigma=noise_sigma,
                    odom_noise=_odom_noise(rng))
    raise RuntimeError(f"could not generate a valid scene for seed {seed}")


def validate(scene):
    """Hard checks on the brief's scene requirements. Returns list of problems."""
    objs = scene["objects"]
    roles = [o["role"] for o in objs]
    probs = []
    if roles.count("target") != 1:
        probs.append("need exactly one target")
    if roles.count("decoy") < 2:
        probs.append("need >= 2 decoy chairs")
    if roles.count("red_distractor") < 1:
        probs.append("need >= 1 red non-chair")
    if roles.count("obstacle") < 6:
        probs.append("need >= 6 obstacles")
    if scene["arena_size"] < 8.0:
        probs.append("arena < 8 m")
    r = scene["robot"]
    if first_collision(r["x"], r["y"], C.ROBOT_RADIUS + 0.2, objs) is not None:
        probs.append("robot starts in collision")
    t = next(o for o in objs if o["role"] == "target")
    if footprint_distance(r["x"], r["y"], t) < 2.0:
        probs.append("target too close to start")
    return probs


def plot_scene(scene, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Polygon

    fig, ax = plt.subplots(figsize=(6, 6))
    for o in scene["objects"]:
        col = o["rgb"]
        if o["shape"] == "cylinder":
            ax.add_patch(Circle((o["x"], o["y"]), o["radius"], color=col, ec="k"))
        else:
            hx, hy = o["half_extents"]
            c, s = math.cos(o["yaw"]), math.sin(o["yaw"])
            pts = [(o["x"] + c * dx - s * dy, o["y"] + s * dx + c * dy)
                   for dx, dy in [(hx, hy), (-hx, hy), (-hx, -hy), (hx, -hy)]]
            ax.add_patch(Polygon(pts, closed=True, color=col, ec="k"))
            if o["shape"] == "chair":   # arrow = chair front
                ax.arrow(o["x"], o["y"], 0.35 * c, 0.35 * s, head_width=0.08, color="k")
        if o["role"] in ("target", "decoy", "red_distractor"):
            ax.text(o["x"], o["y"] + 0.35, o["id"], ha="center", fontsize=7)
    r = scene["robot"]
    ax.add_patch(Circle((r["x"], r["y"]), C.ROBOT_RADIUS, fill=False, ec="m", lw=2))
    # camera FOV wedge
    for s in (-1, 1):
        a = r["yaw"] + s * math.radians(C.HFOV_DEG / 2)
        ax.plot([r["x"], r["x"] + 5 * math.cos(a)], [r["y"], r["y"] + 5 * math.sin(a)], "m:", lw=1)
    h = C.ARENA_SIZE / 2 + C.WALL_THICKNESS
    ax.set_xlim(-h, h)
    ax.set_ylim(-h, h)
    ax.set_aspect("equal")
    ax.set_title(f"seed {scene['seed']}  condition={scene['condition']}")
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plot", help="write a top-down PNG of the scene")
    ap.add_argument("--json", help="write the scene dict as JSON")
    ap.add_argument("--check", type=int, help="generate + validate seeds 0..N-1")
    a = ap.parse_args()
    if a.check:
        bad, conds, in_view = 0, {}, 0
        for s in range(a.check):
            sc = generate_scene(s)
            p = validate(sc)
            if p:
                bad += 1
                print(s, p)
            conds[sc["condition"]] = conds.get(sc["condition"], 0) + 1
            r = sc["robot"]
            t = next(o for o in sc["objects"] if o["role"] == "target")
            b = math.degrees(math.atan2(t["y"] - r["y"], t["x"] - r["x"]) - r["yaw"])
            b = (b + 180) % 360 - 180
            in_view += abs(b) < C.HFOV_DEG / 2
        print(f"{a.check} seeds, {bad} invalid, conditions={conds}, "
              f"target initially in FOV for {in_view}/{a.check}")
    else:
        sc = generate_scene(a.seed)
        print(json.dumps({k: v for k, v in sc.items() if k != "objects"}, indent=1))
        print("objects:", [(o["id"], o["color"]) for o in sc["objects"] if o["role"] != "wall"])
        print("problems:", validate(sc) or "none")
        if a.plot:
            os.makedirs(os.path.dirname(a.plot) or ".", exist_ok=True)
            plot_scene(sc, a.plot)
            print("wrote", a.plot)
        if a.json:
            with open(a.json, "w") as f:
                json.dump(sc, f, indent=1)
