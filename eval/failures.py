#!/usr/bin/env python3
"""Failure analysis helper (brief 4.6): for every failed trial of a tag, print its state
sequence and save a top-down plot of the scene + driven path to results/failures/<tag>_seed<N>.png.

  python eval/failures.py --tag main
"""
import argparse
import csv
import json
import math
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, Polygon  # noqa: E402

import config as C  # noqa: E402
from sim.scene_gen import generate_scene  # noqa: E402


def draw(scene, traj, title, path):
    fig, ax = plt.subplots(figsize=(6, 6))
    for o in scene["objects"]:
        if o["shape"] == "cylinder":
            ax.add_patch(Circle((o["x"], o["y"]), o["radius"], color=o["rgb"], ec="k"))
        else:
            hx, hy = o["half_extents"]
            c, s = math.cos(o["yaw"]), math.sin(o["yaw"])
            ax.add_patch(Polygon([(o["x"] + c * dx - s * dy, o["y"] + s * dx + c * dy)
                                  for dx, dy in [(hx, hy), (-hx, hy), (-hx, -hy), (hx, -hy)]], color=o["rgb"], ec="k"))
        if o["role"] in ("target", "decoy", "red_distractor"):
            ax.text(o["x"], o["y"] + 0.35, o["id"], ha="center", fontsize=7)
    if traj:
        xs, ys = [p[1] for p in traj], [p[2] for p in traj]
        ax.plot(xs, ys, "m-", lw=1.5)
        ax.plot(xs[0], ys[0], "go", ms=8, label="start")
        ax.plot(xs[-1], ys[-1], "rx", ms=10, label="end")
        ax.add_patch(Circle((xs[-1], ys[-1]), C.ROBOT_RADIUS, fill=False, ec="r"))
        ax.legend(loc="lower right", fontsize=8)
    h = C.ARENA_SIZE / 2 + C.WALL_THICKNESS
    ax.set_xlim(-h, h)
    ax.set_ylim(-h, h)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=9)
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    a = ap.parse_args()
    rows = {}
    for r in csv.DictReader(open(os.path.join(REPO, "results", "trials.csv"))):
        if r["tag"] == a.tag:
            rows[r["seed"]] = r                       # latest row per seed
    out_dir = os.path.join(REPO, "results", "failures")
    os.makedirs(out_dir, exist_ok=True)
    for seed, r in sorted(rows.items(), key=lambda kv: int(kv[0])):
        if r["success"] == "1":
            continue
        run = json.load(open(os.path.join(REPO, "results", "runs", a.tag, f"seed_{seed}.json")))
        states = [(t, m) for t, m in run["status"] if m.startswith("STATE") or m.startswith("TARGET")]
        compact = []
        for t, m in states:
            if not compact or compact[-1][1] != m:
                compact.append((t, m))
        seq = " -> ".join(f"{m.split()[-1] if m.startswith('STATE') else 'REACHED'}@{t:.0f}s" for t, m in compact)
        scene = generate_scene(int(seed))
        png = os.path.join(out_dir, f"{a.tag}_seed{seed}.png")
        draw(scene, run["trajectory"], f"{a.tag} seed {seed}: {r['fail_reason']}, final range {r['final_range_m']} m, "
             f"approached {r['approached'] or '-'}", png)
        print(f"seed {seed}: {r['fail_reason']} | condition {r['condition']} | final range {r['final_range_m']} m, "
              f"heading {r['final_heading_deg']} deg, approached {r['approached'] or '-'}")
        print(f"   states: {seq[:400]}")
        print(f"   plot: {png}")


if __name__ == "__main__":
    main()
