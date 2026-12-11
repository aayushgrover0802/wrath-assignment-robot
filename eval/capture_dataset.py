"""Offline perception dataset, auto-labelled from ground truth (brief 4.1).

  python eval/capture_dataset.py                 # 30 seeds x 10 frames = 300 frames -> data/perception/

Seeds 100..129 by default: deliberately disjoint from the closed-loop trial
seeds (0..19), so perception numbers are not measured on the trial scenes.
For each frame the robot is placed at a random collision-free pose 1-6 m from
the red chair, mostly facing it (+/-25 deg so it also appears near the image
edges), and 20 % of frames face a random direction (negatives / decoys only).
Labels come from PyBullet's segmentation mask (visible-pixel bounding box per
object) and from the scene geometry (range to nearest footprint point, bearing
to centre). Lighting/noise conditions are the per-seed ones used in trials.
"""
import argparse
import json
import math
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import config as C  # noqa: E402
from sim.geometry import first_collision, footprint_distance, wrap  # noqa: E402
from sim.pb_world import PyBulletWorld  # noqa: E402
from sim.scene_gen import generate_scene  # noqa: E402

LABEL_ROLES = ("target", "decoy", "red_distractor")


def frame_labels(world, scene, seg, x, y, yaw):
    eye, _ = world.camera_pose(x, y, yaw)
    labels = []
    for o in scene["objects"]:
        if o["role"] not in LABEL_ROLES:
            continue
        mask = seg == world.obj_to_body[o["id"]]
        n = int(mask.sum())
        rng = footprint_distance(eye[0], eye[1], o)
        brg = math.degrees(wrap(math.atan2(o["y"] - eye[1], o["x"] - eye[0]) - yaw))
        lab = dict(id=o["id"], role=o["role"], shape=o["shape"], color=o["color"], pixels=n,
                   range=round(rng, 4), bearing_deg=round(brg, 3), box=None, truncated=False)
        if n > 0:
            ys, xs = np.nonzero(mask)
            x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
            lab["box"] = [x1, y1, x2, y2]
            lab["truncated"] = bool(x1 <= 1 or y1 <= 1 or x2 >= C.IMG_W - 1 or y2 >= C.IMG_H - 1)
        labels.append(lab)
    return labels


def sample_pose(rng, scene, target, d_range=(1.0, 6.0), p_random_yaw=0.2):
    objs = scene["objects"]
    lim = C.ARENA_SIZE / 2 - C.ROBOT_RADIUS - 0.05
    for _ in range(500):
        d = rng.uniform(*d_range)                      # camera -> chair centre-ish
        a = rng.uniform(-math.pi, math.pi)
        cx, cy = target["x"] + d * math.cos(a), target["y"] + d * math.sin(a)
        look = math.atan2(target["y"] - cy, target["x"] - cx)
        yaw = rng.uniform(-math.pi, math.pi) if rng.random() < p_random_yaw else look + math.radians(rng.uniform(-25, 25))
        x, y = cx - C.CAM_FORWARD * math.cos(yaw), cy - C.CAM_FORWARD * math.sin(yaw)
        if abs(x) > lim or abs(y) > lim:
            continue
        if first_collision(x, y, C.ROBOT_RADIUS + 0.05, objs) is None:
            return x, y, yaw
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="100-129")
    ap.add_argument("--per-seed", type=int, default=10)
    ap.add_argument("--out", default=os.path.join(REPO, "data", "perception"))
    a = ap.parse_args()
    lo, hi = map(int, a.seeds.split("-"))
    os.makedirs(os.path.join(a.out, "images"), exist_ok=True)
    frames = []
    for seed in range(lo, hi + 1):
        scene = generate_scene(seed)
        world = PyBulletWorld(scene)
        target = next(o for o in scene["objects"] if o["role"] == "target")
        rng = np.random.default_rng(seed + 5000)
        img_rng = np.random.default_rng(seed + 1000)
        for i in range(a.per_seed):
            pose = sample_pose(rng, scene, target)
            if pose is None:
                continue
            x, y, yaw = pose
            rgb, seg = world.render(x, y, yaw)
            if scene["image_noise_sigma"] > 0:
                rgb = np.clip(rgb.astype(np.float32) + img_rng.normal(0, scene["image_noise_sigma"], rgb.shape),
                              0, 255).astype(np.uint8)
            name = f"s{seed:03d}_{i:02d}.png"
            cv2.imwrite(os.path.join(a.out, "images", name), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            frames.append(dict(image=name, seed=seed, condition=scene["condition"],
                               robot=[round(x, 4), round(y, 4), round(yaw, 4)],
                               objects=frame_labels(world, scene, seg, x, y, yaw)))
        world.close()
        print(f"seed {seed}: {len(frames)} frames so far", flush=True)
    with open(os.path.join(a.out, "labels.json"), "w") as f:
        json.dump(frames, f)
    vis = sum(any(o["role"] == "target" and o["pixels"] >= 300 for o in fr["objects"]) for fr in frames)
    print(f"wrote {len(frames)} frames to {a.out}; target visible (>=300 px) in {vis}")


if __name__ == "__main__":
    main()
