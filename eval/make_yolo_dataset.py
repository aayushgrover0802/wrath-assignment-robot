"""Training data for fine-tuning the chair detector, auto-labelled from the
segmentation mask. ONE class, 'chair' (red chair AND decoys): the detector's
job is "is this a chair", colour is the red check's job. Red barrels/boxes and
obstacles appear unlabelled, i.e. as negatives.

  python eval/make_yolo_dataset.py            # train seeds 200-279, val seeds 280-289 -> data/yolo/

Seeds are disjoint from the offline test set (100-129) and the trials (0-19).
"""
import argparse
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import config as C  # noqa: E402
from eval.capture_dataset import sample_pose  # noqa: E402
from sim.pb_world import PyBulletWorld  # noqa: E402
from sim.scene_gen import generate_scene  # noqa: E402

MIN_PX = 80          # label a chair if at least this many pixels are visible


def write_split(split, seeds, per_seed, out):
    img_dir, lab_dir = os.path.join(out, "images", split), os.path.join(out, "labels", split)
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lab_dir, exist_ok=True)
    n_img = n_box = 0
    for seed in seeds:
        scene = generate_scene(seed)
        world = PyBulletWorld(scene)
        chairs = [o for o in scene["objects"] if o["shape"] == "chair"]
        rng = np.random.default_rng(seed + 7000)
        img_rng = np.random.default_rng(seed + 1000)
        for i in range(per_seed):
            focus = chairs[0] if rng.random() < 0.6 else chairs[int(rng.integers(len(chairs)))]
            pose = sample_pose(rng, scene, focus, d_range=(0.7, 7.0), p_random_yaw=0.3)
            if pose is None:
                continue
            rgb, seg = world.render(*pose)
            sigma = scene["image_noise_sigma"] or (rng.uniform(0, 12) if rng.random() < 0.3 else 0.0)
            if sigma > 0:
                rgb = np.clip(rgb.astype(np.float32) + img_rng.normal(0, sigma, rgb.shape), 0, 255).astype(np.uint8)
            lines = []
            for o in chairs:
                ys, xs = np.nonzero(seg == world.obj_to_body[o["id"]])
                if len(xs) < MIN_PX:
                    continue
                x1, y1, x2, y2 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
                lines.append(f"0 {(x1 + x2) / 2 / C.IMG_W:.6f} {(y1 + y2) / 2 / C.IMG_H:.6f} "
                             f"{(x2 - x1) / C.IMG_W:.6f} {(y2 - y1) / C.IMG_H:.6f}")
            name = f"s{seed:03d}_{i:02d}"
            cv2.imwrite(os.path.join(img_dir, name + ".jpg"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 92])
            with open(os.path.join(lab_dir, name + ".txt"), "w") as f:
                f.write("\n".join(lines))
            n_img += 1
            n_box += len(lines)
        world.close()
    print(f"{split}: {n_img} images, {n_box} chair boxes", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-seeds", default="200-279")
    ap.add_argument("--val-seeds", default="280-289")
    ap.add_argument("--per-seed", type=int, default=10)
    ap.add_argument("--out", default=os.path.join(REPO, "data", "yolo"))
    a = ap.parse_args()
    rs = lambda s: range(int(s.split("-")[0]), int(s.split("-")[1]) + 1)  # noqa: E731
    write_split("train", rs(a.train_seeds), a.per_seed, a.out)
    write_split("val", rs(a.val_seeds), a.per_seed, a.out)
    with open(os.path.join(a.out, "data.yaml"), "w") as f:
        f.write(f"path: {os.path.abspath(a.out)}\ntrain: images/train\nval: images/val\nnames:\n  0: chair\n")
    print("wrote", os.path.join(a.out, "data.yaml"))


if __name__ == "__main__":
    main()
