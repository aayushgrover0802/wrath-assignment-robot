"""Fast closed-loop trial WITHOUT ROS: same simulator, same odometry model,
same core.mission.Mission as the ROS brain, stepped in lockstep.

  python eval/headless_trial.py --seed 3                         # YOLO (models/chair_yolo11n_416.onnx)
  python eval/headless_trial.py --seed 3 --oracle                # perfect chair boxes from the segmentation mask
  python eval/headless_trial.py --seeds 0-19 --oracle            # quick batch

For debugging and fast iteration only. The submitted results come from run.py
(ROS 2, real time), where CPU latency really costs sim time.
"""
import argparse
import math
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import numpy as np  # noqa: E402

import config as C  # noqa: E402
from core.mission import Mission  # noqa: E402
from core.odometry import NoisyWheelOdometry  # noqa: E402
from sim.diff_drive import DiffDrive  # noqa: E402
from sim.pb_world import PyBulletWorld  # noqa: E402
from sim.run_sim import robot_contacts  # noqa: E402
from sim.scene_gen import generate_scene  # noqa: E402
from sim.scorer import score  # noqa: E402


class OracleDetector:
    """Chair boxes straight from the segmentation mask (what a perfect detector would return)."""
    def __init__(self, world):
        self.world, self.seg, self.last_ms = world, None, 0.0
        self.chairs = [world.obj_to_body[o["id"]] for o in world.scene["objects"] if o["shape"] == "chair"]

    def __call__(self, rgb):
        out = []
        for b in self.chairs:
            ys, xs = np.nonzero(self.seg == b)
            if len(xs) >= 80:
                out.append(dict(box=[float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)],
                                conf=0.9))
        return out


def run(seed, oracle, model, range_method, verbose):
    scene = generate_scene(seed)
    world = PyBulletWorld(scene)
    r0 = scene["robot"]
    robot = DiffDrive(r0["x"], r0["y"], r0["yaw"])
    n = scene["odom_noise"]
    odom = NoisyWheelOdometry(n["scale_err_left"], n["scale_err_right"], n["heading_drift"])
    if oracle:
        det = OracleDetector(world)
    else:
        from core.detector import YoloOnnxDetector
        det = YoloOnnxDetector(model)
    mission = Mission(det, range_method=range_method, log=(print if verbose else (lambda *a: None)))
    img_rng = np.random.default_rng(seed + 1000)
    t, k, v, w = 0.0, 0, 0.0, 0.0
    declared, contact, stopped, status = None, None, True, []
    odom.update(0.0, 0.0, 0.0)
    while t < C.MAX_SIM_TIME + 1.0:
        robot.step(v, w, C.SIM_DT)
        world.set_robot_pose(robot.x, robot.y, robot.yaw)
        t += C.SIM_DT
        k += 1
        pose = odom.update(robot.wheel_l, robot.wheel_r, t)
        hits = robot_contacts(world, robot, scene["objects"])
        if hits:
            contact = (round(t, 2), hits)
            break
        if declared is not None:
            if abs(robot.v) > 0.05 or abs(robot.w) > 0.1:
                stopped = False
            if t >= declared + 1.0:
                break
        elif t >= C.MAX_SIM_TIME:
            break
        if k % 2 == 0:                          # 10 Hz: scan + image + control tick
            mission.on_scan(pose, world.scan(robot.x, robot.y, robot.yaw), world.lidar_angle_min,
                            world.lidar_angle_inc)
            rgb, seg = world.render(robot.x, robot.y, robot.yaw)
            if scene["image_noise_sigma"] > 0:
                rgb = np.clip(rgb.astype(np.float32) + img_rng.normal(0, scene["image_noise_sigma"], rgb.shape),
                              0, 255).astype(np.uint8)
            if oracle:
                det.seg = seg
            v, w, ev = mission.step(t, pose, rgb)
            for e in ev:
                status.append((round(t, 2), e))
                if verbose:
                    print(f"[{t:6.2f}] {e}")
                if e.startswith("TARGET_REACHED") and declared is None:
                    declared = t
    world.close()
    row = score(scene, robot.x, robot.y, robot.yaw, declared_at=declared, contact=contact, t_end=t,
                stopped=stopped, status_log=status, tag="headless")
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int)
    ap.add_argument("--seeds", help="e.g. 0-19")
    ap.add_argument("--oracle", action="store_true")
    ap.add_argument("--model", default=os.path.join(REPO, "models", "chair_yolo11n_416.onnx"))
    ap.add_argument("--range-method", default="ground", choices=["ground", "height"])
    a = ap.parse_args()
    seeds = [a.seed] if a.seed is not None else range(int(a.seeds.split("-")[0]), int(a.seeds.split("-")[1]) + 1)
    rows = []
    for s in seeds:
        t0 = time.perf_counter()
        r = run(s, a.oracle, a.model, a.range_method, verbose=a.seed is not None)
        rows.append(r)
        print(f"seed {s:3d}: success={r['success']} reason={r['fail_reason'] or '-':12s} t={r['time_s']:6.1f}s "
              f"range={r['final_range_m']:.3f} heading={r['final_heading_deg']:+.1f} approached={r['approached']} "
              f"collided={r['collided_with']} ({time.perf_counter() - t0:.0f}s wall)", flush=True)
    if len(rows) > 1:
        print(f"success {sum(r['success'] for r in rows)}/{len(rows)}, wrong target "
              f"{sum(r['wrong_target'] for r in rows)}, collisions {sum(r['collision'] for r in rows)}")


if __name__ == "__main__":
    main()
