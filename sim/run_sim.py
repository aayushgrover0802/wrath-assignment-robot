"""Simulator process (PyBullet + ROS 2). Normally started by run.py; can run alone:

  python sim/run_sim.py --seed 7 --gui          # watch it (top-down PyBullet window)
  python sim/run_sim.py --seed 7 --no-ros       # self-test without ROS: spins in place, prints timings

Publishes the topic contract in sim/ros_bridge.py, applies /cmd_vel to the
kinematic diff-drive base, and ends the trial on the first of:
  * TARGET_REACHED on /mission_status -> keep simulating 1 s (must stay stopped), then score
  * first contact (collision)          -> score immediately (failure)
  * --max-time of sim time (120 s)     -> timeout
The result is appended to results/trials.csv; trajectory + brain messages go to
results/runs/<tag>/seed_<N>.json for plots and failure analysis.
"""
import argparse
import csv
import json
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import numpy as np  # noqa: E402

import config as C  # noqa: E402
from sim.diff_drive import DiffDrive  # noqa: E402
from sim.geometry import first_collision  # noqa: E402
from sim.pb_world import PyBulletWorld  # noqa: E402
from sim.scene_gen import generate_scene  # noqa: E402
from sim.scorer import CSV_FIELDS, score  # noqa: E402

SETTLE_TIME = 1.0      # s after TARGET_REACHED during which the robot must stay stopped


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gui", action="store_true", help="open the PyBullet window")
    ap.add_argument("--max-time", type=float, default=C.MAX_SIM_TIME, help="sim seconds")
    ap.add_argument("--cam-pitch-deg", type=float, default=0.0,
                    help="stress test: camera pitched DOWN by this much; the brain is not told")
    ap.add_argument("--odom-noise-scale", type=float, default=1.0, help="logged only (noise is applied by run.py)")
    ap.add_argument("--realtime", type=float, default=1.0,
                    help="cap sim speed at this multiple of wall clock (0 = as fast as possible)")
    ap.add_argument("--wait-ready", type=float, default=0.0,
                    help="hold sim time at 0 until the brain publishes READY (max this many wall seconds)")
    ap.add_argument("--tag", default="manual", help="label for this run in trials.csv (e.g. main, ablation)")
    ap.add_argument("--no-ros", action="store_true", help="self-test without ROS")
    ap.add_argument("--out", default=os.path.join(REPO, "results"))
    return ap.parse_args(argv)


def robot_contacts(world, robot, objects):
    """Simulator contact query PLUS footprint overlap. The second part matters
    because the 0.26 m robot physically fits under a 0.40 m chair seat; we
    still count driving into a chair's footprint as a collision (stricter)."""
    hits = set(world.contacts())
    fp = first_collision(robot.x, robot.y, C.ROBOT_RADIUS, objects)
    if fp is not None:
        hits.add(fp)
    return sorted(hits)


def write_results(args, row, traj, status_log):
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "trials.csv")
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)
    run_dir = os.path.join(args.out, "runs", args.tag)
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, f"seed_{args.seed}.json"), "w") as f:
        json.dump(dict(row=row, trajectory=traj, status=status_log), f)


def main(argv=None):
    args = parse_args(argv)
    scene = generate_scene(args.seed)
    os.makedirs(os.path.join(args.out, "scenes"), exist_ok=True)
    with open(os.path.join(args.out, "scenes", f"seed_{args.seed}.json"), "w") as f:
        json.dump(scene, f, indent=1)

    world = PyBulletWorld(scene, gui=args.gui, cam_pitch_down_deg=args.cam_pitch_deg)
    r0 = scene["robot"]
    robot = DiffDrive(r0["x"], r0["y"], r0["yaw"])
    world.set_robot_pose(robot.x, robot.y, robot.yaw)
    img_rng = np.random.default_rng(args.seed + 1000)
    noise_sigma = scene["image_noise_sigma"]

    bridge = None
    if not args.no_ros:
        import rclpy
        from sim.ros_bridge import SimBridge, spin_once
        rclpy.init()
        bridge = SimBridge()
        if args.wait_ready > 0:                       # brain loads its model on its own clock
            w0 = time.perf_counter()
            while time.perf_counter() - w0 < args.wait_ready:
                bridge.publish_clock(0.0)
                spin_once(bridge)
                if any(m.startswith("READY") for _t, m in bridge.status_log):
                    break
                time.sleep(0.05)
            print(f"[sim] brain ready after {time.perf_counter() - w0:.1f}s wall", flush=True)

    print(f"[sim] seed={args.seed} tag={args.tag} condition={scene['condition']} "
          f"noise_sigma={noise_sigma:.1f} max_time={args.max_time:.0f}s", flush=True)
    t, k = 0.0, 0
    wall0 = time.perf_counter()
    last_report = 0.0
    t_render = t_scan = 0.0
    n_render = n_scan = 0
    contact = None             # (t, [ids])
    declared_at = None
    stopped = True
    traj = []

    try:
        while t < args.max_time + SETTLE_TIME:
            if bridge is not None:
                spin_once(bridge)
                v_cmd, w_cmd = bridge.current_cmd()
                if declared_at is None and bridge.target_reached_at is not None:
                    declared_at = bridge.target_reached_at
                    print(f"[sim] TARGET_REACHED declared at t={declared_at:.2f}s", flush=True)
            else:
                v_cmd, w_cmd = 0.0, 0.6                  # self-test: spin in place
            robot.step(v_cmd, w_cmd, C.SIM_DT)
            world.set_robot_pose(robot.x, robot.y, robot.yaw)
            t += C.SIM_DT
            k += 1
            if k % 4 == 0:
                traj.append([round(t, 2), round(robot.x, 3), round(robot.y, 3), round(robot.yaw, 3)])

            hits = robot_contacts(world, robot, scene["objects"])
            if hits:
                contact = (round(t, 2), hits)
                print(f"[sim] CONTACT at t={t:.2f}s with {hits} -> trial over", flush=True)
                break
            if declared_at is not None:
                if abs(robot.v) > 0.05 or abs(robot.w) > 0.1:
                    stopped = False
                if t >= declared_at + SETTLE_TIME:
                    break
            elif t >= args.max_time:
                print("[sim] timeout", flush=True)
                break

            if bridge is not None:
                bridge.publish_clock(t)
                bridge.publish_joint_states(t, robot)
                bridge.publish_gt(t, robot.x, robot.y, robot.yaw)

            if k % C.LIDAR_EVERY == 0:
                t0 = time.perf_counter()
                ranges = world.scan(robot.x, robot.y, robot.yaw)
                t_scan += time.perf_counter() - t0
                n_scan += 1
                if bridge is not None:
                    bridge.publish_scan(t, ranges, world.lidar_angle_min, world.lidar_angle_inc)

            if k % C.CAMERA_EVERY == 0:
                t0 = time.perf_counter()
                rgb, _seg = world.render(robot.x, robot.y, robot.yaw)
                if noise_sigma > 0:
                    rgb = np.clip(rgb.astype(np.float32) + img_rng.normal(0, noise_sigma, rgb.shape),
                                  0, 255).astype(np.uint8)
                t_render += time.perf_counter() - t0
                n_render += 1
                if bridge is not None:
                    bridge.publish_image(t, rgb)

            # never run faster than `realtime` x wall clock, so the brain's real
            # CPU latency maps onto sim time honestly
            if args.realtime > 0:
                ahead = t / args.realtime - (time.perf_counter() - wall0)
                if ahead > 0:
                    time.sleep(ahead)
            if t - last_report >= 5.0 - 1e-9:
                last_report = t
                print(f"[sim] t={t:6.1f}s  RTF={t / max(time.perf_counter() - wall0, 1e-6):.2f}  "
                      f"render={1000 * t_render / max(n_render, 1):.0f}ms  "
                      f"scan={1000 * t_scan / max(n_scan, 1):.1f}ms  "
                      f"pose=({robot.x:+.2f},{robot.y:+.2f},{robot.yaw:+.2f})", flush=True)
    except KeyboardInterrupt:
        print("[sim] interrupted", flush=True)
    finally:
        status_log = list(bridge.status_log) if bridge is not None else []
        row = score(scene, robot.x, robot.y, robot.yaw, declared_at=declared_at, contact=contact, t_end=t,
                    stopped=stopped, status_log=status_log, tag=args.tag, cam_pitch_deg=args.cam_pitch_deg,
                    odom_noise_scale=args.odom_noise_scale, wall_time_s=time.perf_counter() - wall0)
        if not args.no_ros:
            write_results(args, row, traj, status_log)
        print("[sim] RESULT " + json.dumps(row), flush=True)
        if bridge is not None:
            import rclpy
            bridge.destroy_node()
            rclpy.shutdown()
        world.close()


if __name__ == "__main__":
    main()
