"""Simulator process (PyBullet + ROS 2). System python 3.10, ROS 2 Humble sourced.

  python3 sim/run_sim.py --seed 7 --gui          # watch it (top-down PyBullet window)
  python3 sim/run_sim.py --seed 7                # headless, for batch trials
  python3 sim/run_sim.py --seed 7 --no-ros       # self-test without ROS: spins in place, prints timings

Publishes the topic contract in sim/ros_bridge.py and applies /cmd_vel to the
kinematic diff-drive base. Stage 1: no scoring yet (Stage 2 adds sim/scorer.py).
"""
import argparse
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


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gui", action="store_true", help="open the PyBullet window")
    ap.add_argument("--max-time", type=float, default=C.MAX_SIM_TIME, help="sim seconds")
    ap.add_argument("--cam-pitch-deg", type=float, default=0.0,
                    help="stress test: camera pitched DOWN by this much; the brain is not told")
    ap.add_argument("--realtime", type=float, default=1.0,
                    help="cap sim speed at this multiple of wall clock (0 = as fast as possible)")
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

    print(f"[sim] seed={args.seed} condition={scene['condition']} "
          f"noise_sigma={noise_sigma:.1f} max_time={args.max_time:.0f}s", flush=True)
    t, k = 0.0, 0
    wall0 = time.perf_counter()
    last_report = 0.0
    t_render, t_scan, n_render, n_scan = 0.0, 0.0, 0, 0
    first_contact = None

    try:
        while t < args.max_time:
            if bridge is not None:
                spin_once(bridge)
                v_cmd, w_cmd = bridge.current_cmd()
            else:
                v_cmd, w_cmd = 0.0, 0.6          # self-test: spin in place
            robot.step(v_cmd, w_cmd, C.SIM_DT)
            world.set_robot_pose(robot.x, robot.y, robot.yaw)
            t += C.SIM_DT
            k += 1

            if first_contact is None:
                hits = robot_contacts(world, robot, scene["objects"])
                if hits:
                    first_contact = (t, hits)
                    print(f"[sim] CONTACT at t={t:.2f}s with {hits}", flush=True)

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
            wall = time.perf_counter() - wall0
            if args.realtime > 0:
                ahead = t / args.realtime - wall
                if ahead > 0:
                    time.sleep(ahead)
            if t - last_report >= 5.0 - 1e-9:
                last_report = t
                print(f"[sim] t={t:6.1f}s  RTF={t / max(time.perf_counter() - wall0, 1e-6):.2f}  "
                      f"render={1000 * t_render / max(n_render, 1):.0f}ms  "
                      f"scan={1000 * t_scan / max(n_scan, 1):.1f}ms  "
                      f"pose=({robot.x:+.2f},{robot.y:+.2f},{robot.yaw:+.2f})", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        print(f"[sim] done at t={t:.1f}s, first contact: {first_contact}", flush=True)
        if bridge is not None:
            import rclpy
            bridge.destroy_node()
            rclpy.shutdown()
        world.close()


if __name__ == "__main__":
    main()
