#!/usr/bin/env python3
"""One command per trial (brief, section 5):

  python run.py --seed 7              # full trial: simulator + noisy odometry + brain, appends to results/trials.csv
  python run.py --seed 7 --gui        # same, with the PyBullet window
  python run.py --seed 7 --no-brain   # simulator + odometry only (drive it yourself with /cmd_vel)

Stress options (the brain is never told about them):
  --cam-pitch-deg 5       camera pitched down 5 deg
  --odom-noise-scale 2    odometry errors doubled
Anything after `--` is passed to the brain, e.g.  -- --range-method height

Needs ROS 2 sourced and the venv active:  source scripts/env.sh
"""
import argparse
import os
import signal
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO)

from sim.scene_gen import generate_scene  # noqa: E402


def stop(proc, name):
    if proc is None or proc.poll() is not None:
        return
    proc.send_signal(signal.SIGINT)
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        print(f"[run] killing {name}", flush=True)
        proc.kill()


def main():
    argv = sys.argv[1:]
    brain_extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, brain_extra = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--gui", action="store_true")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--max-time", type=float, default=120.0)
    ap.add_argument("--cam-pitch-deg", type=float, default=0.0)
    ap.add_argument("--odom-noise-scale", type=float, default=1.0)
    ap.add_argument("--realtime", type=float, default=1.0)
    ap.add_argument("--no-brain", action="store_true")
    a = ap.parse_args(argv)

    if "ROS_DISTRO" not in os.environ:
        sys.exit("ROS 2 is not sourced. Run:  source scripts/env.sh")

    noise = generate_scene(a.seed)["odom_noise"]
    py = sys.executable
    procs = {}
    try:
        procs["odom"] = subprocess.Popen(
            [py, os.path.join(REPO, "nodes", "noisy_odom.py"),
             "--scale-err-left", str(noise["scale_err_left"] * a.odom_noise_scale),
             "--scale-err-right", str(noise["scale_err_right"] * a.odom_noise_scale),
             "--heading-drift", str(noise["heading_drift"] * a.odom_noise_scale)])
        if not a.no_brain:
            procs["brain"] = subprocess.Popen(
                [py, os.path.join(REPO, "nodes", "brain.py"), "--seed", str(a.seed), "--tag", a.tag] + brain_extra)
        sim_cmd = [py, os.path.join(REPO, "sim", "run_sim.py"), "--seed", str(a.seed), "--tag", a.tag,
                   "--max-time", str(a.max_time), "--cam-pitch-deg", str(a.cam_pitch_deg),
                   "--odom-noise-scale", str(a.odom_noise_scale), "--realtime", str(a.realtime)]
        if a.gui:
            sim_cmd.append("--gui")
        if not a.no_brain:
            sim_cmd += ["--wait-ready", "60"]
        time.sleep(0.5)
        procs["sim"] = subprocess.Popen(sim_cmd)
        procs["sim"].wait()
    except KeyboardInterrupt:
        pass
    finally:
        for name in ("sim", "brain", "odom"):
            stop(procs.get(name), name)


if __name__ == "__main__":
    main()
