#!/usr/bin/env python3
"""Run many seeded trials through the real ROS 2 pipeline (run.py), one after another.

  python eval/batch.py --seeds 0-19 --tag main
  python eval/batch.py --seeds 0-19 --tag ablation_height -- --range-method height
  python eval/batch.py --seeds 0-9 --tag stress_pitch5 --cam-pitch-deg 5
  python eval/batch.py --seeds 0-9 --tag stress_det2hz -- --detector-hz 2

Each trial appends one row to results/trials.csv. Then: python eval/summarize.py
"""
import os
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    argv = sys.argv[1:]
    passthrough = []
    if "--" in argv:
        i = argv.index("--")
        argv, passthrough = argv[:i], argv[i:]
    seeds, rest = None, []
    it = iter(argv)
    for x in it:
        if x == "--seeds":
            lo, hi = next(it).split("-")
            seeds = range(int(lo), int(hi) + 1)
        else:
            rest.append(x)
    if seeds is None:
        sys.exit("usage: eval/batch.py --seeds 0-19 [--tag T] [run.py options] [-- brain options]")
    with open(os.path.join(REPO, "results", "seeds.txt"), "a") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M')} {' '.join(sys.argv[1:])}\n")
    for s in seeds:
        t0 = time.time()
        print(f"=== seed {s} ===", flush=True)
        subprocess.run([sys.executable, os.path.join(REPO, "run.py"), "--seed", str(s)] + rest + passthrough)
        print(f"=== seed {s} done in {time.time() - t0:.0f}s ===", flush=True)
        time.sleep(1.0)                 # let DDS forget the previous trial's nodes


if __name__ == "__main__":
    main()
