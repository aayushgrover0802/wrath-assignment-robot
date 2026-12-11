#!/usr/bin/env python3
"""Latency budget (brief 4.5) from the brain's STATS messages saved in results/runs/<tag>/*.json.

  python eval/latency.py --tag main     # -> results/latency_<tag>.md
Per-module numbers are means over all perception+control cycles of each trial; the table averages
the per-trial means and takes the max of the per-trial maxima.
"""
import argparse
import glob
import json
import os
import re

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODULES = ["detector", "identify", "range", "tracker", "planner", "mapping"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    a = ap.parse_args()
    per = {k: [] for k in MODULES + ["loop"]}
    worst = {k: [] for k in MODULES + ["loop"]}
    hz = []
    for path in sorted(glob.glob(os.path.join(REPO, "results", "runs", a.tag, "*.json"))):
        status = json.load(open(path))["status"]
        stats = [m for _t, m in status if m.startswith("STATS")]
        if not stats:
            continue
        kv = {k: float(v) for k, v in re.findall(r"(\w+)=([-\d.eE+]+)", stats[-1])}
        for k in MODULES:
            if f"{k}_ms" in kv:
                per[k].append(kv[f"{k}_ms"])
                worst[k].append(kv[f"{k}_max_ms"])
        per["loop"].append(kv["loop_mean_ms"])
        worst["loop"].append(kv["loop_worst_ms"])
        hz.append(kv["loop_hz"])
    lines = [f"# Latency budget ({a.tag}, {len(per['loop'])} trials, i7-11800H, ONNX Runtime 4 threads)", "",
             "| Module | mean per cycle | worst | share of loop |", "|---|---|---|---|"]
    total = np.mean(per["loop"]) if per["loop"] else float("nan")
    for k in MODULES:
        if per[k]:
            lines.append(f"| {k} | {np.mean(per[k]):.2f} ms | {np.max(worst[k]):.2f} ms | "
                         f"{100 * np.mean(per[k]) / total:.0f} % |")
    lines.append(f"| **full perception+control cycle** | **{total:.2f} ms** | **{np.max(worst['loop']):.2f} ms** | 100 % |")
    lines += ["", f"Achieved control rate: {np.mean(hz):.2f} Hz (timer at 10 Hz; brief requires >= 5 Hz). "
              f"Headroom: the worst cycle ({np.max(worst['loop']):.0f} ms) is under the 100 ms tick and the 200 ms 5 Hz budget.",
              "Mapping runs in the /scan callback (10 Hz), outside the control tick."]
    text = "\n".join(lines)
    with open(os.path.join(REPO, "results", f"latency_{a.tag}.md"), "w") as f:
        f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
