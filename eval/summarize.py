#!/usr/bin/env python3
"""Turn results/trials.csv into the brief's results table (section 4.2), one block per tag.

  python eval/summarize.py            # -> prints + writes results/summary.md
"""
import csv
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def block(tag, rows):
    n = len(rows)
    succ = [r for r in rows if r["success"] == "1"]
    rng_err = np.abs([f(r["range_err_m"]) for r in succ]) if succ else np.array([])
    head = np.abs([f(r["final_heading_deg"]) for r in succ]) if succ else np.array([])
    times = [f(r["time_s"]) for r in succ]
    lm = [f(r["loop_mean_ms"]) for r in rows if f(r["loop_mean_ms"]) is not None]
    lw = [f(r["loop_worst_ms"]) for r in rows if f(r["loop_worst_ms"]) is not None]
    hz = [f(r["loop_hz"]) for r in rows if f(r["loop_hz"]) is not None]
    reasons = {}
    for r in rows:
        if r["fail_reason"]:
            reasons[r["fail_reason"]] = reasons.get(r["fail_reason"], 0) + 1

    def med_worst(a, unit):
        return f"{np.median(a):.3f} {unit} / {np.max(a):.3f} {unit}" if len(a) else "n/a"
    lines = [f"### {tag} ({n} trials, seeds {', '.join(sorted({r['seed'] for r in rows}, key=int))})", "",
             "| Metric | Result |", "|---|---|",
             f"| Success rate | {len(succ)}/{n} = {100 * len(succ) / n:.0f} % |",
             f"| Wrong-target rate (stopped at a decoy) | {sum(r['wrong_target'] == '1' for r in rows)}/{n} |",
             f"| Final range error, median / worst (successes) | {med_worst(rng_err, 'm')} |",
             f"| Final heading error, median / worst (successes) | {med_worst(head, 'deg')} |",
             f"| Time to reach target, median (successes) | {np.median(times):.1f} s |" if times else
             "| Time to reach target, median | n/a |",
             f"| Collisions, total | {sum(r['collision'] == '1' for r in rows)} |",
             f"| Loop rate on CPU | {np.mean(hz):.1f} Hz achieved; perception+control cycle mean {np.mean(lm):.1f} ms, "
             f"worst {np.max(lw):.1f} ms |" if lm else "| Loop rate on CPU | n/a |",
             f"| Failure reasons | {reasons or 'none'} |", ""]
    return "\n".join(lines)


def main():
    path = os.path.join(REPO, "results", "trials.csv")
    if not os.path.exists(path):
        sys.exit("no results/trials.csv yet")
    latest = {}
    for r in csv.DictReader(open(path)):               # keep the LAST run of each (tag, seed)
        latest[(r["tag"], r["seed"])] = r
    rows = list(latest.values())
    tags = []
    for r in rows:
        if r["tag"] not in tags:
            tags.append(r["tag"])
    out = ["# Closed-loop results", ""] + [block(t, [r for r in rows if r["tag"] == t]) for t in tags]
    text = "\n".join(out)
    with open(os.path.join(REPO, "results", "summary.md"), "w") as fh:
        fh.write(text)
    print(text)


if __name__ == "__main__":
    main()
