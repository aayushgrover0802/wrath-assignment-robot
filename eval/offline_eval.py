"""Offline perception test (brief 4.1) on the auto-labelled dataset.

  python eval/offline_eval.py --model models/yolo11n_416.onnx
  python eval/offline_eval.py --model models/yolo11n_320.onnx
  python eval/offline_eval.py --oracle          # ground-truth boxes instead of YOLO: isolates modules 2+3

Pipeline per frame = exactly what the robot runs: detector -> red check ->
pick the reddest accepted chair -> range/bearing (both methods).
Target identification counts:
  TP  predicted box overlaps the true red chair (IoU >= 0.3)
  FP  a prediction that is not the red chair (decoy, red barrel/box, background)
  FN  red chair visible (>= 300 px) but not predicted
Writes results/perception/<model>/: summary.md, conf_sweep.csv, range_bearing.png, per_frame.csv
"""
import argparse
import csv
import json
import math
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from core.identify import RED_FRACTION_MIN, RED_SPAN_MIN, red_metrics  # noqa: E402
from core.ranging import bearing, range_ground, range_height  # noqa: E402

VISIBLE_PX = 300
BINS = [(0.0, 1.0, "<1 m"), (1.0, 2.0, "1-2 m"), (2.0, 4.0, "2-4 m"), (4.0, 6.0, "4-6 m"), (6.0, 99, ">6 m")]


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def bin_of(r):
    for lo, hi, name in BINS:
        if lo <= r < hi:
            return name
    return BINS[-1][2]


def pick_target(cands):
    """cands: [dict(box, conf, frac, span)] -> the reddest accepted one, or None."""
    ok = [c for c in cands if c["frac"] >= RED_FRACTION_MIN and c["span"] >= RED_SPAN_MIN]
    return max(ok, key=lambda c: c["frac"]) if ok else None


def classify(pred, frame):
    """'TP' / 'FP:<role>' / None (no prediction)."""
    if pred is None:
        return None
    best, best_iou = "background", 0.3
    for o in frame["objects"]:
        if o["box"] is None:
            continue
        v = iou(pred["box"], o["box"])
        if v >= best_iou:
            best, best_iou = o["role"], v
    return "TP" if best == "target" else f"FP:{best}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(REPO, "models", "yolo11n_416.onnx"))
    ap.add_argument("--oracle", action="store_true", help="use ground-truth boxes (no detector)")
    ap.add_argument("--conf", type=float, default=0.25, help="operating confidence threshold")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--data", default=os.path.join(REPO, "data", "perception"))
    a = ap.parse_args()

    frames = json.load(open(os.path.join(a.data, "labels.json")))
    name = "oracle" if a.oracle else os.path.splitext(os.path.basename(a.model))[0]
    out_dir = os.path.join(REPO, "results", "perception", name)
    os.makedirs(out_dir, exist_ok=True)

    det = None
    if not a.oracle:
        from core.detector import YoloOnnxDetector
        det = YoloOnnxDetector(a.model, conf=0.05, threads=a.threads)   # low; thresholds swept below
        det(np.zeros((480, 640, 3), np.uint8))                           # warm-up

    # ---- run the pipeline once per frame, keeping every candidate ----------
    t_det, t_id, t_rng = [], [], []
    records = []
    chair_hits = {"target": [0, 0], "decoy": [0, 0]}     # per role: [detected, visible] at --conf
    red_nonchair_as_chair = [0, 0]
    for fr in frames:
        rgb = cv2.cvtColor(cv2.imread(os.path.join(a.data, "images", fr["image"])), cv2.COLOR_BGR2RGB)
        if det is not None:
            dets = det(rgb)
            t_det.append(det.last_ms)
        else:
            dets = [dict(box=o["box"], conf=1.0) for o in fr["objects"]
                    if o["box"] is not None and o["pixels"] >= VISIBLE_PX and o["shape"] == "chair"]
        t0 = time.perf_counter()
        for d in dets:
            d["frac"], d["span"] = red_metrics(rgb, d["box"])
        t_id.append(1000 * (time.perf_counter() - t0))
        records.append((fr, dets))
        for o in fr["objects"]:
            if o["box"] is None or o["pixels"] < VISIBLE_PX:
                continue
            hit = any(d["conf"] >= a.conf and iou(d["box"], o["box"]) >= 0.3 for d in dets)
            if o["role"] in chair_hits:
                chair_hits[o["role"]][0] += hit
                chair_hits[o["role"]][1] += 1
            elif o["role"] == "red_distractor":
                red_nonchair_as_chair[0] += hit
                red_nonchair_as_chair[1] += 1

    def evaluate(conf):
        tp = fp = fn = 0
        fp_kinds, rows = {}, []
        for fr, dets in records:
            tgt = next((o for o in fr["objects"] if o["role"] == "target"), None)
            visible = tgt is not None and tgt["box"] is not None and tgt["pixels"] >= VISIBLE_PX
            pred = pick_target([d for d in dets if d["conf"] >= conf])
            c = classify(pred, fr)
            if c == "TP":
                tp += 1
            elif c is not None:
                fp += 1
                fp_kinds[c] = fp_kinds.get(c, 0) + 1
            if visible and c != "TP":
                fn += 1
            rows.append((fr, tgt, visible, pred, c))
        p = tp / (tp + fp) if tp + fp else float("nan")
        r = tp / (tp + fn) if tp + fn else float("nan")
        return p, r, tp, fp, fn, fp_kinds, rows

    # ---- confidence sweep ---------------------------------------------------
    sweep = []
    for conf in ([1.0] if a.oracle else [0.05, 0.1, 0.15, 0.25, 0.35, 0.5, 0.65]):
        p, r, tp, fp, fn, kinds, _ = evaluate(conf)
        sweep.append(dict(conf=conf, precision=round(p, 4), recall=round(r, 4), tp=tp, fp=fp, fn=fn,
                          fp_kinds=json.dumps(kinds)))
    with open(os.path.join(out_dir, "conf_sweep.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sweep[0].keys()))
        w.writeheader()
        w.writerows(sweep)

    # ---- operating point: P/R by condition and distance, range/bearing errors
    op_conf = 1.0 if a.oracle else a.conf
    p, r, tp, fp, fn, kinds, rows = evaluate(op_conf)
    by_cond, by_bin = {}, {}
    rng_rows = []
    for fr, tgt, visible, pred, c in rows:
        for key, d in ((fr["condition"], by_cond), (bin_of(tgt["range"]) if tgt else "n/a", by_bin)):
            s = d.setdefault(key, [0, 0, 0])
            s[0] += c == "TP"
            s[1] += c is not None and c != "TP"
            s[2] += visible and c != "TP"
        if c == "TP":
            t0 = time.perf_counter()
            rg, rh, br = range_ground(pred["box"]), range_height(pred["box"]), bearing(pred["box"])
            t_rng.append(1000 * (time.perf_counter() - t0))
            rng_rows.append(dict(image=fr["image"], condition=fr["condition"], true_range=tgt["range"],
                                 ground=rg, height=rh, true_bearing=tgt["bearing_deg"],
                                 bearing=math.degrees(br), truncated=tgt["truncated"]))
    with open(os.path.join(out_dir, "per_frame.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rng_rows[0].keys()) if rng_rows else ["image"])
        w.writeheader()
        w.writerows(rng_rows)

    def range_table():
        lines = ["| true range | n | ground: valid | ground: median abs err | ground: p90 | height: valid | "
                 "height: median abs err | height: p90 | bearing median abs err |",
                 "|---|---|---|---|---|---|---|---|---|"]
        for lo, hi, nm in BINS:
            sel = [x for x in rng_rows if lo <= x["true_range"] < hi]
            if not sel:
                continue
            g = np.array([abs(x["ground"] - x["true_range"]) for x in sel if x["ground"] is not None])
            h = np.array([abs(x["height"] - x["true_range"]) for x in sel if x["height"] is not None])
            b = np.array([abs(x["bearing"] - x["true_bearing"]) for x in sel])

            def fmt(v, q):
                return f"{np.percentile(v, q):.3f} m" if len(v) else "n/a"
            lines.append(f"| {nm} | {len(sel)} | {len(g)}/{len(sel)} | {fmt(g, 50)} | {fmt(g, 90)} | "
                         f"{len(h)}/{len(sel)} | {fmt(h, 50)} | {fmt(h, 90)} | {np.median(b):.2f}° |")
        return "\n".join(lines)

    # ---- plot ---------------------------------------------------------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for key, col, lab in (("ground", "tab:blue", "ground contact"), ("height", "tab:orange", "known height")):
            xs = [x["true_range"] for x in rng_rows if x[key] is not None]
            ys = [x[key] - x["true_range"] for x in rng_rows if x[key] is not None]
            ax[0].scatter(xs, ys, s=10, alpha=0.6, c=col, label=f"{lab} (valid {len(xs)}/{len(rng_rows)})")
        ax[0].axhline(0, c="k", lw=0.8)
        for lim in (-0.2, 0.2):
            ax[0].axhline(lim, c="r", ls=":", lw=0.8)
        ax[0].set_xlabel("true range to nearest chair point (m)")
        ax[0].set_ylabel("estimated - true (m)")
        ax[0].set_title("Range error (red dotted: +/-0.2 m success band)")
        ax[0].legend(fontsize=8)
        ax[1].scatter([x["true_range"] for x in rng_rows], [x["bearing"] - x["true_bearing"] for x in rng_rows],
                      s=10, alpha=0.6)
        ax[1].axhline(0, c="k", lw=0.8)
        ax[1].set_xlabel("true range (m)")
        ax[1].set_ylabel("bearing error (deg)")
        ax[1].set_title("Bearing error (box centre vs chair centre)")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "range_bearing.png"), dpi=110)
        plt.close(fig)
    except Exception as e:   # plotting must never kill the evaluation
        print(f"plot skipped: {e}")

    def ms(v):
        return f"mean {np.mean(v):.1f} ms, p95 {np.percentile(v, 95):.1f} ms, max {np.max(v):.1f} ms" if v else "n/a"

    def pr(s):
        tp_, fp_, fn_ = s
        pp = tp_ / (tp_ + fp_) if tp_ + fp_ else float("nan")
        rr = tp_ / (tp_ + fn_) if tp_ + fn_ else float("nan")
        return f"P {pp:.3f}, R {rr:.3f} (TP {tp_}, FP {fp_}, FN {fn_})"

    md = [f"# Offline perception: {name}", "",
          f"{len(frames)} frames, seeds {frames[0]['seed']}-{frames[-1]['seed']}, red chair visible (>= {VISIBLE_PX} px) "
          f"in {sum(1 for _f, t, v, _p, _c in rows if v)}.",
          f"Operating point: detector conf >= {op_conf}, red_fraction >= {RED_FRACTION_MIN}, red_span >= {RED_SPAN_MIN}.", "",
          "## Target identification", f"* **Overall: {pr((tp, fp, fn))}**",
          f"* False positives by what they hit: {json.dumps(kinds)}"]
    md += [f"* {k}: {pr(v)}" for k, v in sorted(by_cond.items())]
    md += [f"* {k}: {pr(v)}" for k, v in sorted(by_bin.items())]
    if not a.oracle:
        md += ["", "## Detector alone (COCO 'chair', IoU >= 0.3, at the operating conf)",
               f"* red chair detected in {chair_hits['target'][0]}/{chair_hits['target'][1]} visible frames",
               f"* decoy chairs detected {chair_hits['decoy'][0]}/{chair_hits['decoy'][1]}",
               f"* red barrel/box called 'chair' {red_nonchair_as_chair[0]}/{red_nonchair_as_chair[1]}",
               "", "## Confidence sweep", "| conf | precision | recall | TP | FP | FN |", "|---|---|---|---|---|---|"]
        md += [f"| {s['conf']} | {s['precision']} | {s['recall']} | {s['tp']} | {s['fp']} | {s['fn']} |" for s in sweep]
    md += ["", "## Range and bearing on true positives", range_table(), "", "![range](range_bearing.png)", "",
           "## Timing (this CPU)", f"* detector: {ms(t_det)}", f"* identification (all boxes in frame): {ms(t_id)}",
           f"* range + bearing: {ms(t_rng)}"]
    with open(os.path.join(out_dir, "summary.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\nwrote {out_dir}")


if __name__ == "__main__":
    main()
