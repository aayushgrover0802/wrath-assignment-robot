# Design note: vision-guided UGV search and approach

PyBullet + ROS 2 Humble, Python 3.10, i7-11800H laptop CPU. All numbers below come from `results/`.

## 1. Architecture

```
            ROS 2 topics (the only coupling)
 ┌───────────────── sim (PyBullet) ─────────────────┐      ┌──────────────── brain (10 Hz, sim time) ─────────────────┐
 │ seeded scene → camera 640×480 (+seg mask)        │ img  │ YOLO11n-chair (ONNX, CPU) → red check → range/bearing   │
 │ 2D LiDAR (720 rays) · kinematic diff-drive       │ scan │ → Kalman tracker (odom frame) → state machine           │
 │ perfect wheel encoders → /joint_states           │      │   SPIN / EXPLORE / APPROACH (A*) / FINAL (visual servo) │
 │ scorer: ground truth only, writes trials.csv     │◀cmd──│   / VERIFY / BACKUP → /cmd_vel, TARGET_REACHED          │
 └──────────────────────────────────────────────────┘      └──────────────────────────────────────────────────────────┘
                 noisy_odom: /joint_states → /odom (per-wheel 2–4 % scale error + 0.001–0.002 rad/s drift)
```
All algorithms live in `core/` without ROS. The same code runs in the ROS node, in the offline perception test and in a
lockstep debugging harness. `python run.py --seed N` runs one trial. The simulator holds sim time at 0 until the brain reports `READY`.

**Simulator: PyBullet.** It runs on the CPU only and installs with pip, so reviewers can rerun any seed on a plain laptop. It uses the same
Python as ROS 2 Humble. It provides real contact queries, and its segmentation mask auto-labels the perception data.
*Rejected:* Gazebo (heavier setup, and labels need plugins). The robot is **kinematic**: velocity and acceleration limits, no wheel dynamics.

## 2. Assumptions
* **"Facing the chair"** means the optical axis is within ±15° of the chair's footprint centre. Approach from any side is allowed.
* **Range** is measured from the camera to the nearest point of the chair's 2D footprint. The camera (0.30 m) is below the seat, so the legs are nearest.
* **A collision** is a simulator contact *or* any overlap with an object footprint. The robot physically fits under a chair seat, but we still
  count that. The trial ends at the first contact.
* **"Stops":** after `TARGET_REACHED`, the robot must stay below 0.05 m/s and 0.1 rad/s for 1 s. It is scored at the end of that second.
* **Scene:** the target and the decoys use the same chair geometry, so only colour separates them. Every seed has ≥ 2 decoys, a red barrel, sometimes a red box,
  6–8 obstacles and an 8 × 8 m arena. In 78 % of seeds the target starts outside the camera's FOV. Lighting is randomised for every seed. About 1/3 of seeds get a strong
  lighting change (dim + warm 2800–3800 K or bright + cool 7500–9500 K), and about 1/3 get Gaussian pixel noise (σ = 8–15).
* The perception dataset (seeds 100–129) and the detector's training data (200–289) are disjoint from the trial seeds (0–19).

## 3. Module choices

| # | Chosen | Rejected alternative | Evidence that would make us switch |
|---|---|---|---|
| 1 Detector | YOLO11n **fine-tuned** on 800 auto-labelled sim frames (class `chair`), ONNX Runtime CPU, 416 px, conf ≥ 0.25 (low: a miss costs only time, while the red check and the tracker guard against decoys) | COCO-pretrained YOLO11n. Measured target recall **0.26**, and 0 beyond 4 m | Real images (sim-to-real gap); 320 px if the CPU budget tightens (416 px already costs only 15 ms) |
| 2 Identification | HSV in the box: red fraction ≥ 0.10 (hue ±12°, saturation ≥ 170) **and** red-region span ≥ 0.6 of the box | Wide hue window (±20°, saturation ≥ 100): warm light turned grey chairs red. Red fraction alone: a decoy in front of the red chair reached 51 % red | Target acceptance < 95 % under new lighting → CLIP on crops |
| 3 Range/bearing | **Ground contact**: `Z = h·fy/(v−cy)`, error grows like `Z²/(h·fy)` (0.7 cm/px at 1 m, 18 cm/px at 5 m) | **Known chair height**: the top leaves the image at about 1.2 m, so it cannot range at the 1.0 m stop (ablation below) | Camera pitch unknown or changing (stress S1) → fuse the LiDAR return inside the detected bearing |
| 4 Tracker | Static-target KF per candidate in the odom frame, χ² gate, confirm after 3 hits, drop after 8 misses in view | No tracker | — (it is what rejects one-frame decoy hits) |
| 5 Search | Spin 360° at 0.6 rad/s, then drive ≤ 2.5 m into the most open LiDAR direction not yet visited | Frontier exploration (more code than the time allowed) | Timeouts before first sighting |
| 6 Planning | LiDAR hit grid (0.1 m), inflated by radius + 12 cm, A*; reactive layer only *slows/stops* | Pure reactive avoidance (VFH): local minima behind boxes | Seeds 13/18: approach blocked (see failures) |
| 7 Final approach | Visual servo on **fresh camera** range/bearing: w = 1.5·b, v = 0.5·(r−1), 3 cm dead band. Stop after 5 ticks within 5 cm / 3.5°, then VERIFY | Drive to the odometry stand-off point: odometry drifts 2–4 %, the camera does not | — |
| 8 Mission | Finite state machine (states in §1) with BACKUP after 3 s without progress, and a switch of chair side when blocked | Behaviour tree | More recovery branches than an FSM stays readable with |

## 4. Results

**4.1 Offline perception** (300 frames, 222 with the red chair visible, decoys present). `results/perception/*/summary.md`
* COCO YOLO11n: precision 0.98, **recall 0.26**. Fine-tuned: **precision 0.977, recall 0.964** (5 FP: 2 decoy, 2 red barrel, 1 background).
  By condition: nominal P 0.989 / R 0.978, noise 0.988 / 0.965, strong lighting 0.938 / 0.938.
* Median absolute range error (ground contact / known height): **<1 m 2.3 / 16.4 cm** (height valid in 2/32 frames), **1–2 m 2.0 / 4.7 cm**,
  **2–4 m 5.3 / 8.6 cm**, **4–6 m 12.6 / 16.6 cm**. The p90 at 2–6 m (23–38 cm) comes from occluded feet. Bearing error 0.2–1.3°.
  Plot: `results/perception/chair_yolo11n_416/range_bearing.png`.

**4.2 Closed loop:** 20 seeded trials through ROS 2 in real time (`results/trials.csv`, seeds 0–19)

| Metric | Result |
|---|---|
| Success rate | **16/20 = 80 %** |
| Wrong-target rate | **0/20** |
| Final range error, median / worst | 0.039 m / 0.079 m |
| Final heading error, median / worst | 1.03° / 1.41° |
| Time to reach target, median | 14.6 s |
| Collisions, total | **0** |
| Loop rate on CPU | 10.0 Hz achieved; cycle mean 16.4 ms, worst 31.5 ms |

All 4 failures are timeouts (§4.6). The consistent +4 cm stopping bias comes from the box bottom edge sitting about 1 px below the true foot contact.

**4.3 Ablation, module 3** (same pipeline, seeds 0–9): ground contact **9/10**¹ vs known height **1/10** (9 timeouts). Known height ranges
fine at 2–6 m but returns nothing once the backrest leaves the frame (about 1.2 m), so FINAL never gets an in-tolerance range.
**Kept: ground contact.** ¹ seeds 0–9 of the main run.

**4.4 Stress tests.** Predictions were committed before running (`docs/stress_predictions.md`, see git history). Seeds 0–9.

| Condition | Prediction | Result | Verdict |
|---|---|---|---|
| Camera pitched down 5° | Stops at about 0.75 m (`0.30/tan 21.7°`), failing on range; no range beyond about 3.4 m, so 1–3 timeouts; 0–1/10 succeed | **0/10.** 6 `range`, stopped at **0.774–0.794 m**; 4 `timeout` | Mechanism right. Stop distance 3 cm further than predicted (= the +4 cm bias above). Timeouts underestimated: far-field blindness hurt more than expected |
| Detector at 2 Hz | VERIFY needs 2 fresh frames in 0.5 s but gets ≤ 1, so it loops FINAL↔VERIFY and times out; 0–2/10 | **1/10.** All 10 parked at **1.03–1.07 m** (inside the band!) and looped VERIFY↔FINAL about every 1 s | Correct. A design bug: VERIFY's window is in seconds instead of detector frames |

**4.5 Latency budget** (20 main trials, means per perception+control cycle): detector **15.2 ms (93 %)**, identification 0.5,
tracker 0.12, planner 0.28 (worst 9.7), mapping 0.15 (in the scan callback). Full cycle **16.4 ms**, worst 31.5 ms, so **the detector is
the bottleneck**, with 6× headroom against the 5 Hz budget.

**4.6 Failure analysis** (plots `results/failures/`, state logs in `results/runs/<tag>/seed_N.json`)
1. **Blocked approach loop (seeds 13, 18).** The robot stops about 1.9 m from the chair, facing it, and repeats `APPROACH→BACKUP` every 6 s
   until the timeout. In seed 13 the blue decoy stands in the way (`approached = decoy0`). *Root cause:* the side-switch (`standoff_shift`) only
   fires when stuck in FINAL. After BACKUP in APPROACH it re-plans to the *same* blocked stand-off point. *Next:* bump `standoff_shift` on every stuck, and
   mark the blocking cells in the grid.
2. **Final approach starves (seeds 6, 11).** It flips `FINAL→APPROACH→FINAL` every 3 s. Seed 6 ends 1.07 m from the chair but at −69° heading, facing
   the red barrel. *Root cause:* up close, the chair box gets cut by the image edge or fails the span test, so no fresh measurements arrive. FINAL then turns
   towards the tracked position, which is biased by odometry drift, and turns away from the chair. *Next:* fall back to the last camera bearing instead of the odometry
   track, and reverse slowly to bring the whole chair back into view.
3. **Timing assumption in VERIFY (stress S2):** the check counts frames inside a fixed 0.5 s, so it breaks whenever detections arrive more slowly than
   4 Hz. *Next:* wait for N detector frames instead of N seconds.

**Not tested:** real wheel dynamics or slip (kinematic base), moving obstacles, more than one red chair, other chair models (one mesh,
so detector generalisation is unknown), real camera images, arenas larger than 8 m, a weaker CPU, and camera–LiDAR fusion (skipped for time).

## 5. Status
**Works:** seeded scenes, the ROS 2 pipeline, one command per trial, fine-tuned detection at 15 ms on CPU, decoy rejection (0 wrong targets in all 50 closed-loop trials),
cm-level stops and no collisions. **Doesn't:** failure modes 1–3 above (4/20 timeouts). **With another day:** fix failure modes 1–3, add LiDAR range inside the
camera bearing as a pitch-robust second opinion, replace EXPLORE with frontier exploration, and run 50+ seeds.
