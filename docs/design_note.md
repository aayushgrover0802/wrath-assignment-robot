# Design note

## 1. Overview

There are two processes, and they only talk over ROS 2 topics.

- **Simulator** (`sim/run_sim.py`, PyBullet). It builds a seeded scene and renders the camera (640x480, 69 deg HFOV, 0.30 m high).
  It ray-casts a 720-beam 2D LiDAR and moves a kinematic diff-drive base from `/cmd_vel`. It also scores the trial from ground truth.
- **Brain** (`nodes/brain.py`). A 10 Hz timer on sim time runs this chain each tick: detector, red check, range/bearing, tracker, state machine,
  then `/cmd_vel`.

A separate node turns perfect wheel encoder readings into noisy odometry. Each wheel gets its own 2-4 % scale error, plus 0.001-0.002 rad/s of heading
drift. That noisy odometry is the brain's only pose source. `run.py --seed N` starts all three, and the simulator holds the clock at 0 until the brain
reports READY.

All the algorithms are in `core/` with no ROS imports. The same code runs in the ROS node, in the offline perception test
(`eval/offline_eval.py`) and in a lockstep debug harness (`eval/headless_trial.py`).

**Why PyBullet.**
- It runs on the CPU only and installs with pip, so anyone can rerun the seeds on a normal laptop.
- It uses the same Python as ROS 2 Humble.
- It has real contact queries.
- The camera returns a segmentation mask, which gives free labels for the perception dataset.

Gazebo was the alternative. It needs a heavier setup and plugins for labels.

## 2. Assumptions

- **Facing the chair:** the camera axis is within 15 deg of the chair's footprint centre. The robot can approach from any side.
- **Range:** measured from the camera to the nearest point of the chair's footprint. The camera is below the seat, so the legs are the nearest part.
- **Collision:** a PyBullet contact, or the robot circle overlapping any object footprint. The robot (0.26 m tall) fits under a chair
  seat (0.40 m), so contacts alone would miss that case. The trial ends at the first collision.
- **Stopped:** after TARGET_REACHED, the robot stays below 0.05 m/s and 0.1 rad/s for 1 s. It is scored at the end of that second.
- **Scene:** the target and the decoys use the same chair geometry. Every scene has
  - at least 2 decoys,
  - a red barrel, plus a red box in half the scenes,
  - 6-8 obstacles,
  - an 8x8 m arena.

  The target starts outside the camera view in 78 of the first 100 seeds. Light colour, direction and intensity change in every seed.
  About a third of the seeds get a strong lighting change (2800-3800 K dim, or 7500-9500 K bright). About a third get pixel noise (sigma 8-15).
- **Seeds:** trials 0-19, perception test 100-129, detector training 200-289.

## 3. Module choices

| Module | Chosen | Rejected | What would make me switch |
|---|---|---|---|
| 1. Detector | YOLO11n fine-tuned on about 800 labelled sim frames (one class, `chair`), ONNX Runtime on CPU, 416 px input, confidence 0.25 | COCO-pretrained YOLO11n: target recall 0.26, nothing found beyond 4 m | Real images. Dropping to 320 px if the CPU budget gets tight (416 px costs 15 ms) |
| 2. Is it the red chair? | In the detection box: red pixel fraction >= 0.10 (hue within 12 deg of red, saturation >= 170) and the red area spans >= 60 % of the box | A wider hue/saturation window let grey chairs pass under warm light. Fraction alone accepted decoys standing in front of the red chair (up to 51 % red) | Target acceptance under 95 % in new lighting. Then try CLIP on crops |
| 3. Range and bearing | Ground contact: `Z = h * fy / (v - cy)` from the box bottom edge. The error grows with Z^2, about 0.7 cm per pixel at 1 m and 18 cm per pixel at 5 m | Known chair height (`Z = fy * H / box_height`): the top of the chair leaves the frame at about 1.2 m, so it can't measure at the stop distance | An unknown or changing camera pitch (stress test 1). Then add the LiDAR range along the detection bearing |
| 4. Tracker | Static-target Kalman filter per candidate in the odom frame. Chi-square gating, confirmed after 3 hits, dropped after 8 misses while in view | Acting on the latest frame only | Never needed it; the tracker is what filters out one-frame decoy hits |
| 5. Search | Spin 360 deg, then drive up to 2.5 m towards the most open LiDAR direction not visited yet, and repeat | Frontier exploration (didn't have time to write it properly) | Timeouts before the first sighting |
| 6. Planning | LiDAR hit grid (0.1 m) inflated by the robot radius + 12 cm, A* on it, pure pursuit. A reactive layer slows or stops for anything in front | Purely reactive avoidance (it gets stuck behind boxes) | The blocked-approach failures in seeds 13 and 18 |
| 7. Final approach | Visual servoing on fresh camera measurements: `w = 1.5*bearing`, `v = 0.5*(range - 1.0)`, 3 cm dead band. Stops after 5 ticks within 5 cm and 3.5 deg, then VERIFY | Driving to the stand-off point using odometry (2-4 % drift) | - |
| 8. Mission logic | State machine: SPIN, EXPLORE, APPROACH, FINAL, VERIFY, DONE, plus BACKUP after 3 s with no progress | Behaviour tree | More recovery cases than a state machine can handle cleanly |

## 4. Results

### 4.1 Offline perception

Test set: 300 frames, with the red chair visible in 222 of them. Full numbers are in `results/perception/*/summary.md`.

**Detection.** The COCO model had precision 0.98 but recall only 0.26. After fine-tuning:
- precision 0.977, recall 0.964
- 5 false positives: 2 decoys, 2 red barrels, 1 background

Fine-tuned results by condition:

| Condition | Precision | Recall |
|---|---|---|
| Nominal | 0.989 | 0.978 |
| Noise | 0.988 | 0.965 |
| Strong lighting | 0.938 | 0.938 |

**Range.** Median absolute range error:

| Distance | Ground contact | Known height |
|---|---|---|
| < 1 m | 2.3 cm | 16.4 cm (valid in 2/32 frames) |
| 1-2 m | 2.0 cm | 4.7 cm |
| 2-4 m | 5.3 cm | 8.6 cm |
| 4-6 m | 12.6 cm | 16.6 cm |

The larger 90th-percentile errors at 2-6 m (23-38 cm) come from chairs with their feet hidden behind other objects. Bearing error is 0.2-1.3 deg.

### 4.2 Closed loop

20 trials, seeds 0-19:

| Metric | Result |
|---|---|
| Success rate | 16/20 (80 %) |
| Wrong target | 0/20 |
| Final range error, median / worst | 0.039 m / 0.079 m |
| Final heading error, median / worst | 1.03 / 1.41 deg |
| Time to target, median | 14.6 s |
| Collisions | 0 |
| Loop rate | 10 Hz, 16.4 ms mean, 31.5 ms worst |

The robot always stops about 4 cm long. The box bottom edge sits about one pixel below the real contact point.

### 4.3 Ablation (module 3, seeds 0-9)

Ground contact succeeded in 9/10 trials, known height in 1/10 (9 timeouts). Known height works at 2-6 m, but once the backrest leaves the
image at about 1.2 m it returns nothing. FINAL then never gets a range inside the tolerance. Kept: ground contact.

### 4.4 Stress tests (seeds 0-9)

The predictions were committed before the runs (`docs/stress_predictions.md`, see git log).

**Camera pitched down 5 deg.**
- *Predicted:* the robot stops at about 0.75 m (0.30 / tan(21.7 deg)) and fails on range. No range can be measured beyond about 3.4 m, so 1-3 timeouts. 0-1/10 succeed.
- *Result:* 0/10. 6 failed on range, stopping at 0.774-0.794 m, and 4 timed out.
- *Verdict:* the mechanism was right. The stop is 3 cm further out than predicted, which is the same +4 cm bias as in 4.2. I underestimated the
  timeouts: losing range on far targets hurt more than expected.

**Detector at 2 Hz.**
- *Predicted:* VERIFY needs 2 new frames within 0.5 s and only gets one, so it loops between FINAL and VERIFY and times out. 0-2/10 succeed.
- *Result:* 1/10. All 10 trials stopped at 1.03-1.07 m, which is inside the success band, then looped VERIFY/FINAL about once a second.
- *Verdict:* correct. It's a real bug: VERIFY's window is in seconds when it should be in detector frames.

### 4.5 Latency (20 main trials, mean per cycle)

| Step | Mean | Worst |
|---|---|---|
| Detector | 15.2 ms (93 %) | 23.7 ms |
| Red check | 0.5 ms | 6.5 ms |
| Tracker | 0.12 ms | 0.34 ms |
| Planner | 0.28 ms | 9.7 ms |
| Mapping (runs in the scan callback) | 0.15 ms | 0.55 ms |
| Whole cycle | 16.4 ms | 31.5 ms |

The detector is the bottleneck. Even the worst cycle is far inside the 200 ms that 5 Hz allows.

### 4.6 Failures

The plots are in `results/failures/` and the state logs in `results/runs/main/`.

1. **Approach blocked (seeds 13, 18).**
   - *What happens:* the robot stops about 1.9 m from the chair, facing it, and repeats APPROACH, BACKUP, APPROACH every 6 s until the timeout.
     In seed 13 the blue decoy is in the way.
   - *Cause:* the robot only switches to another side of the chair when it gets stuck in FINAL. After a BACKUP in APPROACH it plans to the
     same blocked spot again.
   - *Fix:* switch sides on every stuck event, and mark the blocking cells in the grid.
2. **No measurements close to the chair (seeds 6, 11).**
   - *What happens:* the state flips FINAL, APPROACH, FINAL every 3 s. Seed 6 ends 1.07 m away but turned 69 deg, facing the red barrel.
   - *Cause:* up close, the chair box gets cut off by the image edge or fails the span check, so no new measurements come in. FINAL then turns towards
     the tracked position, which carries odometry drift, and turns away from the chair.
   - *Fix:* use the last camera bearing instead, and back up slowly until the whole chair is in view again.
3. **VERIFY timing (stress test 2).**
   - *What happens:* VERIFY fails whenever detections arrive slower than about 4 Hz.
   - *Cause:* it counts frames inside a fixed 0.5 s window.
   - *Fix:* wait for a number of detector frames instead of a fixed time.

**Not tested:**
- wheel dynamics and slip
- moving obstacles
- more than one red chair
- other chair models (only one geometry, so how well the detector generalises is unknown)
- real camera images
- arenas bigger than 8 m
- slower CPUs
- camera-LiDAR fusion

## 5. Status

**Works:**
- the full ROS 2 pipeline, one command per trial
- detection on CPU in 15 ms
- no wrong targets in any of the 50 closed-loop trials
- centimetre-level stops and no collisions

**Doesn't work yet:** the three failure modes above.

**With another day:**
- fix those three failure modes
- add a LiDAR range check along the detection bearing so a pitched camera doesn't fool ranging
- frontier exploration
- run 50+ seeds
