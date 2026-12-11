# Vision-guided UGV: search and approach the red chair (PyBullet + ROS 2)

A simulated differential-drive robot finds the red chair in a random cluttered room with a fine-tuned YOLO11n on CPU,
avoids obstacles with a 2D LiDAR, and stops 1.0 m in front of the chair, facing it.

**Results (20 seeded trials, ROS 2, real time):** 16/20 success, **0 wrong targets, 0 collisions**, final range error
median 3.9 cm, heading 1.0°, median 14.6 s, loop 10 Hz (16.4 ms mean, 31.5 ms worst, CPU only).
Details: [`docs/design_note.md`](docs/design_note.md) · tables in `results/summary.md` · AI usage: [`docs/ai_usage.md`](docs/ai_usage.md)

## Quick start
```bash
python3 -m venv --system-site-packages --prompt wrath-ugv .venv
source scripts/env.sh                      # ROS 2 Humble + venv
pip install -r requirements.txt
python run.py --seed 7 --gui               # one trial; appends a row to results/trials.csv
python eval/batch.py --seeds 0-19 --tag main && python eval/summarize.py
```
Seed list: trials 0–19 (`results/seeds.txt`), perception test 100–129, detector training 200–289.

## Layout

```
run.py               ONE command per trial: python run.py --seed 7
config.py            every number (robot, camera, LiDAR, arena, success criteria)
core/                algorithms, no ROS (unit-testable, reused offline)
  odometry.py        wheel odometry with per-wheel scale error + heading drift
  detector.py        module 1: YOLO11n (COCO 'chair') on ONNX Runtime, CPU
  identify.py        module 2: red check (HSV red fraction + red-region span)
  ranging.py         module 3: range/bearing: ground contact (kept) vs known height (ablation)
  tracker.py         module 4: static-target Kalman filter per candidate, odom frame, chi2 gating
  grid_planner.py    module 6: LiDAR occupancy grid, inflated A*, pure pursuit, reactive safety layer
  mission.py         modules 5, 7, 8: SPIN/EXPLORE search, APPROACH, FINAL visual servo, VERIFY, recovery
eval/
  capture_dataset.py 300 auto-labelled frames (seeds 100-129) from the segmentation mask
  offline_eval.py    precision/recall, range/bearing error per distance bin, conf sweep, timing
  make_yolo_dataset.py  ~800 auto-labelled training frames (seeds 200-289), one class 'chair'
  train_detector.py  fine-tune YOLO11n on them (CPU), export ONNX
  headless_trial.py  same Mission without ROS, lockstep (debugging; --oracle = perfect boxes)
  batch.py           many seeded trials through run.py (ROS 2)
  summarize.py       results/trials.csv -> results table per tag (results/summary.md)
models/              yolo11n_*.onnx (COCO), chair_yolo11n_*.onnx (fine-tuned)
nodes/               thin ROS 2 nodes around core/
  noisy_odom.py      /joint_states -> /odom
  brain.py           perception + control loop (10 Hz on sim time), measures loop time per module
sim/                 simulator side
  scene_gen.py       seeded scene: arena, red chair, decoys, red distractors, obstacles, lighting
  geometry.py        2D footprints: nearest point, distance, collision (pure python)
  diff_drive.py      kinematic diff-drive with velocity/acceleration limits
  pb_world.py        PyBullet world: build scene, camera (+ segmentation mask), LiDAR, contacts
  ros_bridge.py      rclpy node: the simulator's whole ROS 2 interface
  run_sim.py         simulator entry point: build, step, publish, apply /cmd_vel, end + score the trial
  scorer.py          success criteria from ground truth -> one CSV row
scripts/check_env.sh prints GPU / OS / ROS / python package versions
```

## Why PyBullet
* Runs on the CPU only and installs with pip, so reviewers can rerun any seed on an ordinary laptop with no GPU.
  It also suits the brief's "5 Hz on a laptop CPU" constraint.
* Runs on the same Python 3.10 as ROS 2 Humble, so the simulator talks to the brain over real ROS 2 topics with plain `rclpy`.
* Provides real contact queries (`getClosestPoints`); the brief measures collisions from simulator contacts.
* Provides a per-pixel segmentation mask from the camera, so the 200+ frame perception dataset labels itself from ground truth.
* Rejected alternative: Gazebo + ROS 2. It looks better, but setup is heavier, and auto-labelling needs extra plugins.

## Simulator ↔ brain contract (ROS 2 topics)

| Topic | Type | Rate | Notes |
|---|---|---|---|
| `/clock` | rosgraph_msgs/Clock | 20 Hz | brain runs on sim time |
| `/camera/image_raw` | sensor_msgs/Image rgb8 640×480 | 10 Hz | 69° HFOV, 0.30 m, level |
| `/camera/camera_info` | sensor_msgs/CameraInfo | 10 Hz | fx = fy ≈ 465.6 px |
| `/scan` | sensor_msgs/LaserScan | 10 Hz | 720 beams, 5 m, σ = 1 cm |
| `/joint_states` | sensor_msgs/JointState | 20 Hz | perfect encoders; noise is added in the odom node |
| `/odom` | nav_msgs/Odometry | 20 Hz | **the brain's only pose source**: noisy, origin = start pose |
| `/gt/robot_pose` | geometry_msgs/PoseStamped | 20 Hz | **scoring/logging only** |
| `/cmd_vel` | geometry_msgs/Twist | in | clamped to 0.5 m/s, 1.5 rad/s, 0.5 s timeout |
| `/mission_status` | std_msgs/String | in | `TARGET_REACHED` ends the trial |

## Setup (Ubuntu 22.04, ROS 2 Humble)

```bash
python3 -m venv --system-site-packages --prompt wrath-ugv .venv   # system site-packages so ROS 2's rclpy is visible
source scripts/env.sh                          # sources ROS 2 Humble, then activates .venv
pip install -r requirements.txt
```

## Stage log

### Stage 1: PyBullet world, sensors, ROS 2 bridge
* Seeded scene generator. `python sim/scene_gen.py --check 100` validates 100 seeds against the brief's scene rules.
  In 78 of those 100 seeds the target starts outside the camera's FOV.
* The target and the decoys use the **same chair geometry**, so only colour can tell them apart.
* Camera: PyBullet TinyRenderer on the CPU, 640×480, 54.5° VFOV (= 69° HFOV), with a per-seed light colour,
  direction and ambient level. The `noise` seeds add Gaussian pixel noise. About 70 ms per frame, at 10 Hz.
* LiDAR: `rayTestBatch`, 720 beams, about 2 ms per scan.
* Collision = simulator contact query (`getClosestPoints`) **or** overlap with an object footprint
  (the robot physically fits under a chair seat, but we still count that).

Test:
```bash
python sim/run_sim.py --seed 7 --no-ros --max-time 10       # self-test: spins, prints timings
python sim/run_sim.py --seed 7 --gui                         # terminal A
ros2 topic hz /camera/image_raw ; ros2 topic hz /scan        # terminal B (source scripts/env.sh first)
ros2 run rqt_image_view rqt_image_view /camera/image_raw
ros2 run teleop_twist_keyboard teleop_twist_keyboard
```

### Stage 2: noisy odometry, scorer, one-command trial
* `core/odometry.py`: each wheel's radius is mis-calibrated by its own 2–4 % (sign random per seed), plus a constant
  heading drift of 0.001–0.002 rad/s. Example (seed 7): after 5 m straight and a 458° turn, the estimate is off by
  16 cm in position and 15° in heading.
* `sim/scorer.py`: success = declared TARGET_REACHED, stayed stopped for 1 s, camera→nearest chair point 1.0 ± 0.2 m,
  heading within ±15°, no collision, under 120 s. **Wrong target** = declared while the nearest object within ±20° of the
  optical axis is a decoy or a red non-chair. Each failure gets one reason: collision / timeout / wrong_target / range / heading / not_stopped.
* `run.py`: starts odometry + brain + simulator. The simulator holds sim time at 0 until the brain publishes `READY`,
  so model loading never eats into the 120 s. It appends one row to `results/trials.csv` and saves the trajectory and brain messages
  to `results/runs/<tag>/seed_<N>.json`.

Test (no brain yet):
```bash
python run.py --seed 7 --no-brain --gui                                                # terminal A
ros2 topic echo /odom --field pose.pose.position                                       # terminal B
ros2 topic pub --once /mission_status std_msgs/msg/String "{data: TARGET_REACHED}"     # ends the trial -> CSV row
```

### Stage 3: perception and offline evaluation
* `eval/capture_dataset.py`: 300 frames from seeds 100–129, which are disjoint from the trial seeds. Camera 1–6 m from the red
  chair, facing it ±25°, and 20 % of frames face a random direction. Labels come from PyBullet's segmentation mask.
* Red check (`core/identify.py`). These choices were measured on the dataset:
  * A wide hue window (±20°, saturation ≥ 100) lets warm 2800 K light tint grey chairs orange-red, so we use
    **±12° and saturation ≥ 170**.
  * "Red fraction in the box" alone accepted decoys standing in front of the red chair (up to 51 % red), so we add
    **red span ≥ 0.6**: the red pixels must fill the box, not only a corner of it.
* Range (`core/ranging.py`): ground contact vs. known chair height. Both are evaluated in each distance bin.
* Results: `results/perception/<model>/summary.md` and `range_bearing.png`. The `oracle` run (ground-truth boxes) isolates
  modules 2 and 3 from the detector.

```bash
python eval/capture_dataset.py
python eval/offline_eval.py --oracle
python eval/offline_eval.py --model models/yolo11n_416.onnx
python eval/offline_eval.py --model models/yolo11n_320.onnx
```

**Finding: the COCO model is not good enough.** At conf 0.25 it found the red chair in only 57/222 visible frames
(recall 0.26, and 0 beyond 4 m). Precision was 0.98. Our chairs are built from boxes and look nothing like COCO's
photographs of chairs. **Fix: fine-tune** on auto-labelled sim frames. The class is a generic `chair`, so the red check
still decides the colour. Training seeds 200–289 are disjoint from the test seeds (100–129) and the trial seeds (0–19).

```bash
python eval/make_yolo_dataset.py
python eval/train_detector.py                                   # CPU, about 20 min
python eval/offline_eval.py --model models/chair_yolo11n_416.onnx
```

### Stage 4: brain (tracker, search, planning, final approach, state machine)
* One state machine (`core/mission.py`): **SPIN** (360° look) → **EXPLORE** (drive ≤ 2.5 m into the most open
  direction not yet visited, then spin again) → **APPROACH** (A* to a stand-off point about 1.4 m from the tracked chair
  centre) → **FINAL** (visual servo on fresh camera range/bearing only; odometry is never trusted for the last metre)
  → **VERIFY** (stand still 0.5 s, re-check) → **DONE** = `TARGET_REACHED`. **BACKUP** after 3 s without progress;
  if the robot is blocked in FINAL, it retries from another side of the chair.
* Two bugs found in headless testing and fixed:
  1. The safety layer stopped the robot for a box *beside* it. It now uses only returns in front of the body,
     within a corridor 4 cm wider than the robot.
  2. Switching to visual servoing 2.6 m out sent the robot along a line that grazed an obstacle. FINAL now starts
     only at the A*-planned stand-off point (or within 1.8 m).
* Headless check with perfect boxes, seeds 0–19: 16/20 succeed, 0 collisions, 0 wrong targets. All 4 failures were timeouts.
  Seed 8: A* found no path because odometry drift had smeared the map around the robot, so the robot waited forever.
  Fix: with no path, drive straight at the chair under the safety layer, and back up if stuck. Seed 8 now succeeds.
  Seeds 11 and 18 still time out (see failure analysis).
* First ROS 2 trial (seed 7, YOLO): success at 12.75 s, final range 1.062 m, heading 0.38°,
  loop mean 18.4 ms / worst 25.5 ms at 10 Hz.

```bash
python run.py --seed 7 --gui                     # one full trial through ROS 2
python eval/batch.py --seeds 0-19 --tag main     # 20 trials -> results/trials.csv
python eval/summarize.py
```

## Assumptions (running list)
* "Facing the chair" means the optical axis is within ±15° of the chair footprint's centre, approached from any side.
* Range is measured from the camera to the nearest point of the chair's 2D footprint. The camera (0.30 m) sits below the seat, so the legs are the nearest 3D points and the 2D distance is exact.
* The robot is kinematic, so there is no wheel slip. A collision is a simulator contact or any overlap with an object footprint, and the trial ends at the first contact.
