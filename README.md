# wrath-ugv

Simulated differential-drive robot that searches a cluttered room for a red chair, ignores the other chairs
and red objects, avoids obstacles and stops 1.0 m in front of the chair facing it.

Simulator: PyBullet. Middleware: ROS 2 Humble. Detector: YOLO11n fine-tuned on simulator images, run on CPU with ONNX Runtime.

## Results

20 seeded trials (seeds 0-19), full ROS 2 pipeline, real time:

| Metric | Result |
|---|---|
| Success rate | 16/20 (80 %) |
| Wrong target | 0/20 |
| Final range error, median / worst | 0.039 m / 0.079 m |
| Final heading error, median / worst | 1.03 deg / 1.41 deg |
| Time to target, median | 14.6 s |
| Collisions | 0 |
| Control loop | 10 Hz, 16.4 ms mean, 31.5 ms worst (CPU only) |

All four failures were timeouts. The design note covers them, along with the ablation, the stress tests and the latency budget:
[docs/design_note.md](docs/design_note.md). AI usage: [docs/ai_usage.md](docs/ai_usage.md).

## Setup

Tested on Ubuntu 22.04 with ROS 2 Humble and Python 3.10.

```bash
python3 -m venv --system-site-packages --prompt wrath-ugv .venv   # needs system site-packages for rclpy
source scripts/env.sh                                              # sources ROS 2, activates the venv
pip install -r requirements.txt
```

The ONNX models are in `models/`. To rebuild them you also need torch (CPU build) and ultralytics, see `requirements.txt`.

## Running

```bash
python run.py --seed 7 --gui          # one trial, with the PyBullet window
python run.py --seed 7                # headless
```

Each trial appends a row to `results/trials.csv` and saves the trajectory and state log to `results/runs/<tag>/seed_N.json`.

Batches and reports:

```bash
python eval/batch.py --seeds 0-19 --tag main
python eval/batch.py --seeds 0-9 --tag ablation_height -- --range-method height
python eval/batch.py --seeds 0-9 --tag stress_pitch5 --cam-pitch-deg 5
python eval/batch.py --seeds 0-9 --tag stress_det2hz -- --detector-hz 2
python eval/summarize.py              # results/summary.md
python eval/latency.py --tag main     # results/latency_main.md
python eval/failures.py --tag main    # results/failures/*.png
```

Offline perception test and detector training:

```bash
python eval/capture_dataset.py                       # 300 labelled frames, seeds 100-129
python eval/offline_eval.py --model models/chair_yolo11n_416.onnx
python eval/make_yolo_dataset.py                     # training frames, seeds 200-289
python eval/train_detector.py                        # about 20 min on CPU
```

Seeds: closed-loop trials 0-19, perception test 100-129, detector training 200-289. They don't overlap.

## Code layout

```
run.py            one trial: starts the simulator, odometry node and brain
config.py         all constants (robot, camera, lidar, arena, success criteria)
sim/              PyBullet world, scene generator, scorer, ROS 2 bridge
nodes/            ROS 2 nodes: brain.py (perception + control), noisy_odom.py
core/             algorithms with no ROS dependency
                  detector, identify (red check), ranging, tracker, grid_planner, mission (state machine), odometry
eval/             datasets, training, offline eval, batch runs, reports
docs/             design note, stress test predictions, AI usage note
```

The simulator and the brain only talk through these topics:

| Topic | Direction | Notes |
|---|---|---|
| /camera/image_raw, /camera/camera_info | sim to brain | 640x480, 69 deg HFOV, 10 Hz |
| /scan | sim to brain | 360 deg, 720 beams, 5 m, 10 Hz |
| /joint_states | sim to odometry node | wheel angles, 20 Hz |
| /odom | odometry node to brain | the brain's only pose source (2-4 % scale error + heading drift) |
| /cmd_vel | brain to sim | clamped to 0.5 m/s and 1.5 rad/s |
| /mission_status | brain to sim | READY, state changes, STATS, TARGET_REACHED |
| /gt/robot_pose | sim | ground truth, used for logging only |
| /clock | sim | everything runs on sim time |

## Notes

- The robot is kinematic: its velocity and acceleration are limited, but there are no wheel dynamics and no slip.
- A collision is a PyBullet contact or any overlap with an object's footprint. The robot is short enough to fit under a chair seat, so the
  footprint check is needed. A trial ends at the first collision.
- "Facing the chair" means the camera axis is within 15 deg of the chair's centre. Range is measured from the camera to the nearest point of the chair.
- The target and the decoy chairs use the same geometry, so colour is the only difference between them.
