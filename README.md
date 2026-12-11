# Vision-guided UGV: search and approach the red chair (PyBullet + ROS 2)

Wrath Technologies robotics intern assignment. Work in progress, built in stages.
Each stage is one commit, and this log says what each one added.

## Layout

```
config.py            every number (robot, camera, LiDAR, arena, success criteria)
sim/                 simulator side
  scene_gen.py       seeded scene: arena, red chair, decoys, red distractors, obstacles, lighting
  geometry.py        2D footprints: nearest point, distance, collision (pure python)
  diff_drive.py      kinematic diff-drive with velocity/acceleration limits
  pb_world.py        PyBullet world: build scene, camera (+ segmentation mask), LiDAR, contacts
  ros_bridge.py      rclpy node: the simulator's whole ROS 2 interface
  run_sim.py         simulator entry point: build, step, publish, apply /cmd_vel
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
| `/gt/robot_pose` | geometry_msgs/PoseStamped | 20 Hz | **scoring/logging only** |
| `/cmd_vel` | geometry_msgs/Twist | in | clamped to 0.5 m/s, 1.5 rad/s, 0.5 s timeout |
| `/mission_status` | std_msgs/String | in | `TARGET_REACHED` ends the trial |

## Setup (Ubuntu 22.04, ROS 2 Humble)

```bash
python3 -m venv --system-site-packages .venv   # system site-packages so ROS 2's rclpy is visible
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

## Assumptions (running list)
* "Facing the chair" means the optical axis is within ±15° of the chair footprint's centre, approached from any side.
* Range is measured from the camera to the nearest point of the chair's 2D footprint. The camera (0.30 m) sits below the seat, so the legs are the nearest 3D points and the 2D distance is exact.
* The robot is kinematic, so there is no wheel slip. A collision is a simulator contact or any overlap with an object footprint, and the trial ends at the first contact.
