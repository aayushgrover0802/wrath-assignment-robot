"""Single source of truth for every number in the project.

Both processes import this file:
  * the simulator process (PyBullet + rclpy)  -> sim/
  * the ROS 2 brain process                   -> nodes/, core/
so the robot, camera and arena can never silently disagree between them.
"""
import math

# ----------------------------------------------------------------- robot ---
ROBOT_RADIUS = 0.175          # m, round footprint -> isotropic inflation
ROBOT_BODY_HEIGHT = 0.26      # m, visual only (camera sits above it)
WHEEL_RADIUS = 0.05           # m (true value, used by the simulator)
WHEEL_BASE = 0.30             # m (true value, used by the simulator)
V_MAX = 0.5                   # m/s   (brief)
W_MAX = 1.5                   # rad/s (brief)
A_MAX = 1.0                   # m/s^2  acceleration limit (our assumption)
ALPHA_MAX = 3.0               # rad/s^2 angular accel limit (our assumption)
CMD_TIMEOUT = 0.5             # s of sim time without /cmd_vel -> robot stops

# ---------------------------------------------------------------- camera ---
IMG_W, IMG_H = 640, 480       # brief
HFOV_DEG = 69.0               # brief
CAM_HEIGHT = 0.30             # m above floor (brief), level
CAM_FORWARD = 0.15            # m, camera is at the front of the body (base_link x)
FX = (IMG_W / 2) / math.tan(math.radians(HFOV_DEG / 2))   # ~465.6 px
FY = FX                       # square pixels
CX, CY = IMG_W / 2, IMG_H / 2
VFOV_DEG = 2 * math.degrees(math.atan(CY / FY))           # ~54.5 deg
# USD camera: FOV = 2*atan(aperture / (2*focal)); only the ratio matters.
HORIZ_APERTURE = 20.955
FOCAL_LENGTH = HORIZ_APERTURE / (2 * math.tan(math.radians(HFOV_DEG / 2)))  # ~15.24
VERT_APERTURE = HORIZ_APERTURE * IMG_H / IMG_W

# ----------------------------------------------------------------- lidar ---
LIDAR_HEIGHT = 0.20           # m, scan plane
LIDAR_RANGE = 5.0             # m (brief)
LIDAR_MIN_RANGE = 0.05
LIDAR_BEAMS = 720             # 0.5 deg: thin chair legs are 5 cm wide
LIDAR_NOISE = 0.01            # m, 1-sigma

# ------------------------------------------------------------ sim timing ---
SIM_DT = 0.05                 # s per physics/kinematics step (20 Hz)
CAMERA_EVERY = 2              # render + publish image every N steps -> 10 Hz
LIDAR_EVERY = 2               # publish scan every N steps -> 10 Hz
MAX_SIM_TIME = 120.0          # s (brief)

# ----------------------------------------------------------------- arena ---
ARENA_SIZE = 8.0              # m, square, centred at origin (brief: >= 8x8)
WALL_THICKNESS = 0.10
WALL_HEIGHT = 1.0
MIN_GAP = 0.60                # m between bounding circles -> robot (0.35) always fits
MIN_TARGET_START_DIST = 3.0   # m, robot start to target

# Chair (same mesh for target and decoys: shape cannot separate them,
# only colour can). Local frame: origin at footprint centre, +x = chair front.
CHAIR_W = 0.45                # seat width/depth
CHAIR_SEAT_H = 0.45           # top of seat
CHAIR_SEAT_T = 0.05
CHAIR_LEG = 0.05
CHAIR_BACK_H = 0.45           # backrest height above seat
CHAIR_BACK_T = 0.05
CHAIR_H = CHAIR_SEAT_H + CHAIR_BACK_H   # 0.90 m total

# -------------------------------------------------------- success (brief) ---
TARGET_RANGE = 1.0            # m, camera -> nearest point of red chair
RANGE_TOL = 0.2
HEADING_TOL_DEG = 15.0        # optical axis vs chair centre

# ---------------------------------------------------------- odometry noise ---
ODOM_SCALE_ERR = (0.02, 0.04)        # |per-wheel scale error| range (brief: >= 2 %)
ODOM_HEADING_DRIFT = (0.001, 0.002)  # |rad/s| slow gyro-like heading drift

# ------------------------------------------------------------------ brain ---
CONTROL_HZ = 5.0              # brief: >= 5 Hz on CPU
