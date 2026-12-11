"""ROS 2 interface of the simulator (plain rclpy, python 3.10 + ROS 2 Humble).

Every topic is one explicit line and every message is stamped with SIM time.
It only knows the topic contract, not the simulator.

Topic contract (the ONLY coupling between simulator and brain; this is what
makes the simulator swappable without touching the brain):
  pub  /clock                 rosgraph_msgs/Clock
  pub  /camera/image_raw      sensor_msgs/Image (rgb8, 640x480, 10 Hz)
  pub  /camera/camera_info    sensor_msgs/CameraInfo
  pub  /scan                  sensor_msgs/LaserScan (720 beams, 10 Hz)
  pub  /joint_states          sensor_msgs/JointState (perfect wheel encoders, 20 Hz)
  pub  /gt/robot_pose         geometry_msgs/PoseStamped  (SCORING/LOGGING ONLY)
  sub  /cmd_vel               geometry_msgs/Twist
  sub  /mission_status        std_msgs/String  (brain says TARGET_REACHED)
"""
import array
import math

import rclpy
from builtin_interfaces.msg import Time
from geometry_msgs.msg import PoseStamped, Twist
from rclpy.node import Node
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import CameraInfo, Image, JointState, LaserScan
from std_msgs.msg import String

import config as C


def stamp(t):
    sec = int(t)
    return Time(sec=sec, nanosec=int(round((t - sec) * 1e9)) % 1000000000)


class SimBridge(Node):
    def __init__(self):
        super().__init__("sim_bridge")
        self.pub_clock = self.create_publisher(Clock, "/clock", 10)
        self.pub_img = self.create_publisher(Image, "/camera/image_raw", 2)
        self.pub_info = self.create_publisher(CameraInfo, "/camera/camera_info", 2)
        self.pub_scan = self.create_publisher(LaserScan, "/scan", 5)
        self.pub_js = self.create_publisher(JointState, "/joint_states", 10)
        self.pub_gt = self.create_publisher(PoseStamped, "/gt/robot_pose", 10)
        self.create_subscription(Twist, "/cmd_vel", self._on_cmd, 10)
        self.create_subscription(String, "/mission_status", self._on_status, 10)
        self.sim_time = 0.0
        self.cmd = (0.0, 0.0)
        self.cmd_time = -1e9
        self.status_log = []          # [(sim_time, text)]
        self.target_reached_at = None

    # ------------------------------------------------------------ inputs
    def _on_cmd(self, msg):
        self.cmd = (msg.linear.x, msg.angular.z)
        self.cmd_time = self.sim_time

    def _on_status(self, msg):
        self.status_log.append((self.sim_time, msg.data))
        if msg.data.startswith("TARGET_REACHED") and self.target_reached_at is None:
            self.target_reached_at = self.sim_time

    def current_cmd(self):
        if self.sim_time - self.cmd_time > C.CMD_TIMEOUT:
            return 0.0, 0.0
        return self.cmd

    # ----------------------------------------------------------- outputs
    def publish_clock(self, t):
        self.sim_time = t
        self.pub_clock.publish(Clock(clock=stamp(t)))

    def publish_joint_states(self, t, dd):
        m = JointState()
        m.header.stamp = stamp(t)
        m.name = ["wheel_left", "wheel_right"]
        m.position = [dd.wheel_l, dd.wheel_r]
        m.velocity = [dd.wheel_vl, dd.wheel_vr]
        self.pub_js.publish(m)

    def publish_gt(self, t, x, y, yaw):
        m = PoseStamped()
        m.header.stamp = stamp(t)
        m.header.frame_id = "world"
        m.pose.position.x, m.pose.position.y = float(x), float(y)
        m.pose.orientation.z = math.sin(yaw / 2)
        m.pose.orientation.w = math.cos(yaw / 2)
        self.pub_gt.publish(m)

    def publish_scan(self, t, ranges, angle_min, angle_inc):
        m = LaserScan()
        m.header.stamp = stamp(t)
        m.header.frame_id = "laser"
        m.angle_min = angle_min
        m.angle_increment = angle_inc
        m.angle_max = angle_min + angle_inc * (len(ranges) - 1)
        m.range_min = C.LIDAR_MIN_RANGE
        m.range_max = C.LIDAR_RANGE
        m.scan_time = C.SIM_DT * C.LIDAR_EVERY
        m.ranges = array.array("f", ranges.tobytes())
        self.pub_scan.publish(m)

    def publish_image(self, t, rgb):
        """rgb: HxWx3 uint8. array.array('B') is the fast path in rclpy."""
        m = Image()
        m.header.stamp = stamp(t)
        m.header.frame_id = "camera_optical"
        m.height, m.width = rgb.shape[0], rgb.shape[1]
        m.encoding = "rgb8"
        m.step = rgb.shape[1] * 3
        m.data = array.array("B", rgb.tobytes())
        self.pub_img.publish(m)

        info = CameraInfo()
        info.header = m.header
        info.height, info.width = m.height, m.width
        info.distortion_model = "plumb_bob"
        info.d = [0.0] * 5
        info.k = [C.FX, 0.0, C.CX, 0.0, C.FY, C.CY, 0.0, 0.0, 1.0]
        info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        info.p = [C.FX, 0.0, C.CX, 0.0, 0.0, C.FY, C.CY, 0.0, 0.0, 0.0, 1.0, 0.0]
        self.pub_info.publish(info)


def spin_once(node, n=4):
    # spin_once handles at most one callback per call; drain a few per sim step
    for _ in range(n):
        rclpy.spin_once(node, timeout_sec=0.0)
