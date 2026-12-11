#!/usr/bin/env python3
"""ROS 2 node: /joint_states (perfect encoders) -> /odom (nav_msgs/Odometry)
with the calibration errors of core/odometry.py. Started by run.py, which
passes the per-seed error parameters (scaled by --odom-noise-scale for the
stress test). Runs on sim time.
"""
import argparse
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import rclpy  # noqa: E402
from nav_msgs.msg import Odometry  # noqa: E402
from rclpy.executors import ExternalShutdownException  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.parameter import Parameter  # noqa: E402
from sensor_msgs.msg import JointState  # noqa: E402

from core.odometry import NoisyWheelOdometry  # noqa: E402


class NoisyOdomNode(Node):
    def __init__(self, a):
        super().__init__("noisy_odom", parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.odom = NoisyWheelOdometry(a.scale_err_left, a.scale_err_right, a.heading_drift)
        self.pub = self.create_publisher(Odometry, "/odom", 10)
        self.create_subscription(JointState, "/joint_states", self.on_js, 10)
        self.get_logger().info(f"odometry errors: left {a.scale_err_left:+.3f}, right {a.scale_err_right:+.3f}, "
                               f"drift {a.heading_drift:+.4f} rad/s")

    def on_js(self, msg):
        t = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec
        idx = {n: i for i, n in enumerate(msg.name)}
        x, y, yaw = self.odom.update(msg.position[idx["wheel_left"]], msg.position[idx["wheel_right"]], t)
        o = Odometry()
        o.header.stamp = msg.header.stamp
        o.header.frame_id = "odom"
        o.child_frame_id = "base_link"
        o.pose.pose.position.x, o.pose.pose.position.y = x, y
        o.pose.pose.orientation.z, o.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        o.twist.twist.linear.x, o.twist.twist.angular.z = self.odom.v, self.odom.w
        self.pub.publish(o)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale-err-left", type=float, required=True)
    ap.add_argument("--scale-err-right", type=float, required=True)
    ap.add_argument("--heading-drift", type=float, required=True)
    a, _ = ap.parse_known_args()
    rclpy.init()
    node = NoisyOdomNode(a)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
