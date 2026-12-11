#!/usr/bin/env python3
"""ROS 2 brain node: the perception + control loop. Thin wrapper around
core.mission.Mission (all decisions live there, ROS-free).

  sub /camera/image_raw, /scan, /odom      (never /gt/*: ground truth is for scoring only)
  pub /cmd_vel, /mission_status

Loop: a 10 Hz timer on SIM time. Each tick takes the newest image (if one
arrived since the last tick), runs detector -> red check -> range/bearing ->
tracker -> state machine, and publishes /cmd_vel. Wall-clock time of every
tick is measured (this is the "loop rate on CPU" the brief asks for) and
reported every 2 s as 'STATS ...' on /mission_status.

Started by run.py. Options (after `--` on the run.py command line):
  --model PATH            ONNX detector (default models/chair_yolo11n_416.onnx)
  --range-method ground|height   ablation of module 3
  --detector-hz HZ        stress test: run the detector at this rate only
  --threads N             ONNX Runtime CPU threads (default 4)
"""
import argparse
import math
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import numpy as np  # noqa: E402
import rclpy  # noqa: E402
from geometry_msgs.msg import Twist  # noqa: E402
from nav_msgs.msg import Odometry  # noqa: E402
from rclpy.clock import Clock, ClockType  # noqa: E402
from rclpy.executors import ExternalShutdownException  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.parameter import Parameter  # noqa: E402
from sensor_msgs.msg import Image, LaserScan  # noqa: E402
from std_msgs.msg import String  # noqa: E402

from core.detector import YoloOnnxDetector  # noqa: E402
from core.mission import Mission  # noqa: E402

TICK_HZ = 10.0
MODULES = ("detector", "identify", "range", "tracker", "planner", "mapping")


class BrainNode(Node):
    def __init__(self, a):
        super().__init__("brain", parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.det = YoloOnnxDetector(a.model, conf=a.conf, threads=a.threads)
        self.det(np.zeros((480, 640, 3), np.uint8))          # warm-up before we say READY
        every = max(1, int(round(TICK_HZ / a.detector_hz))) if a.detector_hz else 1
        self.mission = Mission(self.det, range_method=a.range_method, detector_every=every,
                               log=lambda m: self.get_logger().info(m))
        self.pub_cmd = self.create_publisher(Twist, "/cmd_vel", 10)
        self.pub_status = self.create_publisher(String, "/mission_status", 10)
        self.create_subscription(Image, "/camera/image_raw", self.on_image, 2)
        self.create_subscription(LaserScan, "/scan", self.on_scan, 5)
        self.create_subscription(Odometry, "/odom", self.on_odom, 10)
        self.pose = None
        self.image = None
        self.done = False
        self.loop_ms, self.module_ms = [], {m: [] for m in MODULES}
        self.last_tick_wall, self.tick_periods = None, []
        self.last_stats = -1e9
        self.create_timer(1.0 / TICK_HZ, self.tick)
        # READY must go out while sim time is frozen at 0 (the sim waits for it), so this
        # timer runs on the steady (wall) clock, not on /clock
        self.create_timer(0.5, self.say_ready, clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.ready_sent = 0
        self.get_logger().info(f"brain up: model={os.path.basename(a.model)} range={a.range_method} "
                               f"detector every {every} tick(s)")

    def say_ready(self):
        if self.ready_sent < 40 and self.pose is None:
            self.status("READY")
            self.ready_sent += 1

    def status(self, text):
        self.pub_status.publish(String(data=text))

    def on_odom(self, m):
        q = m.pose.pose.orientation
        self.pose = (m.pose.pose.position.x, m.pose.pose.position.y, 2 * math.atan2(q.z, q.w))

    def on_scan(self, m):
        if self.pose is not None:
            self.mission.on_scan(self.pose, np.asarray(m.ranges, dtype=np.float32), m.angle_min, m.angle_increment)
            self.module_ms["mapping"].append(self.mission.timing.get("mapping", 0.0))

    def on_image(self, m):
        self.image = np.frombuffer(m.data, dtype=np.uint8).reshape(m.height, m.width, 3)

    def tick(self):
        if self.pose is None or self.done:
            return
        w0 = time.perf_counter()
        t = self.get_clock().now().nanoseconds * 1e-9
        rgb, self.image = self.image, None
        v, w, events = self.mission.step(t, self.pose, rgb)
        cmd = Twist()
        cmd.linear.x, cmd.angular.z = float(v), float(w)
        self.pub_cmd.publish(cmd)
        dt_ms = 1000 * (time.perf_counter() - w0)
        if rgb is not None:                             # a full perception + control cycle
            self.loop_ms.append(dt_ms)
            for k in MODULES:
                if k != "mapping":
                    self.module_ms[k].append(self.mission.timing.get(k, 0.0))
        now = time.perf_counter()
        if self.last_tick_wall is not None:
            self.tick_periods.append(now - self.last_tick_wall)
        self.last_tick_wall = now
        for e in events:
            self.get_logger().info(f"t={t:.2f} {e}")
            if e.startswith("TARGET_REACHED"):
                self.done = True
                self.pub_cmd.publish(Twist())
                self.status("STATS " + self.stats_text())
            self.status(e)
        if t - self.last_stats >= 2.0 and self.loop_ms:
            self.last_stats = t
            self.status("STATS " + self.stats_text())

    def stats_text(self):
        lm = np.array(self.loop_ms)
        per = np.array(self.tick_periods[-200:]) if self.tick_periods else np.array([1 / TICK_HZ])
        parts = [f"loop_mean_ms={lm.mean():.1f}", f"loop_worst_ms={lm.max():.1f}",
                 f"loop_hz={1.0 / per.mean():.2f}", f"cycles={len(lm)}"]
        for k, vals in self.module_ms.items():
            if vals:
                parts.append(f"{k}_ms={np.mean(vals):.2f}")
                parts.append(f"{k}_max_ms={np.max(vals):.2f}")
        tgt = self.mission.tracker.target()
        parts.append(f"state={self.mission.state}")
        if tgt is not None:
            parts.append(f"target_hits={tgt.hits}")
        return " ".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(REPO, "models", "chair_yolo11n_416.onnx"))
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--range-method", default="ground", choices=["ground", "height"])
    ap.add_argument("--detector-hz", type=float, default=0.0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=-1)     # only for log lines; the brain never reads the scene
    ap.add_argument("--tag", default="")
    a, _ = ap.parse_known_args()
    rclpy.init()
    node = BrainNode(a)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        try:
            node.pub_cmd.publish(Twist())
            if node.loop_ms:
                node.get_logger().info("final " + node.stats_text())
        except Exception:
            pass
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
