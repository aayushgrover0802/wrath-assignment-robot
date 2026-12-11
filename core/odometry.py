"""Wheel odometry with deliberate calibration error (brief: >= 2 % scale error
and a slow heading drift). Pure python: no ROS, so it is unit-testable.

Model: the robot's wheels really have radius C.WHEEL_RADIUS, but the odometry
believes each wheel radius is off by its own scale error (left != right, so
straight driving also bends the estimate), and a gyro-like bias adds a
constant yaw rate. The brain only ever sees this estimate, in the 'odom'
frame whose origin is wherever the robot started (it never learns the true
start pose).
"""
import math

import config as C


class NoisyWheelOdometry:
    def __init__(self, scale_err_left, scale_err_right, heading_drift):
        self.r_left = C.WHEEL_RADIUS * (1.0 + scale_err_left)
        self.r_right = C.WHEEL_RADIUS * (1.0 + scale_err_right)
        self.drift = heading_drift          # rad/s
        self.x = self.y = self.yaw = 0.0
        self.v = self.w = 0.0
        self._last = None                   # (wheel_l, wheel_r, t)

    def update(self, wheel_l, wheel_r, t):
        """Feed absolute wheel angles (rad) at time t (s). Returns (x, y, yaw)."""
        if self._last is None:
            self._last = (wheel_l, wheel_r, t)
            return self.x, self.y, self.yaw
        wl0, wr0, t0 = self._last
        dt = t - t0
        if dt <= 0:
            return self.x, self.y, self.yaw
        dl = (wheel_l - wl0) * self.r_left
        dr = (wheel_r - wr0) * self.r_right
        ds = 0.5 * (dl + dr)
        dth = (dr - dl) / C.WHEEL_BASE + self.drift * dt
        self.x += ds * math.cos(self.yaw + 0.5 * dth)
        self.y += ds * math.sin(self.yaw + 0.5 * dth)
        self.yaw = math.atan2(math.sin(self.yaw + dth), math.cos(self.yaw + dth))
        self.v, self.w = ds / dt, dth / dt
        self._last = (wheel_l, wheel_r, t)
        return self.x, self.y, self.yaw
