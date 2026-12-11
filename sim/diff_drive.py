"""Kinematic differential-drive model (unicycle) with velocity + acceleration limits.

Design choice: the robot is KINEMATIC, not a PhysX articulation. The brief
asks for a differential-drive base with speed limits; it does not ask for
wheel dynamics. A kinematic base removes the riskiest simulator setup step
(URDF import + wheel/joint controller tuning). Cost: no wheel slip, no push-
back from obstacles. Collisions come from the simulator's contact query plus
footprint overlap (sim/run_sim.py robot_contacts), and a trial ends at first contact.
"""
import math

import config as C
from sim.geometry import wrap


def _clip(v, lo, hi):
    return max(lo, min(hi, v))


class DiffDrive:
    def __init__(self, x, y, yaw):
        self.x, self.y, self.yaw = x, y, yaw
        self.v = 0.0
        self.w = 0.0
        self.wheel_l = 0.0   # wheel angles (rad): what perfect encoders would read
        self.wheel_r = 0.0
        self.wheel_vl = 0.0
        self.wheel_vr = 0.0

    def step(self, v_cmd, w_cmd, dt):
        v_cmd = _clip(v_cmd, -C.V_MAX, C.V_MAX)
        w_cmd = _clip(w_cmd, -C.W_MAX, C.W_MAX)
        self.v += _clip(v_cmd - self.v, -C.A_MAX * dt, C.A_MAX * dt)
        self.w += _clip(w_cmd - self.w, -C.ALPHA_MAX * dt, C.ALPHA_MAX * dt)
        th = self.yaw + 0.5 * self.w * dt            # midpoint integration
        self.x += self.v * math.cos(th) * dt
        self.y += self.v * math.sin(th) * dt
        self.yaw = wrap(self.yaw + self.w * dt)
        self.wheel_vl = (self.v - self.w * C.WHEEL_BASE / 2) / C.WHEEL_RADIUS
        self.wheel_vr = (self.v + self.w * C.WHEEL_BASE / 2) / C.WHEEL_RADIUS
        self.wheel_l += self.wheel_vl * dt
        self.wheel_r += self.wheel_vr * dt

    def camera_xy(self):
        return (self.x + C.CAM_FORWARD * math.cos(self.yaw),
                self.y + C.CAM_FORWARD * math.sin(self.yaw))
