"""Modules 5, 7, 8: search, final approach and mission logic, as one finite
state machine. Pure python, no ROS: nodes/brain.py feeds it sensor data, and
eval/headless_trial.py drives it directly for fast debugging.

States and transitions
  SPIN      rotate 360 deg in place at 0.6 rad/s, looking   -> APPROACH if a target track is confirmed
                                                             -> EXPLORE after a full turn
  EXPLORE   drive (A* + pure pursuit) to the most open, not-yet-visited
            direction seen by the LiDAR (<= 2.5 m away)      -> SPIN on arrival / 15 s; APPROACH on confirm
  APPROACH  A* to a stand-off point ~1.4 m from the chair centre (first free
            one on a ring, starting from the robot's side)   -> FINAL on arrival, or when < 1.8 m and
                                                               seen in the last 0.5 s
  FINAL     visual servo on fresh camera range/bearing only: w = 1.5*bearing,
            v = 0.5*(range - 1.0), dead band 3 cm           -> VERIFY when 5 frames in a row are
                                                               within 5 cm and 3.5 deg
  VERIFY    stand still 0.5 s; >= 2 fresh frames still in tolerance -> DONE (publish TARGET_REACHED)
  BACKUP    reverse 1.5 s when no progress for 3 s while driving, then replan
Lost target: FINAL without a fresh detection turns towards the tracked
position; after 3 s it falls back to APPROACH; if the track disappears -> SPIN.

Search rejected alternative: frontier exploration on the LiDAR map (more
complete, but more code to own in 4-5 h). Switch if timeouts dominate failures.
Control rejected alternative: driving to the odometry stand-off point and
stopping there: odometry drifts 2-4 %, the camera does not.
"""
import math
import time

import numpy as np

import config as C
from core.grid_planner import GridMap, pure_pursuit, safety_scale
from core.identify import is_red_chair
from core.ranging import estimate
from core.tracker import TargetTracker

SPIN_W = 0.6
STANDOFF = C.CHAIR_W / 2 + C.TARGET_RANGE + C.CAM_FORWARD     # robot centre -> chair centre
FINAL_DIST = STANDOFF + 0.4        # only switch to visual servoing this close (or at the stand-off point)
STOP_RANGE_TOL = 0.05
STOP_BEARING_TOL = math.radians(3.5)


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


class Mission:
    def __init__(self, detector, range_method="ground", detector_every=1, log=print):
        self.detector = detector
        self.range_method = range_method
        self.detector_every = max(1, int(detector_every))
        self.log = log
        self.tracker = TargetTracker()
        self.grid = GridMap()
        self.scan = None
        self.state = "SPIN"
        self.state_t = 0.0
        self.events = []
        self.tick = 0
        self.path = None
        self.path_t = -1e9
        self.goal = None
        self.visited = []
        self.spin_turned = 0.0
        self.last_yaw = None
        self.fresh = []                 # [(t, range, bearing, track_id)] of the current target track
        self.target_id = None
        self.in_tol = 0
        self.progress = []              # [(t, x, y, v_cmd)]
        self.prev_state = "SPIN"
        self.standoff_shift = 0          # ring offset, bumped when an approach side is blocked
        self.timing = {}

    # ------------------------------------------------------------- inputs
    def on_scan(self, pose, ranges, angle_min, angle_inc):
        t0 = time.perf_counter()
        self.scan = (np.asarray(ranges, dtype=np.float32), angle_min, angle_inc)
        self.grid.add_scan(pose, ranges, angle_min, angle_inc)
        self.timing["mapping"] = 1000 * (time.perf_counter() - t0)

    def _perceive(self, t, pose, rgb):
        tm = self.timing
        dets = self.detector(rgb)
        tm["detector"] = getattr(self.detector, "last_ms", 0.0)
        t0 = time.perf_counter()
        cands = []
        for d in dets:
            ok, frac, _span = is_red_chair(rgb, d["box"])
            if ok:
                cands.append((d["box"], frac))
        t1 = time.perf_counter()
        meas = []
        for box, frac in cands:
            r, b = estimate(box, self.range_method)
            if r is not None:
                meas.append((r, b, frac))
        t2 = time.perf_counter()
        ids = self.tracker.update(t, pose, meas)
        self.tracker.mark_misses(pose, set(ids))
        tgt = self.tracker.target()
        self.target_id = tgt.id if tgt else None
        for (r, b, _f), tid in zip(meas, ids):
            if tid == self.target_id:
                self.fresh.append((t, r, b, tid))
        self.fresh = [f for f in self.fresh if t - f[0] < 2.0]
        t3 = time.perf_counter()
        tm["identify"] = 1000 * (t1 - t0)
        tm["range"] = 1000 * (t2 - t1)
        tm["tracker"] = 1000 * (t3 - t2)

    # ------------------------------------------------------------ helpers
    def _set(self, t, s):
        if s != self.state:
            self.prev_state = self.state
            self.state, self.state_t = s, t
            self.path, self.path_t = None, -1e9
            self.in_tol = 0
            if s == "SPIN":
                self.spin_turned, self.last_yaw = 0.0, None
            self.events.append(f"STATE {s}")

    def _latest(self, t, max_age):
        return self.fresh[-1] if self.fresh and t - self.fresh[-1][0] <= max_age else None

    def _follow(self, t, pose, goal, replan_every=1.5):
        t0 = time.perf_counter()
        if self.path is None or t - self.path_t > replan_every:
            g = self.grid.nearest_free(*goal, max_r=0.6)
            self.path = self.grid.astar(pose[:2], g) if g else None
            self.path_t = t
        self.timing["planner"] = 1000 * (time.perf_counter() - t0)
        if not self.path:
            return 0.0, 0.0, False, False
        v, w, done = pure_pursuit(pose, self.path)
        return v, w, done, True

    def _explore_goal(self, pose):
        if self.scan is None:
            return None
        r, amin, ainc = self.scan
        x, y, yaw = pose
        n = len(r)
        best, best_score = None, -1e9
        for k in range(0, 360, 15):
            a = math.radians(k) - math.pi
            idx = int(round((a - amin) / ainc)) % n
            half = int(math.radians(8) / ainc)
            sector = np.take(r, range(idx - half, idx + half + 1), mode="wrap")
            free = float(np.min(np.where(np.isfinite(sector), sector, C.LIDAR_RANGE))) - 0.5
            if free < 0.8:
                continue
            d = min(free, 2.5)
            gx, gy = x + d * math.cos(yaw + a), y + d * math.sin(yaw + a)
            if not self.grid.free(gx, gy):
                continue
            near = min((math.hypot(gx - vx, gy - vy) for vx, vy in self.visited), default=9.0)
            score = d + min(near, 3.0) - (2.0 if near < 1.5 else 0.0)
            if score > best_score:
                best, best_score = (gx, gy), score
        return best

    def _standoff(self, pose, tgt):
        tx, ty = tgt.x
        base = math.atan2(pose[1] - ty, pose[0] - tx) + self.standoff_shift * math.radians(60)
        for k in (0, 1, -1, 2, -2, 3, -3, 4, -4, 6, -6, 9):
            a = base + k * math.radians(20)
            gx, gy = tx + STANDOFF * math.cos(a), ty + STANDOFF * math.sin(a)
            if self.grid.free(gx, gy):
                return gx, gy
        return tx + STANDOFF * math.cos(base), ty + STANDOFF * math.sin(base)

    def _stuck(self, t, pose, v):
        self.progress.append((t, pose[0], pose[1], v))
        self.progress = [p for p in self.progress if t - p[0] <= 3.0]
        if len(self.progress) < 10 or t - self.progress[0][0] < 2.9:
            return False
        moved = math.hypot(pose[0] - self.progress[0][1], pose[1] - self.progress[0][2])
        trying = np.mean([p[3] for p in self.progress]) > 0.1
        return trying and moved < 0.1

    # --------------------------------------------------------------- step
    def step(self, t, pose, rgb=None):
        """One control tick. pose = odom (x, y, yaw). rgb = new image or None.
        Returns (v, w, events)."""
        self.events = []
        self.timing = {k: 0.0 for k in ("detector", "identify", "range", "tracker", "planner")}
        self.tick += 1
        if rgb is not None and (self.tick % self.detector_every == 0):
            self._perceive(t, pose, rgb)
        x, y, yaw = pose
        tgt = self.tracker.target()
        v = w = 0.0
        s = self.state

        if s in ("SPIN", "EXPLORE") and tgt is not None:
            self.log(f"[brain] target confirmed: track {tgt.id} at ({tgt.x[0]:.2f},{tgt.x[1]:.2f}) "
                     f"after {tgt.hits} hits, red={tgt.red:.2f}")
            self._set(t, "APPROACH")
            s = self.state

        if s == "SPIN":
            if self.last_yaw is not None:
                self.spin_turned += abs(wrap(yaw - self.last_yaw))
            self.last_yaw = yaw
            v, w = 0.0, SPIN_W
            if self.spin_turned >= 2 * math.pi:
                self.visited.append((x, y))
                self.goal = self._explore_goal(pose)
                if self.goal is not None:
                    self._set(t, "EXPLORE")
                else:
                    self.spin_turned = 0.0

        elif s == "EXPLORE":
            v, w, done, ok = self._follow(t, pose, self.goal, replan_every=2.0)
            if done or not ok or t - self.state_t > 15.0:
                self._set(t, "SPIN")

        elif s == "APPROACH":
            if tgt is None:
                self._set(t, "SPIN")
            else:
                d = math.hypot(tgt.x[0] - x, tgt.x[1] - y)
                if d < FINAL_DIST and self._latest(t, 0.5):
                    self._set(t, "FINAL")
                else:
                    v, w, done, ok = self._follow(t, pose, self._standoff(pose, tgt))
                    if not ok:
                        # No A* path (usually drift has smeared the map around the robot).
                        # Fall back to driving straight at the chair; the safety layer
                        # still stops it, and the stuck check then backs it up.
                        b = wrap(math.atan2(tgt.x[1] - y, tgt.x[0] - x) - yaw)
                        w = max(-0.8, min(0.8, 1.5 * b))
                        v = 0.2 if abs(b) < math.radians(30) else 0.0
                    if done:
                        self._set(t, "FINAL")

        elif s == "FINAL":
            f = self._latest(t, 0.6)
            if f is not None:
                _tf, r, b, _id = f
                er = r - C.TARGET_RANGE
                w = max(-0.8, min(0.8, 1.5 * b))
                v = 0.0 if abs(b) > math.radians(20) or abs(er) < 0.03 else max(-0.12, min(0.25, 0.5 * er))
                recent = [q for q in self.fresh if t - q[0] < 0.6]
                rr = float(np.median([q[1] for q in recent[-5:]]))
                if abs(rr - C.TARGET_RANGE) < STOP_RANGE_TOL and abs(b) < STOP_BEARING_TOL:
                    self.in_tol += 1
                else:
                    self.in_tol = 0
                if self.in_tol >= 5:
                    self._set(t, "VERIFY")
                    v = w = 0.0
            else:
                self.in_tol = 0
                if tgt is None:
                    self._set(t, "SPIN")
                else:
                    b = wrap(math.atan2(tgt.x[1] - y, tgt.x[0] - x) - yaw)
                    v, w = 0.0, max(-0.6, min(0.6, 1.2 * b))
                    last = self.fresh[-1][0] if self.fresh else self.state_t
                    if t - max(last, self.state_t) > 3.0:
                        self._set(t, "APPROACH")

        elif s == "VERIFY":
            v = w = 0.0
            if t - self.state_t >= 0.5:
                recent = [q for q in self.fresh if q[0] > self.state_t]
                good = [q for q in recent if abs(q[1] - C.TARGET_RANGE) < 0.08 and abs(q[2]) < math.radians(6)]
                if len(good) >= 2:
                    self._set(t, "DONE")
                    r_med = float(np.median([q[1] for q in good]))
                    b_med = math.degrees(float(np.median([q[2] for q in good])))
                    self.events.append(f"TARGET_REACHED range={r_med:.3f} bearing_deg={b_med:.2f} t={t:.2f}")
                else:
                    self._set(t, "FINAL")

        elif s == "BACKUP":
            v, w = -0.15, 0.0
            if t - self.state_t > 1.5:
                self._set(t, self.prev_state if self.prev_state not in ("BACKUP", "DONE") else "SPIN")

        elif s == "DONE":
            v = w = 0.0

        v_wanted = v
        if self.scan is not None and v > 0:
            v = safety_scale(*self.scan, v)
        if self.state in ("EXPLORE", "APPROACH", "FINAL") and self._stuck(t, pose, max(v_wanted, 0.0)):
            self.log(f"[brain] no progress for 3 s in {self.state} -> BACKUP")
            self.progress = []
            if self.state == "FINAL":            # blocked on this side of the chair: try another side
                self.standoff_shift += 1
                self._set(t, "BACKUP")
                self.prev_state = "APPROACH"
            else:
                self._set(t, "BACKUP")
        return v, w, self.events
