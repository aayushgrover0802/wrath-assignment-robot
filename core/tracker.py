"""Module 4, tracker: a static-target Kalman filter per candidate, in the ODOM frame.

Each accepted red-chair detection becomes a measurement of the chair CENTRE:
  centre = camera + (range + half chair depth) * [cos(yaw + bearing), sin(yaw + bearing)]
Its covariance comes from the measured range error (grows ~ r^2, Stage 3)
and the bearing error (~1 deg), rotated into the odom frame.
* Association: Mahalanobis gate (chi2, 2 dof, 99 %); nothing in the gate -> new track.
* Outliers: a single wrong detection starts a track that never reaches
  CONFIRM_HITS and is dropped after MAX_MISSES frames where it should have been
  visible but was not.
* Dropouts: tracks persist without detections (static target); process noise
  Q slowly inflates P to absorb odometry drift.
* Two candidates in view: each keeps its own track; the target is the
  confirmed track with most hits (ties: highest mean red fraction).
Rejected alternative: no tracker (act on the latest frame). Switch back if
the confirmation delay ever costs more than it saves (it cannot reject the
decoy-in-front-of-target frames otherwise).
"""
import math

import numpy as np

import config as C

GATE_CHI2 = 9.21
CONFIRM_HITS = 3
MAX_MISSES = 8
Q_PER_S = 0.01            # m^2/s added to P diagonal


def meas_cov(r, b_world):
    sr = 0.03 + 0.012 * r * r                 # from offline eval: ~2 cm @1 m, ~13 cm @4-6 m median
    sb = math.radians(1.2)
    R_local = np.diag([sr * sr, (max(r, 0.3) * sb) ** 2])
    c, s = math.cos(b_world), math.sin(b_world)
    Rot = np.array([[c, -s], [s, c]])
    return Rot @ R_local @ Rot.T


class Track:
    _next = 0

    def __init__(self, z, Rz, t, red):
        self.id = Track._next
        Track._next += 1
        self.x = z.copy()
        self.P = Rz.copy()
        self.hits, self.misses = 1, 0
        self.t = t
        self.last_seen = t
        self.red_sum = red

    @property
    def confirmed(self):
        return self.hits >= CONFIRM_HITS

    @property
    def red(self):
        return self.red_sum / self.hits


class TargetTracker:
    def __init__(self):
        self.tracks = []

    @staticmethod
    def measurement(pose, rng, brg):
        """Robot pose (x, y, yaw) in odom + camera range/bearing -> (centre xy, covariance)."""
        x, y, yaw = pose
        cx, cy = x + C.CAM_FORWARD * math.cos(yaw), y + C.CAM_FORWARD * math.sin(yaw)
        bw = yaw + brg
        d = rng + C.CHAIR_W / 2
        return np.array([cx + d * math.cos(bw), cy + d * math.sin(bw)]), meas_cov(rng, bw)

    def predict(self, t):
        for tr in self.tracks:
            dt = max(0.0, t - tr.t)
            tr.P = tr.P + np.eye(2) * Q_PER_S * dt
            tr.t = t

    def update(self, t, pose, meas):
        """meas: list of (range, bearing, red_fraction). Returns the track id each one went to."""
        self.predict(t)
        assigned = []
        used = set()
        for rng, brg, red in meas:
            z, Rz = self.measurement(pose, rng, brg)
            best, best_d2 = None, GATE_CHI2
            for tr in self.tracks:
                if tr.id in used:
                    continue
                S = tr.P + Rz
                v = z - tr.x
                d2 = float(v @ np.linalg.solve(S, v))
                if d2 < best_d2:
                    best, best_d2 = tr, d2
            if best is None:
                best = Track(z, Rz, t, red)
                self.tracks.append(best)
            else:
                S = best.P + Rz
                K = best.P @ np.linalg.inv(S)
                best.x = best.x + K @ (z - best.x)
                best.P = (np.eye(2) - K) @ best.P
                best.hits += 1
                best.red_sum += red
                best.misses = 0
                best.last_seen = t
            used.add(best.id)
            assigned.append(best.id)
        return assigned

    def mark_misses(self, pose, seen_ids, max_range=6.0):
        """Tracks that should be in view (inside FOV, < max_range) but were not detected get a miss."""
        x, y, yaw = pose
        half = math.radians(C.HFOV_DEG / 2) - 0.1
        keep = []
        for tr in self.tracks:
            dx, dy = tr.x[0] - x, tr.x[1] - y
            d = math.hypot(dx, dy)
            b = math.atan2(math.sin(math.atan2(dy, dx) - yaw), math.cos(math.atan2(dy, dx) - yaw))
            if tr.id not in seen_ids and abs(b) < half and 0.8 < d < max_range:
                tr.misses += 1
            if tr.misses <= MAX_MISSES or tr.hits >= 3 * CONFIRM_HITS:
                keep.append(tr)
        self.tracks = keep

    def target(self):
        conf = [tr for tr in self.tracks if tr.confirmed]
        if not conf:
            return None
        return max(conf, key=lambda tr: (tr.hits - 2 * tr.misses, tr.red))
