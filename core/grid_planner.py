"""Module 6, mapping + planning: LiDAR occupancy grid in the odom frame, A* on
an inflated copy, pure-pursuit follower, and a reactive safety layer.

* Grid: 0.1 m cells, 18 x 18 m centred on the start pose (covers any start in
  an 8 m arena). Each scan endpoint adds a hit; a cell is an obstacle after 2
  hits (filters single noisy returns). Unknown = free (optimistic): the robot
  only plans around what it has seen.
* Footprint: obstacles are dilated by robot radius + 0.12 m margin, so A*
  plans for a point robot. Narrow gaps below ~0.6 m close automatically.
* Local minima: A* is global on the grid, so there are none in planning; the
  reactive layer only slows/stops, it never steers, so it cannot trap the
  robot either. If no progress for 3 s the mission backs up and replans.
Rejected alternative: pure reactive avoidance (VFH / potential fields): local
minima behind boxes. Switch if planning time ever breaks the 5 Hz budget.
"""
import heapq
import math

import cv2
import numpy as np

import config as C

RES = 0.1
SIZE = 180
ORIGIN = -SIZE * RES / 2            # odom coordinate of cell (0, 0) corner
INFLATE = C.ROBOT_RADIUS + 0.12
OCC_HITS = 2


class GridMap:
    def __init__(self):
        self.hits = np.zeros((SIZE, SIZE), np.uint8)
        self._inflated = None
        k = int(math.ceil(INFLATE / RES))
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))

    def to_cell(self, x, y):
        return int((x - ORIGIN) / RES), int((y - ORIGIN) / RES)

    def to_xy(self, i, j):
        return ORIGIN + (i + 0.5) * RES, ORIGIN + (j + 0.5) * RES

    def add_scan(self, pose, ranges, angle_min, angle_inc):
        x, y, yaw = pose
        r = np.asarray(ranges)
        a = angle_min + angle_inc * np.arange(len(r))
        ok = np.isfinite(r) & (r < C.LIDAR_RANGE - 0.05)
        px = x + r[ok] * np.cos(yaw + a[ok])
        py = y + r[ok] * np.sin(yaw + a[ok])
        i = ((px - ORIGIN) / RES).astype(int)
        j = ((py - ORIGIN) / RES).astype(int)
        m = (i >= 0) & (i < SIZE) & (j >= 0) & (j < SIZE)
        np.add.at(self.hits, (i[m], j[m]), 1)
        np.minimum(self.hits, 50, out=self.hits)
        self._inflated = None

    def inflated(self):
        if self._inflated is None:
            occ = (self.hits >= OCC_HITS).astype(np.uint8)
            self._inflated = cv2.dilate(occ, self._kernel) > 0
        return self._inflated

    def free(self, x, y):
        i, j = self.to_cell(x, y)
        return 0 <= i < SIZE and 0 <= j < SIZE and not self.inflated()[i, j]

    def nearest_free(self, x, y, max_r=1.0):
        if self.free(x, y):
            return x, y
        for r in np.arange(RES, max_r + 1e-9, RES):
            for a in np.linspace(0, 2 * math.pi, max(8, int(2 * math.pi * r / RES)), endpoint=False):
                if self.free(x + r * math.cos(a), y + r * math.sin(a)):
                    return x + r * math.cos(a), y + r * math.sin(a)
        return None

    def astar(self, start, goal, extra_blocked=None):
        """8-connected A* from start xy to goal xy. Returns list of xy waypoints or None."""
        blocked = self.inflated().copy()
        if extra_blocked is not None:
            blocked |= extra_blocked
        si, sj = self.to_cell(*start)
        gi, gj = self.to_cell(*goal)
        if not (0 <= gi < SIZE and 0 <= gj < SIZE and 0 <= si < SIZE and 0 <= sj < SIZE):
            return None
        k = int(math.ceil(INFLATE / RES)) + 2   # the robot may stand inside a margin after drift
        blocked[max(0, si - k):si + k + 1, max(0, sj - k):sj + k + 1] = False
        if blocked[gi, gj]:
            return None
        g = np.full((SIZE, SIZE), np.inf, np.float32)
        parent = {}
        g[si, sj] = 0.0
        pq = [(0.0, si, sj)]
        moves = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
                 (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414)]
        while pq:
            f, i, j = heapq.heappop(pq)
            if (i, j) == (gi, gj):
                break
            gc = g[i, j]
            for di, dj, c in moves:
                ni, nj = i + di, j + dj
                if not (0 <= ni < SIZE and 0 <= nj < SIZE) or blocked[ni, nj]:
                    continue
                ng = gc + c
                if ng < g[ni, nj]:
                    g[ni, nj] = ng
                    parent[(ni, nj)] = (i, j)
                    heapq.heappush(pq, (ng + math.hypot(gi - ni, gj - nj), ni, nj))
        if (gi, gj) != (si, sj) and (gi, gj) not in parent:
            return None
        cells = [(gi, gj)]
        while cells[-1] != (si, sj):
            cells.append(parent[cells[-1]])
        cells.reverse()
        return [self.to_xy(i, j) for i, j in cells[::3]] + [goal]


def pure_pursuit(pose, path, lookahead=0.5, v_max=0.4):
    """(v, w, done). Turns in place when the carrot is more than 60 deg off."""
    x, y, yaw = pose
    while len(path) > 1 and math.hypot(path[0][0] - x, path[0][1] - y) < lookahead:
        path.pop(0)
    gx, gy = path[0]
    d = math.hypot(gx - x, gy - y)
    if len(path) == 1 and d < 0.15:
        return 0.0, 0.0, True
    alpha = math.atan2(math.sin(math.atan2(gy - y, gx - x) - yaw), math.cos(math.atan2(gy - y, gx - x) - yaw))
    if abs(alpha) > math.radians(60):
        return 0.0, max(-1.2, min(1.2, 2.0 * alpha)), False
    v = v_max * max(0.3, math.cos(alpha)) * min(1.0, d / 0.5 + 0.3)
    w = 2.0 * v * math.sin(alpha) / max(lookahead, 1e-3)
    return v, max(-C.W_MAX, min(C.W_MAX, w)), False


def safety_scale(ranges, angle_min, angle_inc, v):
    """Reactive layer: scale forward speed by the closest LiDAR return in front.
    Stop at 0.33 m from the robot centre (~16 cm of clearance), full speed beyond 0.8 m."""
    if v <= 0:
        return v
    r = np.asarray(ranges)
    a = angle_min + angle_inc * np.arange(len(r))
    a = np.arctan2(np.sin(a), np.cos(a))
    r = np.where(np.isfinite(r), r, 99.0)          # no return = far away
    lateral = np.abs(r * np.sin(a))
    fwd = r * np.cos(a)
    # only returns inside the swept corridor (robot width + 4 cm) AND in front of the body:
    # things beside the robot do not block forward motion
    ahead = (fwd > 0.05) & (lateral < C.ROBOT_RADIUS + 0.04) & (r < 90)
    if not ahead.any():
        return v
    d = float(np.min(fwd[ahead]))
    if d < 0.33:
        return 0.0
    return v * min(1.0, (d - 0.33) / 0.47)
