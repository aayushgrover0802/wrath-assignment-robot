"""Module 3, range and bearing to the chair from ONE camera box (never LiDAR).

Camera: pinhole, fx = fy ~ 465.6 px, principal point at the image centre,
height h = 0.30 m, level. Bearing: + = target to the LEFT (CCW, ROS convention).

Method A, GROUND CONTACT (kept): the box bottom edge is where the chair's
  nearest legs touch the floor. A floor point seen (v - cy) px below the
  centre row is at forward distance  Z = h * fy / (v - cy). Range = Z * sqrt(1 + x_c^2).
  Error per pixel grows like  dZ/dv = Z^2 / (h * fy):  ~0.7 cm/px at 1 m, ~18 cm/px at 5 m.
  Breaks when: the feet are cut off by the image bottom (closer than ~0.58 m),
  the feet are occluded, or the camera pitch is wrong (1 deg pitch error ->
  ~6 % range error at 1 m).
Method B, KNOWN HEIGHT (ablation alternative): the chair is H = 0.90 m tall, so
  Z = fy * H / box_height_px. Breaks when the top is out of frame: the backrest
  leaves the image at ~1.2 m, i.e. exactly during the final approach. Also biased
  by +/- half a chair depth depending on which way the chair faces.
"""
import math

import config as C

EDGE = 3   # px: a box edge this close to the image border is "cut off"


def bearing(box):
    u = 0.5 * (box[0] + box[2])
    return -math.atan((u - C.CX) / C.FX)


def range_ground(box):
    """Range (m) to the chair's floor contact, or None if the feet are not visible."""
    x1, y1, x2, y2 = box
    if y2 >= C.IMG_H - EDGE:
        return None
    yc = (y2 - C.CY) / C.FY
    if yc < 0.02:                 # at/above the horizon: > 15 m, meaningless
        return None
    xc = (0.5 * (x1 + x2) - C.CX) / C.FX
    z = C.CAM_HEIGHT / yc
    return z * math.sqrt(1.0 + xc * xc)


def range_height(box, height=C.CHAIR_H):
    """Range (m) from apparent box height, or None if the box is cut at top/bottom."""
    x1, y1, x2, y2 = box
    if y1 <= EDGE or y2 >= C.IMG_H - EDGE or y2 - y1 < 4:
        return None
    xc = (0.5 * (x1 + x2) - C.CX) / C.FX
    z = C.FY * height / (y2 - y1)
    return z * math.sqrt(1.0 + xc * xc)


def estimate(box, method="ground"):
    """(range_m or None, bearing_rad)."""
    r = range_ground(box) if method == "ground" else range_height(box)
    return r, bearing(box)
