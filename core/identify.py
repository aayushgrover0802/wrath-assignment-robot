"""Module 2, target identification: is this chair box the RED chair?

Two numbers from the box crop, both measured on the auto-labelled dataset
(seeds 100-129, see README Stage 3):
  red_fraction  share of strongly red pixels (HSV hue within +/-12 deg of red,
                saturation >= 170). The tight hue/saturation window is what keeps
                grey/blue chairs out under warm (2800 K) light, which tints
                grey towards orange (hue ~20 deg, saturation ~150).
  red_span      area of the red pixels' bounding box / box area. A decoy box with
                the red chair or red barrel BEHIND it can be 50 % red, but the red
                blob only covers part of the box; the real target fills it.
Rejected alternative: CLIP on crops (~100 ms/crop on CPU, and the colour test
already separates the classes on this data). Switch if lighting variation
pushes target acceptance below ~95 %.
The red barrel/box also pass this test: rejecting non-chairs is the
detector's job (COCO class 'chair').
"""
import cv2
import numpy as np

HUE_MAX = 6          # OpenCV hue is 0..179 (2 deg/unit): red = [0,6] U [174,179]
SAT_MIN = 170
VAL_MIN = 40
RED_FRACTION_MIN = 0.10
RED_SPAN_MIN = 0.60
_K = np.ones((3, 3), np.uint8)


def red_metrics(rgb, box):
    """(red_fraction, red_span) of the crop. rgb: HxWx3 uint8 RGB; box: x1,y1,x2,y2."""
    h_img, w_img = rgb.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w_img, x2), min(h_img, y2)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return 0.0, 0.0
    hsv = cv2.cvtColor(np.ascontiguousarray(rgb[y1:y2, x1:x2]), cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    red = (((h <= HUE_MAX) | (h >= 180 - HUE_MAX)) & (s >= SAT_MIN) & (v >= VAL_MIN)).astype(np.uint8)
    frac = float(red.mean())
    red = cv2.morphologyEx(red, cv2.MORPH_OPEN, _K)       # drop isolated noise pixels
    ys, xs = np.nonzero(red)
    if len(xs) == 0:
        return frac, 0.0
    span = (np.ptp(xs) + 1) * (np.ptp(ys) + 1) / float((x2 - x1) * (y2 - y1))
    return frac, float(span)


def is_red_chair(rgb, box):
    frac, span = red_metrics(rgb, box)
    return frac >= RED_FRACTION_MIN and span >= RED_SPAN_MIN, frac, span
