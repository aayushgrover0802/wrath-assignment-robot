"""Trial scoring from simulator ground truth (brief, section 1). Pure python.

Success = all of:
  * robot declared TARGET_REACHED (self-report) and was stopped 1 s later
  * camera -> nearest point of the red chair's footprint in 1.0 +/- 0.2 m
  * optical axis within +/-15 deg of the chair's centre
  * no collision during the trial
  * declared before 120 s of sim time
Wrong target = declared TARGET_REACHED while the object it was facing/closest
to (within +/-20 deg of the optical axis) is a decoy or red non-chair.
"""
import math
import re

import config as C
from sim.geometry import footprint_distance, wrap

CSV_FIELDS = ["seed", "tag", "condition", "success", "wrong_target", "collision", "collided_with",
              "declared_reached", "timeout", "time_s", "final_range_m", "range_err_m", "final_heading_deg",
              "stopped", "approached", "cam_pitch_deg", "odom_noise_scale", "loop_mean_ms", "loop_worst_ms",
              "loop_hz", "fail_reason", "wall_time_s"]


def relation(cam_x, cam_y, yaw, obj):
    """(range to nearest footprint point, bearing of centre vs optical axis in deg)."""
    rng = footprint_distance(cam_x, cam_y, obj)
    brg = math.degrees(wrap(math.atan2(obj["y"] - cam_y, obj["x"] - cam_x) - yaw))
    return rng, brg


def parse_stats(status_log):
    """Last 'STATS k=v ...' message from the brain -> dict of floats."""
    for _t, msg in reversed(status_log):
        if msg.startswith("STATS"):
            return {k: float(v) for k, v in re.findall(r"(\w+)=([-\d.eE+]+)", msg)}
    return {}


def score(scene, x, y, yaw, *, declared_at, contact, t_end, stopped, status_log,
          tag="", cam_pitch_deg=0.0, odom_noise_scale=1.0, wall_time_s=0.0):
    cam_x, cam_y = x + C.CAM_FORWARD * math.cos(yaw), y + C.CAM_FORWARD * math.sin(yaw)
    target = next(o for o in scene["objects"] if o["role"] == "target")
    rng, brg = relation(cam_x, cam_y, yaw, target)

    approached, best = None, float("inf")
    for o in scene["objects"]:
        if o["role"] == "wall":
            continue
        r, b = relation(cam_x, cam_y, yaw, o)
        if abs(b) <= 20.0 and r < best:
            approached, best = o["id"], r

    declared = declared_at is not None
    timeout = (not declared) and contact is None
    in_range = abs(rng - C.TARGET_RANGE) <= C.RANGE_TOL
    in_heading = abs(brg) <= C.HEADING_TOL_DEG
    on_time = declared and declared_at <= C.MAX_SIM_TIME
    success = declared and stopped and contact is None and in_range and in_heading and on_time
    wrong = declared and approached is not None and approached != "target"

    if success:
        reason = ""
    elif contact is not None:
        reason = "collision"
    elif not declared:
        reason = "timeout"
    elif wrong:
        reason = "wrong_target"
    elif not in_range:
        reason = "range"
    elif not in_heading:
        reason = "heading"
    elif not stopped:
        reason = "not_stopped"
    else:
        reason = "late"

    st = parse_stats(status_log)
    return dict(
        seed=scene["seed"], tag=tag, condition=scene["condition"],
        success=int(success), wrong_target=int(wrong), collision=int(contact is not None),
        collided_with="|".join(contact[1]) if contact else "",
        declared_reached=int(declared), timeout=int(timeout),
        time_s=round(declared_at if declared else t_end, 2),
        final_range_m=round(rng, 3), range_err_m=round(rng - C.TARGET_RANGE, 3),
        final_heading_deg=round(brg, 2), stopped=int(stopped), approached=approached or "",
        cam_pitch_deg=cam_pitch_deg, odom_noise_scale=odom_noise_scale,
        loop_mean_ms=st.get("loop_mean_ms", ""), loop_worst_ms=st.get("loop_worst_ms", ""),
        loop_hz=st.get("loop_hz", ""), fail_reason=reason, wall_time_s=round(wall_time_s, 1),
    )
