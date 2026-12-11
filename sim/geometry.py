"""2D footprint geometry. Pure python, no simulator, no ROS.

Used by: scene_gen (placement checks), scorer (collisions, final range),
auto-labeller (later). Every object in the scene dict has a footprint:
  shape == 'cylinder'        -> 'radius'
  shape in ('box', 'chair')  -> 'half_extents' [hx, hy] rotated by 'yaw'
"""
import math


def wrap(a):
    """Wrap an angle to (-pi, pi]."""
    return math.atan2(math.sin(a), math.cos(a))


def _to_local(px, py, obj):
    dx, dy = px - obj["x"], py - obj["y"]
    c, s = math.cos(obj["yaw"]), math.sin(obj["yaw"])
    return c * dx + s * dy, -s * dx + c * dy


def nearest_point(px, py, obj):
    """Closest point of the object's footprint to (px, py), world frame."""
    if obj["shape"] == "cylinder":
        d = math.hypot(px - obj["x"], py - obj["y"])
        if d <= obj["radius"]:
            return px, py
        k = obj["radius"] / d
        return obj["x"] + (px - obj["x"]) * k, obj["y"] + (py - obj["y"]) * k
    hx, hy = obj["half_extents"]
    lx, ly = _to_local(px, py, obj)
    lx, ly = max(-hx, min(hx, lx)), max(-hy, min(hy, ly))
    c, s = math.cos(obj["yaw"]), math.sin(obj["yaw"])
    return obj["x"] + c * lx - s * ly, obj["y"] + s * lx + c * ly


def footprint_distance(px, py, obj):
    """Distance from a point to the object's footprint (0 if inside)."""
    nx, ny = nearest_point(px, py, obj)
    return math.hypot(px - nx, py - ny)


def first_collision(px, py, radius, objects, ignore_ids=()):
    """Id of the first object a circle (px, py, radius) overlaps, else None."""
    for o in objects:
        if o["id"] in ignore_ids:
            continue
        if footprint_distance(px, py, o) < radius:
            return o["id"]
    return None
