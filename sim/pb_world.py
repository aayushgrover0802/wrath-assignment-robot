"""PyBullet world: builds the seeded scene and provides the three sensors and
the contact check. No ROS in this file, so it can be tested and used offline
(dataset capture, unit tests) exactly as the live simulator uses it.

Why PyBullet (design note): CPU-only and pip-installable, so a reviewer can
rerun any seed on an ordinary laptop with no GPU; same python 3.10 as ROS 2
Humble; real contact queries (the brief scores collisions from simulator
contacts); and a per-pixel segmentation mask for free auto-labelling.

Robot: kinematic (pose set every step from the diff-drive model, sim/diff_drive.py).
Its collision cylinder is used only for contact queries, never pushed by physics.
"""
import math

import numpy as np
import pybullet as p

import config as C
from sim.scene_gen import COLORS, chair_parts


def kelvin_to_rgb(k):
    """Approximate black-body colour (Tanner Helland fit), normalised so max = 1."""
    t = k / 100.0
    r = 255.0 if t <= 66 else 329.698727446 * (t - 60) ** -0.1332047592
    g = (99.4708025861 * math.log(t) - 161.1195681661) if t <= 66 else 288.1221695283 * (t - 60) ** -0.0755148492
    b = 255.0 if t >= 66 else (0.0 if t <= 19 else 138.5177312231 * math.log(t - 10) - 305.0447927307)
    rgb = np.clip([r, g, b], 0, 255) / 255.0
    return (rgb / rgb.max()).tolist()


class PyBulletWorld:
    def __init__(self, scene, gui=False, cam_pitch_down_deg=0.0):
        self.scene = scene
        self.cid = p.connect(p.GUI if gui else p.DIRECT)
        p.resetSimulation(physicsClientId=self.cid)
        p.setGravity(0, 0, -9.81, physicsClientId=self.cid)
        if gui:
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, physicsClientId=self.cid)
            p.resetDebugVisualizerCamera(9.5, 0, -89.9, [0, 0, 0], physicsClientId=self.cid)
        self.cam_pitch = math.radians(cam_pitch_down_deg)
        self.body_to_obj = {}      # pybullet body id -> scene object id
        self.obj_to_body = {}
        self._build()
        self._setup_camera()
        self._setup_lidar()

    # --------------------------------------------------------------- build
    def _shape(self, kind, size, rgb, offset=(0, 0, 0)):
        rgba = list(rgb) + [1.0]
        if kind == "box":
            he = [s / 2 for s in size]
            col = dict(shapeType=p.GEOM_BOX, halfExtents=he, collisionFramePosition=offset)
            vis = dict(shapeType=p.GEOM_BOX, halfExtents=he, rgbaColor=rgba, visualFramePosition=offset)
        else:  # cylinder: size = (radius, height)
            col = dict(shapeType=p.GEOM_CYLINDER, radius=size[0], height=size[1], collisionFramePosition=offset)
            vis = dict(shapeType=p.GEOM_CYLINDER, radius=size[0], length=size[1], rgbaColor=rgba,
                       visualFramePosition=offset)
        return col, vis

    def _body(self, parts, pos, yaw):
        """Static body from one or more (kind, size, rgb, offset) parts."""
        cid = self.cid
        if len(parts) == 1:
            c, v = self._shape(*parts[0])
            col = p.createCollisionShape(physicsClientId=cid, **c)
            vis = p.createVisualShape(physicsClientId=cid, **v)
        else:
            cols = [self._shape(*pt)[0] for pt in parts]
            viss = [self._shape(*pt)[1] for pt in parts]
            col = p.createCollisionShapeArray(
                shapeTypes=[c["shapeType"] for c in cols],
                halfExtents=[c.get("halfExtents", [0, 0, 0]) for c in cols],
                collisionFramePositions=[c["collisionFramePosition"] for c in cols],
                physicsClientId=cid)
            vis = p.createVisualShapeArray(
                shapeTypes=[v["shapeType"] for v in viss],
                halfExtents=[v.get("halfExtents", [0, 0, 0]) for v in viss],
                rgbaColors=[v["rgbaColor"] for v in viss],
                visualFramePositions=[v["visualFramePosition"] for v in viss],
                physicsClientId=cid)
        return p.createMultiBody(0, col, vis, basePosition=pos,
                                 baseOrientation=p.getQuaternionFromEuler([0, 0, yaw]),
                                 physicsClientId=cid)

    def _build(self):
        a = C.ARENA_SIZE + 2 * C.WALL_THICKNESS + 1.0
        self.floor = self._body([("box", (a, a, 0.02), COLORS["floor"], (0, 0, 0))], (0, 0, -0.01), 0.0)
        for o in self.scene["objects"]:
            if o["shape"] == "chair":
                parts = [("box", size, o["rgb"], center) for _n, size, center in chair_parts()]
                bid = self._body(parts, (o["x"], o["y"], 0.0), o["yaw"])
            elif o["shape"] == "box":
                sx, sy, sz = o["size"]
                bid = self._body([("box", (sx, sy, sz), o["rgb"], (0, 0, 0))], (o["x"], o["y"], sz / 2), o["yaw"])
            else:
                bid = self._body([("cylinder", (o["radius"], o["height"]), o["rgb"], (0, 0, 0))],
                                 (o["x"], o["y"], o["height"] / 2), 0.0)
            self.body_to_obj[bid] = o["id"]
            self.obj_to_body[o["id"]] = bid
        # robot: body cylinder (contact queries) + white camera nose (visual)
        r = self.scene["robot"]
        col = p.createCollisionShape(p.GEOM_CYLINDER, radius=C.ROBOT_RADIUS, height=C.ROBOT_BODY_HEIGHT,
                                     collisionFramePosition=[0, 0, C.ROBOT_BODY_HEIGHT / 2],
                                     physicsClientId=self.cid)
        vis = p.createVisualShape(p.GEOM_CYLINDER, radius=C.ROBOT_RADIUS, length=C.ROBOT_BODY_HEIGHT,
                                  rgbaColor=[0.2, 0.2, 0.25, 1], visualFramePosition=[0, 0, C.ROBOT_BODY_HEIGHT / 2],
                                  physicsClientId=self.cid)
        self.robot = p.createMultiBody(0, col, vis, basePosition=[r["x"], r["y"], 0],
                                       baseOrientation=p.getQuaternionFromEuler([0, 0, r["yaw"]]),
                                       physicsClientId=self.cid)

    # -------------------------------------------------------------- robot
    def set_robot_pose(self, x, y, yaw):
        p.resetBasePositionAndOrientation(self.robot, [x, y, 0], p.getQuaternionFromEuler([0, 0, yaw]),
                                          physicsClientId=self.cid)

    def contacts(self, margin=0.0):
        """Scene object ids the robot touches (simulator contact query). Floor ignored."""
        hits = []
        for bid, oid in self.body_to_obj.items():
            if p.getClosestPoints(self.robot, bid, margin, physicsClientId=self.cid):
                hits.append(oid)
        return hits

    # ------------------------------------------------------------- camera
    def _setup_camera(self):
        self.proj = p.computeProjectionMatrixFOV(fov=C.VFOV_DEG, aspect=C.IMG_W / C.IMG_H,
                                                 nearVal=0.05, farVal=30.0)
        L = self.scene["lighting"]
        k = math.sqrt(L["sun_intensity"] / 2500.0)          # brightness factor vs nominal
        tint = kelvin_to_rgb(L["sun_color_temp"])
        self.light_color = [min(1.0, c * k) for c in tint]
        el, az = math.radians(L["sun_elevation_deg"]), math.radians(L["sun_azimuth_deg"])
        self.light_dir = [math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)]
        self.ambient = float(np.clip(0.45 * math.sqrt(L["dome_intensity"] / 800.0), 0.1, 0.8))

    def camera_pose(self, x, y, yaw):
        """Camera position and unit optical axis (world frame); pitch is the hidden stress offset."""
        eye = np.array([x + C.CAM_FORWARD * math.cos(yaw), y + C.CAM_FORWARD * math.sin(yaw), C.CAM_HEIGHT])
        fwd = np.array([math.cos(self.cam_pitch) * math.cos(yaw), math.cos(self.cam_pitch) * math.sin(yaw),
                        -math.sin(self.cam_pitch)])
        return eye, fwd

    def render(self, x, y, yaw):
        """Returns rgb (HxWx3 uint8) and seg (HxW int: pybullet body id, -1 = background)."""
        eye, fwd = self.camera_pose(x, y, yaw)
        up = np.array([0.0, 0.0, 1.0]) - fwd * fwd[2]
        view = p.computeViewMatrix(eye.tolist(), (eye + fwd).tolist(), (up / np.linalg.norm(up)).tolist())
        w, h, rgba, _depth, seg = p.getCameraImage(
            C.IMG_W, C.IMG_H, view, self.proj,
            lightDirection=self.light_dir, lightColor=self.light_color,
            lightAmbientCoeff=self.ambient, lightDiffuseCoeff=0.6, lightSpecularCoeff=0.05,
            shadow=0, renderer=p.ER_TINY_RENDERER, physicsClientId=self.cid)
        rgb = np.asarray(rgba, dtype=np.uint8).reshape(h, w, 4)[:, :, :3]
        seg = np.asarray(seg, dtype=np.int32).reshape(h, w)
        seg = np.where(seg >= 0, seg & ((1 << 24) - 1), -1)   # strip link index bits
        return np.ascontiguousarray(rgb), seg

    # -------------------------------------------------------------- lidar
    def _setup_lidar(self):
        self.lidar_angle_min = -math.pi
        self.lidar_angle_inc = 2 * math.pi / C.LIDAR_BEAMS
        self.lidar_angles = self.lidar_angle_min + self.lidar_angle_inc * np.arange(C.LIDAR_BEAMS)
        self.lidar_rng = np.random.default_rng(self.scene["seed"] + 2000)

    def scan(self, x, y, yaw):
        """360 deg scan, beam 0 = straight back, CCW. inf = no return.
        Rays start just outside the robot body so they never hit the robot itself."""
        th = yaw + self.lidar_angles
        c, s = np.cos(th), np.sin(th)
        r0 = C.ROBOT_RADIUS + 0.01
        starts = np.stack([x + r0 * c, y + r0 * s, np.full_like(c, C.LIDAR_HEIGHT)], 1)
        ends = np.stack([x + C.LIDAR_RANGE * c, y + C.LIDAR_RANGE * s, np.full_like(c, C.LIDAR_HEIGHT)], 1)
        res = p.rayTestBatch(starts.tolist(), ends.tolist(), physicsClientId=self.cid)
        frac = np.array([r[2] if r[0] >= 0 else np.inf for r in res], dtype=np.float32)
        d = r0 + frac * (C.LIDAR_RANGE - r0)
        d = d + self.lidar_rng.normal(0.0, C.LIDAR_NOISE, d.shape).astype(np.float32)
        d[~np.isfinite(frac) | (d > C.LIDAR_RANGE)] = np.inf
        return d.astype(np.float32)

    def close(self):
        p.disconnect(self.cid)
