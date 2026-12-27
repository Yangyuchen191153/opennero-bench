"""Sample a tidy layout from a seed and report how much of it the head camera sees.

A layout is two tasks: one object into a cabinet drawer and the mug onto the cup rack. The
cabinet and the rack are sampled on opposite sides of the table from the positions
probe_fixture_reach.py found reachable, and every object stands at one of the offsets
in front of its fixture that the probe covered. Object positions, yaws and drawer layers
vary with the seed; every candidate is linted by layout_cfg before it is written, every
object has to stay inside the head camera frame, and the hand's collision boxes are
checked against the other objects and the open drawer along the whole pick.
"""
import argparse
import functools
import json
import math
import random
from pathlib import Path

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from layout_cfg import (ASSETS, CAB_FEET, CABINET_HALF_WIDTH, CLEAR_DY, FACE_DX, HAND_DROP,
                        HANDLE_CLEAR_LIFT, HANDLE_DX, HANDLE_TIP_DX, HAND_BACK, HAND_FRONT,
                        HAND_HALF_WIDTH, LIFT_Z, MUGS, OBJECT_RADIUS, PANEL_DX, PEG_DX,
                        PULL_NOMINAL, PUSH_PANEL_DX, PUSH_STANDOFF_DX, STEM_DX, TABLE_Z,
                        handle_z, load_layout)
from scene_selection import default_scene

PROJECT = Path(__file__).resolve().parents[1]
# The episodes are captured with the measured hand-eye head camera, so the layout keeps
# every object inside that camera's frame rather than the simulation's default one.
HEAD_SCENE = PROJECT / 'scenes' / 'opennero_capture_measured_20261217_candidate.usda'
PROFILE = PROJECT / 'config' / 'camera_capture_profiles_measured_20261217.json'
PICK_GRID = PROJECT / 'assets' / 'grids' / 'pick_reach.json'
FIXTURE_GRID = PROJECT / 'assets' / 'grids' / 'fixture_reach.json'
FIXED_FIXTURE_GRID = PROJECT / 'assets' / 'grids' / 'fixture_reach_fixed_rackvar.json'
# A handed-over object spawns on the far side of the centre line from its fixture: the arm
# on its side carries it to a spot in the middle, and the arm on the fixture's side picks
# it up there. The spots come from the yawed picks probed over the band around the centre
# line, with the same grasp the object is picked with anywhere else.
HANDOVER_GRID = PROJECT / 'assets' / 'grids' / 'pick_reach_handover.json'
HANDOVER_CHANCE = 0.35
HANDOVER_SPAWN_Y = (0.12, 0.40)   # |y| of a handed-over object on the giver's side
HANDOVER_SPAWN_CLEAR = 0.15       # |y| it keeps from the strip another object spawns in
# How far the giver may turn an object away from the heading the receiver picks it at. The
# mug's handle reaches past the fingertips of a level grasp beyond that.
HANDOVER_MAX_TURN = 45.0
# Spots (x, y, heading set down at, yaw picked up at) that were run and did not work: the
# mug handed over at (0.26, -0.02) at heading 15 and taken again at -30 never seats on the
# rack.
HANDOVER_REJECTED = {(0.26, -0.02, 15.0, -30.0)}
DRAWER_ASSETS = ("earbuds_case", "lipstick", "medicine_bottle_amber")
# The second batch of drawer props (scripts/build_table_props_v2.py). They are opt-in:
# --new-props adds them to the pool and reads the pick-reach grid that covers them.
NEW_PROPS = ("computer_mouse", "stapler", "tape_roll", "battery_box")
PICK_GRID_V2 = PROJECT / 'assets' / 'grids' / 'pick_reach_v2.json'
LAYERS = ("top", "mid", "bottom")
# The real table: the cabinet stays on the right and the cup rack on the left, and every
# drawer takes one kind of object (yellow lipstick, blue earbuds case, red medicine bottle).
FIXED = False
FIXED_STORAGE = {"cabinet": {"xy": [0.62, -0.14], "yaw_deg": 180.0, "feet_m": CAB_FEET},
                 "rack": {"xy": [0.50, 0.20], "yaw_deg": 0.0}}
DRAWER_LAYER = {"lipstick": "mid", "earbuds_case": "bottom", "medicine_bottle_amber": "top",
                "computer_mouse": "bottom", "stapler": "top", "tape_roll": "mid",
                "battery_box": "bottom",
                # third batch (scripts/build_table_props_v3.py); the two long ones stay out
                # of the mid drawer, whose tray plate is only 95 x 62 mm
                "stapler_blue": "bottom", "eraser_2b": "bottom", "mouse_black": "bottom",
                "lip_balm": "bottom"}
# A fixed layout pairs every object with its own drawer. The default pool has exactly one
# asset per drawer; a larger pool (--new-props / --drawer-assets) draws the drawers first and
# then an asset that fits each of them, so a drawer never takes two objects.
PAIR_BY_LAYER = False
# half extents (x, y) and height of every asset as it stands on the table
SIZE = {"cap_red": (0.0155, 0.0155, 0.015), "cap_green": (0.0155, 0.0155, 0.015),
        "mug_blue": (0.042, 0.042, 0.088), "mug_cream": (0.042, 0.042, 0.088),
        "mug_pink": (0.042, 0.042, 0.088), "earbuds_case": (0.030, 0.0225, 0.022),
        "lipstick": (0.036, 0.010, 0.020), "medicine_bottle_amber": (0.018, 0.018, 0.052),
        "eraser": (0.0275, 0.011, 0.012),
        "computer_mouse": (0.0335, 0.0205, 0.030), "stapler": (0.034, 0.0145, 0.032),
        "tape_roll": (0.023, 0.023, 0.021), "battery_box": (0.029, 0.0175, 0.019),
        "stapler_blue": (0.050, 0.0225, 0.045), "eraser_2b": (0.021, 0.0115, 0.012),
        "mouse_black": (0.045, 0.030, 0.035), "lip_balm": (0.0385, 0.011, 0.021)}
# Spawn strip in front of the fixtures: reachable by one arm, clear of the fixtures. The
# upper end lets a mug stand in front of the hand an episode starts in.
REGION = (0.24, 0.37, -0.55, 0.55)
# Fixture ranges inside the probed grid. The cabinet sits on the right and the rack on the
# left by default and the two swap on some seeds; the far-out cabinets are the extreme
# cases worth keeping.
CABINET_X = (0.54, 0.66)
CABINET_Y = (0.10, 0.34)
CABINET_FAR_Y = (0.38, 0.42)
RACK_X = (0.50, 0.56)
RACK_Y = (0.12, 0.40)
SWAP_CHANCE = 0.3
FAR_CHANCE = 0.2
VIEW_MARGIN_PX = 6
OPEN_W = 0.10            # gripper opening while the hand approaches and descends
CLEARANCE = 0.01         # margin kept around every hand box
DRAWER_HALF_WIDTH = 0.126  # half the width of a drawer's front panel
RACK_HALF = (0.09, 0.045)  # half extents of the cup rack's base plate
MUG_HANDLE = 0.030         # a mug's handle reaches this far past its body, along +x
# World axes of the hand's (forward, separation, up) frame for the three wrist orientations
# the tidy flow uses: the level wrist, the 45 deg down wrist of the tilt grasp and the
# rolled wrist that seats the mug. R0, the hand's home orientation, is 15 deg up.
WRIST = {
    "level": np.eye(3),
    "tilt": np.array([[0.706, 0.0, 0.708], [0.0, 1.0, 0.0], [-0.708, 0.0, 0.706]]),
    "rolled": np.array([[0.966, 0.0, -0.258], [0.0, -1.0, 0.0], [-0.258, 0.0, -0.966]]),
}
FINGER_SLICE = 0.008     # the fingers are cut into slices this long along the forward axis


def head_camera():
    """World transform of the capture head camera and its delivered intrinsics."""
    stage = Usd.Stage.Open(str(HEAD_SCENE))
    prim = next(p for p in stage.Traverse() if p.GetName() == 'preview_head_UNVERIFIED')
    if prim is None:
        raise RuntimeError('head camera missing from the simulation scene')
    intrinsics = json.loads(PROFILE.read_text())['cameras']['head']['delivered_intrinsics']
    return UsdGeom.XformCache().GetLocalToWorldTransform(prim).GetInverse(), intrinsics


def footprint(asset, yaw_deg):
    hx, hy, top = SIZE[asset]
    c, s = abs(math.cos(math.radians(yaw_deg))), abs(math.sin(math.radians(yaw_deg)))
    return hx * c + hy * s, hx * s + hy * c, top


def project(inverse, intrinsics, point):
    """Pixel of a world point in the delivered head image."""
    p = inverse.Transform(Gf.Vec3d(*point))
    return (intrinsics['cx'] + intrinsics['fx'] * p[0] / (-p[2]),
            intrinsics['cy'] - intrinsics['fy'] * p[1] / (-p[2]))


def view_box(inverse, intrinsics, x, y, hx, hy, top):
    """Pixel bounds of an object standing at (x, y) in the delivered head image."""
    corners = [project(inverse, intrinsics, (x + sx * hx, y + sy * hy, TABLE_Z + z))
               for sx in (-1, 1) for sy in (-1, 1) for z in (0.0, top)]
    us, ws = zip(*corners)
    return min(us), max(us), min(ws), max(ws)


def inside_view(inverse, intrinsics, box):
    u0, u1, w0, w1 = view_box(inverse, intrinsics, *box)
    return (VIEW_MARGIN_PX <= u0 and u1 <= intrinsics['width'] - 1 - VIEW_MARGIN_PX
            and VIEW_MARGIN_PX <= w0 and w1 <= intrinsics['height'] - 1 - VIEW_MARGIN_PX)


def report(layout, inverse, intrinsics):
    feet = layout['storage']['cabinet'].get('feet_m', CAB_FEET)
    for key, hx, hy, top in (("cabinet", 0.0, CABINET_HALF_WIDTH, 0.30 + feet), ("rack", 0.09, 0.045, 0.10)):
        if key not in layout['storage']:
            continue
        fx, fy = layout['storage'][key]['xy']
        box = (fx - FACE_DX if key == "cabinet" else fx, fy, hx, hy, top)
        u0, u1, w0, w1 = view_box(inverse, intrinsics, *box)
        print(f"  {key:22s} xy=({fx:+.3f},{fy:+.3f}) front u=[{u0:5.0f},{u1:5.0f}] w=[{w0:4.0f},{w1:4.0f}] "
              f"{'inside' if inside_view(inverse, intrinsics, box) else 'CUT'}")
    for obj in layout['objects']:
        hx, hy, top = footprint(obj['asset'], obj.get('yaw_deg', 0.0))
        u0, u1, w0, w1 = view_box(inverse, intrinsics, obj['xy'][0], obj['xy'][1], hx, hy, top)
        line = (f"  {obj['asset']:22s} xy=({obj['xy'][0]:+.3f},{obj['xy'][1]:+.3f}) "
                f"yaw={obj.get('yaw_deg', 0.0):+6.1f} u=[{u0:5.0f},{u1:5.0f}] w=[{w0:4.0f},{w1:4.0f}] "
                f"{'inside' if inside_view(inverse, intrinsics, (obj['xy'][0], obj['xy'][1], hx, hy, top)) else 'CUT'}"
                f" -> {obj['target']} {obj.get('layer', '')}")
        if obj['target'] == 'cabinet':
            cx, cy = layout['storage']['cabinet']['xy']
            u, w = project(inverse, intrinsics, (cx - HANDLE_DX, cy, TABLE_Z + handle_z(layout['storage'], obj['layer'])))
            line += f" handle=({u:4.0f},{w:4.0f})"
        print(line)


def shape_points(prim, cache):
    """World-space points of a collider, scale applied exactly once."""
    w = np.asarray(cache.GetLocalToWorldTransform(prim)).T
    scale = np.linalg.norm(w[:3, :3], axis=0)
    rigid = w.copy()
    rigid[:3, :3] /= scale
    if prim.IsA(UsdGeom.Mesh):
        local = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), float)
    elif prim.IsA(UsdGeom.Cube):
        s = float(UsdGeom.Cube(prim).GetSizeAttr().Get()) / 2
        local = np.array([[sx * s, sy * s, sz * s] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    elif prim.IsA(UsdGeom.Cylinder):
        g = UsdGeom.Cylinder(prim)
        r, h = float(g.GetRadiusAttr().Get()), float(g.GetHeightAttr().Get()) / 2
        local = np.array([[sx * r, sy * r, sz * h] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    else:
        return None
    return (local * scale) @ rigid[:3, :3].T + w[:3, 3]


_CAPTURE = {}


def hand_points():
    """Collider points of both hands in the hand frame (fwd, sep, up) about the gripper
    centre, with the gripper open. The scene's default pose is the real robot's capture
    pose, so the world frame and centre of each hand are kept for the spawn check."""
    stage = Usd.Stage.Open(str(default_scene()))
    cache = UsdGeom.XformCache()
    bounds = UsdGeom.BBoxCache(0, ["default", "render", "proxy", "guide"])
    hands = {}
    for side in ("left", "right"):
        flange = next(p for p in stage.Traverse() if p.GetName() == f"{side}_gripper_flange")
        mids = []
        for n in (1, 2):
            r = bounds.ComputeWorldBound(
                next(p for p in stage.Traverse() if p.GetName() == f"{side}_gripper_link{n}")).ComputeAlignedRange()
            mids.append(0.5 * (np.array(r.GetMin()) + np.array(r.GetMax())))
        centre = np.mean(mids, axis=0)
        sep = mids[1] - mids[0]
        sep /= np.linalg.norm(sep)
        fwd = centre - np.array(cache.GetLocalToWorldTransform(flange)).T[:3, 3]
        fwd -= sep * (fwd @ sep)
        fwd /= np.linalg.norm(fwd)
        frame = np.stack([fwd, sep, np.cross(fwd, sep)])
        _CAPTURE[side] = (centre, frame)
        hands[side] = [(p.GetName(), (pts - centre) @ frame.T)
                       for p in Usd.PrimRange(flange) if p.HasAPI(UsdPhysics.CollisionAPI)
                       for pts in [shape_points(p, cache)] if pts is not None]
    return hands


_HANDS = None


@functools.lru_cache(maxsize=None)
def hand_parts(side, wrist, yaw_deg, opening):
    """World-axis boxes (name, x0, x1, y0, y1, z0, z1) of one hand's colliders about the
    gripper centre, for a gripper width `opening` (None is the span swept while closing).

    The fingers are cut into slices along the hand's forward axis: their taper is what
    decides whether a fingertip clears a neighbour or the open drawer.
    """
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    M = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ WRIST[wrist]
    return hand_boxes_in(side, M, opening)


def hand_boxes_in(side, M, opening):
    """The same boxes for a hand whose (forward, separation, up) axes are the rows of `M`."""
    global _HANDS
    if _HANDS is None:
        _HANDS = hand_points()
    fingers = [(h, 1.0 if h[:, 1].mean() > 0 else -1.0)
               for name, h in _HANDS[side] if "gripper_link" in name]
    inner = min(np.abs(h[:, 1]).min() for h, _ in fingers)
    parts = []
    for name, h in _HANDS[side]:
        if "gripper_link" not in name:
            w = h @ M.T
            parts.append((name, w[:, 0].min(), w[:, 0].max(), w[:, 1].min(), w[:, 1].max(),
                          w[:, 2].min(), w[:, 2].max()))
    for f0 in np.arange(-0.05, 0.05, FINGER_SLICE):
        slab = []
        for h, sign in fingers:
            m = (h[:, 0] >= f0) & (h[:, 0] < f0 + FINGER_SLICE)
            if not m.any():
                continue
            pts = h[m].copy()
            if opening is not None:
                pts[:, 1] += sign * (opening / 2 - inner)
            slab.append(pts @ M.T)
        if not slab:
            continue
        for w in (slab if opening is not None else [np.concatenate(slab)]):
            parts.append(("finger", w[:, 0].min(), w[:, 0].max(), w[:, 1].min(), w[:, 1].max(),
                          w[:, 2].min(), w[:, 2].max()))
    return tuple(parts)


def hand_boxes(centre, parts):
    """The hand's boxes moved to the gripper centre `centre`."""
    return [(centre[0] + x0, centre[0] + x1, centre[1] + y0, centre[1] + y1,
             centre[2] + z0, centre[2] + z1) for _, x0, x1, y0, y1, z0, z1 in parts]


@functools.lru_cache(maxsize=None)
def capture_boxes():
    """World boxes of both hands, gripper open, in the capture pose an episode starts in."""
    global _HANDS
    if _HANDS is None:
        _HANDS = hand_points()
    return {side: hand_boxes(_CAPTURE[side][0], hand_boxes_in(side, _CAPTURE[side][1], OPEN_W))
            for side in ("left", "right")}


def overlaps(a, b, margin=0.0):
    return all(a[i] - margin < b[i + 1] and b[i] - margin < a[i + 1] for i in (0, 2, 4))


def cabinet_boxes(storage, layer=None, pull=0.0):
    """The cabinet with its drawers closed, plus the drawer of `layer` pulled out by `pull`."""
    cx, cy = storage["cabinet"]["xy"]
    feet = storage["cabinet"].get("feet_m", CAB_FEET)
    boxes = [(cx - FACE_DX, cx + 0.11, cy - CABINET_HALF_WIDTH, cy + CABINET_HALF_WIDTH,
              TABLE_Z, TABLE_Z + 0.30 + feet)]
    for name in LAYERS:
        slot = TABLE_Z + handle_z(storage, name)
        boxes.append((cx - HANDLE_TIP_DX, cx - HANDLE_TIP_DX + 0.024, cy - 0.012, cy + 0.012,
                      slot - 0.012, slot + 0.012))
    if layer is not None:
        front = cx - PANEL_DX - 0.014 - pull
        slot = TABLE_Z + handle_z(storage, layer)
        z0, z1 = slot - 0.040, slot + 0.040
        boxes.append((front, front + 0.014, cy - 0.126, cy + 0.126, z0, z1))
        boxes.append((front + 0.014, cx - FACE_DX, cy - 0.126, cy + 0.126, z0, z1))
        boxes.append((front - 0.024, front, cy - 0.012, cy + 0.012, z0 + 0.028, z1 - 0.028))
    return boxes


def pick_path(x, y, asset, target, yaw_deg=0.0):
    """(gripper centre, gripper width) along one pick, from standby to the top of the lift."""
    a = ASSETS[asset]
    d = a.get("grasp_dx", 0.015)
    fx, fy = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    gz = TABLE_Z + a["grasp_z"]
    top = TABLE_Z + LIFT_Z[{"cabinet": "drawer", "bin": "trash", "rack": "mugrack"}[target]]
    path = [((x - 0.12 * fx, y - 0.12 * fy, gz + 0.10), OPEN_W),
            ((x - d * fx, y - d * fy, gz + 0.10), OPEN_W), ((x - d * fx, y - d * fy, gz), None)]
    for k in range(1, 9):
        f = k / 8
        path.append(((x - d * (1 - f) * fx, y - d * (1 - f) * fy, gz + (top - gz) * f), a["close_w"]))
    return path


def pick_clear(obj, others, storage):
    """True when the hand and the object it carries stay clear of everything on the way
    from standby to the fixture: the other objects, the cabinet and its open drawer."""
    x, y = obj["xy"]
    a = ASSETS[obj["asset"]]
    target, layer = obj["target"], obj.get("layer", "top")
    side = "left" if y > 0 else "right"
    yaw = obj.get("yaw_deg", 0.0)
    wrist = "tilt" if a.get("grasp") == "tilt" else "level"
    hx, hy, top = obj["box"][2:]
    d = a.get("grasp_dx", 0.015)
    fx, fy = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    boxes = [(o["box"][0] - o["box"][2], o["box"][0] + o["box"][2], o["box"][1] - o["box"][3],
              o["box"][1] + o["box"][3], TABLE_Z, TABLE_Z + o["box"][4]) for o in others]
    boxes += cabinet_boxes(storage, layer if target == "cabinet" else None, PULL_NOMINAL + 0.005)
    path = pick_path(x, y, obj["asset"], target, yaw)
    for centre, opening in path:
        for hb in hand_boxes(centre, hand_parts(side, wrist, yaw, opening)):
            if any(overlaps(hb, b, CLEARANCE) for b in boxes):
                return False
        if opening is not None and opening != OPEN_W:
            held = (centre[0] + d * fx - hx, centre[0] + d * fx + hx,
                    centre[1] + d * fy - hy, centre[1] + d * fy + hy,
                    centre[2] - a["grasp_z"], centre[2] - a["grasp_z"] + top)
            if any(overlaps(held, b, CLEARANCE) for b in boxes):
                return False
    if target == "bin":
        bx, by = storage["bin"]["xy"]
        start, end = path[-1][0], (bx, by, TABLE_Z + 0.34)
    elif target == "rack":
        rx, ry = storage["rack"]["xy"]
        start, end = (x, y, TABLE_Z + LIFT_Z["mugrack"]), (rx - PEG_DX - 0.015, ry, TABLE_Z + 0.193)
        wrist = "rolled"
    else:
        return True
    closed = cabinet_boxes(storage)
    carried = hand_parts(side, wrist, yaw, a["close_w"])
    for k in range(9):
        centre = tuple(s + (e - s) * k / 8 for s, e in zip(start, end))
        if any(overlaps(hb, b, CLEARANCE) for hb in hand_boxes(centre, carried) for b in closed):
            return False
    return True


def under_open_drawer(box, storage, layer):
    """True when an object stands where the drawer of `layer` comes out over it."""
    cx, cy = storage["cabinet"]["xy"]
    front = cx - PANEL_DX - 0.014 - PULL_NOMINAL
    x, y, hx, hy, top = box
    return (x + hx > front - 0.024 - CLEARANCE
            and abs(y - cy) - hy < DRAWER_HALF_WIDTH + CLEARANCE
            and TABLE_Z + top > TABLE_Z + handle_z(storage, layer) - 0.040 - CLEARANCE)


def inside_rack(box, storage, handle=0.0):
    """True when an object standing in `box` would touch the cup rack's base plate."""
    rx, ry = storage["rack"]["xy"]
    x, y, hx, hy, _top = box
    return (x + hx + handle + CLEARANCE > rx - RACK_HALF[0]
            and x - hx - CLEARANCE < rx + RACK_HALF[0]
            and y + hy + CLEARANCE > ry - RACK_HALF[1]
            and y - hy - CLEARANCE < ry + RACK_HALF[1])


def compatible(obj, placed, storage):
    """The new object and everything already placed leave each other's picks clear."""
    for other in placed:
        if not pick_clear(obj, [other], storage) or not pick_clear(other, [obj], storage):
            return False
        for drawer, standing in ((obj, other), (other, obj)):
            if drawer["target"] == "cabinet" and under_open_drawer(
                    standing["box"], storage, drawer.get("layer", "top")):
                return False
    return True


@functools.lru_cache(maxsize=None)
def pick_grid():
    """Nominal-pick feasibility probed through the real IK preflight (probe_pick_reach.py)."""
    return json.loads(PICK_GRID.read_text()) if PICK_GRID.exists() else None


def grasp_key(asset):
    a = ASSETS[asset]
    return f"{2 if a.get('grasp') == 'tilt' else 0}:{a['grasp_z']}:{a.get('grasp_dx', 0.015)}"


def probed_yaws(asset):
    """The headings the pick of `asset` was probed at, or None when the grid is absent."""
    grid = pick_grid()
    rows = grid.get("yaw_classes", {}).get(grasp_key(asset)) if grid else None
    return rows["yaw"] if rows else None


def pick_ok(asset, x, y, yaw_deg=0.0):
    """The standby -> hover -> grasp sequence of this pick stays on one IK branch.

    The batched reachability query in choose_arm solves from other seeds and reports poses
    the pick never gets to, so the positions are taken from the probed grid instead. The
    grid was probed with the right arm; the left arm mirrors it in y, and a yawed pick in
    yaw as well.
    """
    grid = pick_grid()
    if grid is None:
        return True
    key = grasp_key(asset)
    if yaw_deg:
        rows = grid.get("yaw_classes", {}).get(key)
        if rows is None:
            return True
        ix = int(np.argmin(np.abs(np.asarray(rows["x"]) - x)))
        iy = int(np.argmin(np.abs(np.asarray(rows["y"]) - (y if y < 0 else -y))))
        iw = int(np.argmin(np.abs(np.asarray(rows["yaw"]) - (yaw_deg if y < 0 else -yaw_deg))))
        return bool(rows["rows"][iw][ix][iy])
    rows = grid['classes'].get(key)
    if rows is None:
        return True
    ix = int(np.argmin(np.abs(np.asarray(grid['x']) - x)))
    iy = int(np.argmin(np.abs(np.asarray(grid['y']) - (y if y < 0 else -y))))
    return bool(rows[ix][iy])


@functools.lru_cache(maxsize=None)
def handover_grid(side):
    """Yawed picks probed over the band around the centre line, per grasp class and arm.

    The arms are not mirror images of each other near the centre line, so the left arm was
    probed on its own instead of mirroring the right one.
    """
    if not HANDOVER_GRID.exists():
        return None
    rows = json.loads(HANDOVER_GRID.read_text()).get(
        "yaw_classes_left" if side == "left" else "yaw_classes", {})
    return rows or None


def handover_yaws(asset, x, y, side):
    """Headings at which `side` can pick `asset` at (x, y), nearest the nominal one first."""
    grid = handover_grid(side)
    if grid is None or grasp_key(asset) not in grid:
        return None
    rows = grid[grasp_key(asset)]
    ix = int(np.argmin(np.abs(np.asarray(rows["x"]) - x)))
    iy = int(np.argmin(np.abs(np.asarray(rows["y"]) - y)))
    return sorted((rows["yaw"][iw] for iw in range(len(rows["yaw"]))
                   if rows["rows"][iw][ix][iy]), key=abs)


def spot_clear(xy, asset, target, layer, yaw, storage, placed, pick_yaw=None):
    """An object set down at `xy` stays out of the way of everything the layout does.

    It stands there while the arm on the fixture's side opens the drawer and picks it up,
    so it may not be under the open drawer or in the path of the hand on the handle, and
    neither its own pick nor the pick of any object still waiting may run into it. `yaw` is
    the heading it is set down at and `pick_yaw` the heading the receiver picks it at.
    """
    x, y = xy
    hx, hy, top = footprint(asset, yaw)
    box = (x, y, hx, hy, top)
    spot = {"xy": [x, y], "asset": asset, "target": target, "layer": layer,
            "yaw_deg": yaw if pick_yaw is None else pick_yaw, "box": box}
    for other in placed:
        if math.hypot(x - other["xy"][0], y - other["xy"][1]) < 2 * OBJECT_RADIUS + 0.02:
            return False
        if not pick_clear(other, [spot], storage):
            return False
    if not pick_clear(spot, placed, storage):
        return False
    cx, cy = storage["cabinet"]["xy"]
    grip_x = cx - HANDLE_DX + STEM_DX - 0.04      # gripper centre on the closed handle
    push_wait_x = cx - PUSH_PANEL_DX - PULL_NOMINAL - 0.03 - PUSH_STANDOFF_DX
    for other in placed + [spot]:
        if other["target"] != "cabinet":
            continue
        if under_open_drawer(box, storage, other.get("layer", "top")):
            return False
        underside = handle_z(storage, other.get("layer", "top")) - HAND_DROP
        if top > underside and (abs(y - cy) < HAND_HALF_WIDTH + OBJECT_RADIUS
                                and min(grip_x - PULL_NOMINAL, push_wait_x) - HAND_BACK < x < grip_x + HAND_FRONT):
            return False
        if top > underside + HANDLE_CLEAR_LIFT and (
                abs(y - cy) < CLEAR_DY + HAND_HALF_WIDTH + OBJECT_RADIUS
                and x < grip_x - PULL_NOMINAL + HAND_FRONT):
            return False
    return True


def handover_spot(rng, obj, storage, placed):
    """(xy, entry) of the spot where `obj` changes hands, or None when the band has none.

    A standing object is set down with the heading the giver picked it with, and the
    receiver takes it at whichever of its feasible headings is nearest the nominal one.
    Where the giver cannot work at the nominal heading, it turns the object to the heading
    nearest to one the receiver can pick it at. A lying body keeps its long axis along the
    hand's approach, so it is laid down at a heading both arms can work with.
    """
    asset, target, layer = obj["asset"], obj["target"], obj.get("layer", "top")
    side_recv = "left" if storage[target]["xy"][1] > 0 else "right"
    side_give = "right" if side_recv == "left" else "left"
    lying = bool(ASSETS[asset].get("axis"))
    grid = handover_grid(side_give)
    if grid is None or handover_grid(side_recv) is None or grasp_key(asset) not in grid:
        return None
    options = []
    for x in grid[grasp_key(asset)]["x"]:
        for y in grid[grasp_key(asset)]["y"]:
            recv = handover_yaws(asset, x, y, side_recv)
            give = handover_yaws(asset, x, y, side_give)
            if not recv or not give:
                continue
            if lying:
                common = [v for v in recv if v in give]
                if not common:
                    continue
                entry, yaw, pick = {"heading": common[0]}, common[0], common[0]
            elif 0.0 in give:
                # The receiver's headings the giver's set-down leaves within reach of its
                # fingers: a mug's handle swings into them beyond that.
                recv = [r for r in recv if abs(r) <= HANDOVER_MAX_TURN]
                if not recv:
                    continue
                entry, yaw, pick = {"yaws": recv}, 0.0, recv[0]
            else:
                turn, heading, pick = min((abs(g - r), g, r) for g in give for r in recv)
                if turn > HANDOVER_MAX_TURN:
                    continue
                entry, yaw = {"heading": heading, "yaws": [pick]}, heading
            if asset in MUGS and (x, y, yaw, pick) in HANDOVER_REJECTED:
                continue
            if spot_clear((x, y), asset, target, layer, yaw, storage, placed, pick):
                options.append((abs(y), x, y, entry))
    if not options:
        return None
    # The band is narrow, so the spots nearest the centre line are the handovers that
    # read as one; a few of them are kept so that layouts do not all share one spot.
    options.sort(key=lambda o: (o[0], o[1], o[2]))
    _, x, y, entry = options[rng.randrange(min(len(options), 6))]
    return [x, y], {"xy": [x, y], **entry}


@functools.lru_cache(maxsize=None)
def fixture_grid():
    """Reach of every flow target per fixture position and object offset, as probed by
    probe_fixture_reach.py with the right arm on the right side of the table."""
    if not FIXTURE_GRID.exists():
        raise RuntimeError(f'{FIXTURE_GRID} is missing; run probe_fixture_reach.py first')
    grid = json.loads(FIXTURE_GRID.read_text())
    return {
        "cabinet": {(r["layer"], r["x"], r["y"], r["offset"]): r["missing"] for r in grid["cabinet"]["rows"]},
        "rack": {(r["x"], r["y"], r["offset"]): r["missing"] for r in grid["rack"]["rows"]},
        "cabinet_x": grid["cabinet"]["x"], "cabinet_y": grid["cabinet"]["y"],
        "rack_x": grid["rack"]["x"], "rack_y": grid["rack"]["y"]}


def within(values, lo, hi):
    return [v for v in values if lo - 1e-9 <= v <= hi + 1e-9]


def sample_storage(rng):
    """The cabinet and the cup rack somewhere inside the probed reach, on opposite sides
    of the table; the cabinet sits on the right by default and the two swap on some seeds."""
    grid = fixture_grid()
    lo, hi = CABINET_FAR_Y if rng.random() < FAR_CHANCE else CABINET_Y
    cx = rng.choice(within(grid["cabinet_x"], *CABINET_X))
    cy = rng.choice(within(grid["cabinet_y"], lo, hi))
    rx = rng.choice(within(grid["rack_x"], *RACK_X))
    ry = rng.choice(within(grid["rack_y"], *RACK_Y))
    sgn = -1.0 if rng.random() < SWAP_CHANCE else 1.0     # +1: the cabinet on the right
    return {"cabinet": {"xy": [cx, round(-sgn * cy, 3)], "yaw_deg": 180.0, "feet_m": CAB_FEET},
            "rack": {"xy": [rx, round(sgn * ry, 3)], "yaw_deg": 0.0}}


def fixed_storage(rng):
    """The real table: the cabinet stays where it is and the cup rack moves inside the
    band of poses probed around its own place."""
    poses = sorted({(x, y) for (x, y, _), missing in fixture_grid()["rack"].items() if not missing})
    x, y = rng.choice(poses)
    return {"cabinet": dict(FIXED_STORAGE["cabinet"]),
            "rack": {"xy": [x, y], "yaw_deg": 0.0}}


def cabinet_options(storage):
    """[(layer, offset)] of every drawer flow that reaches all of its targets here.

    A positive offset moves the object outwards, a negative one in towards the centre
    line.
    """
    cx, cy = storage["cabinet"]["xy"]
    return [(layer, off) for (layer, x, y, off), missing in fixture_grid()["cabinet"].items()
            if not missing and x == cx and y == abs(cy)]


def rack_offsets(storage):
    """Offsets of the mug in front of the rack that reach every target of its flow.

    A mug standing in the rack's own band leaves no room for its handle, so those offsets
    are left out.
    """
    rx, ry = storage["rack"]["xy"]
    half_y = SIZE["mug_blue"][1]
    return [off for (x, y, off), missing in fixture_grid()["rack"].items()
            if not missing and x == rx and y == abs(ry)
            and abs(object_y(storage, "rack", off) - ry) - half_y >= RACK_HALF[1] + CLEARANCE]


def object_y(storage, target, offset):
    """The y of an object standing `offset` outwards of its fixture."""
    fy = storage[target]["xy"][1]
    return round(math.copysign(abs(fy) + offset, fy), 3)


def fixed_pairs(seed, n_drawer):
    """(asset, layer) of a fixed layout: every object goes into a drawer of its own."""
    if not PAIR_BY_LAYER:
        return [(asset, DRAWER_LAYER[asset])
                for asset in random.Random(str(seed)).sample(DRAWER_ASSETS, n_drawer)]
    rng = random.Random(str(seed))
    layers = rng.sample(LAYERS, n_drawer)
    used = []
    for layer in layers:
        options = [a for a in DRAWER_ASSETS
                   if layer in ASSETS[a]["drawer_layers"] and a not in used]
        if not options:
            raise RuntimeError(f'no asset of {DRAWER_ASSETS} fits the {layer} drawer')
        used.append(rng.choice(options))
    return list(zip(used, layers))


def sample(seed, n_drawer, handover_chance=HANDOVER_CHANCE, mug=None, fixed=False):
    """Deterministic per seed: a seed that cannot be packed is retried on a derived stream.

    The drawer layers come from the seed itself, so a retry only moves the fixtures and
    the objects and the three drawers stay equally frequent across seeds. Which objects
    change hands and which mug colour is used come from streams of their own, so a layout
    without a handover is the one the generator produced before handovers existed. A fixed
    layout keeps the fixtures where the real table has them and pairs every object with
    its own drawer.
    """
    pairs = None
    if fixed:
        pairs = fixed_pairs(seed, n_drawer)
        layers = [layer for _, layer in pairs]
    else:
        layers = random.Random(str(seed)).sample(LAYERS, n_drawer)
    hand = random.Random(f'{seed}/handover')
    handover = {target: hand.random() < handover_chance for target in ("cabinet", "rack")}
    mug = mug or random.Random(f'{seed}/mug').choice(MUGS)
    if any(handover.values()) and (handover_grid("left") is None or handover_grid("right") is None):
        raise RuntimeError(f'seed {seed} hands an object over, but the central band was not '
                           f'probed for both arms: run probe_pick_reach.py for {HANDOVER_GRID.name}, '
                           f'or pass --handover 0')
    for attempt in range(40):
        layout = try_sample(random.Random(f'{seed}/{attempt}'), layers, handover, mug, pairs)
        if layout is not None:
            return layout
    raise RuntimeError(f'no valid layout for seed {seed}')


def try_sample(rng, layers, handover, mug, pairs=None):
    if FIXED:
        storage = fixed_storage(rng)
        options = {layer: [off for l, off in cabinet_options(storage) if l == layer] for layer in layers}
        offsets = rack_offsets(storage)
        if not all(options.values()) or not offsets:
            return None
    else:
        # The fixtures are sampled until every drawer of `layers` is reachable there.
        for _ in range(60):
            storage = sample_storage(rng)
            options = {layer: [off for l, off in cabinet_options(storage) if l == layer] for layer in layers}
            offsets = rack_offsets(storage)
            if all(options.values()) and offsets:
                break
        else:
            return None
    objects = [{"asset": mug, "target": "rack", "offset": rng.choice(offsets)}]
    for asset, layer in (pairs or zip(rng.sample(DRAWER_ASSETS, len(layers)), layers)):
        objects.append({"asset": asset, "target": "cabinet", "layer": layer,
                        "offset": rng.choice(options[layer])})
    rng.shuffle(objects)
    # The mug has the fewest spots to choose from, so it picks its handover spot first.
    objects.sort(key=lambda o: 0 if o['asset'] in MUGS and handover['rack'] else 1)
    placed, entries, reserved = [], [], []
    for obj in objects:
        asset = obj['asset']
        # A spot that cannot be found leaves the object where its own fixture put it.
        spot = handover_spot(rng, obj, storage, placed + reserved) if handover[obj['target']] else None
        own_spot = None
        if spot is not None:
            # The far side of the centre line, where the arm that gives it away works. That
            # is the side the other object spawns on, so keep out of its pick.
            avoid = [p['xy'][1] for p in placed] + [
                object_y(storage, o['target'], o['offset']) for o in objects
                if o is not obj and not handover[o['target']]]
            for _ in range(30):
                y = round(-math.copysign(rng.uniform(*HANDOVER_SPAWN_Y),
                                         storage[obj['target']]['xy'][1]), 3)
                if all(abs(y - other) > HANDOVER_SPAWN_CLEAR for other in avoid):
                    break
            sx, sy = spot[0]
            syaw = spot[1]['heading'] if 'heading' in spot[1] else spot[1]['yaws'][0]
            shx, shy, stop = footprint(asset, syaw)
            own_spot = {'asset': asset, 'target': obj['target'], 'layer': obj.get('layer', 'top'),
                        'xy': [sx, sy], 'yaw_deg': syaw, 'box': (sx, sy, shx, shy, stop)}
            reserved.append(own_spot)
            spots = [(obj['offset'], y)]
        else:
            # The drawn offset first, then the others the fixture allows: a spawn that
            # crowds the pick of another object, or that the camera cannot see, is passed
            # over instead of failing the whole layout.
            allowed = options[obj['layer']] if obj['target'] == 'cabinet' else offsets
            spots = [(off, object_y(storage, obj['target'], off))
                     for off in [obj['offset']] + [o for o in allowed if o != obj['offset']]]
        yaw = round(rng.uniform(-60.0, 60.0), 1) if ASSETS[asset].get('axis') else 0.0
        yaws = probed_yaws(asset)
        if yaw and yaws:
            # The approach follows the heading, so the standby pose swings with it; only
            # the probed headings are known to be reachable.
            yaw = min(yaws, key=lambda v: abs(v - yaw))
        hx, hy, top = footprint(asset, yaw)
        # An object is never at its spawn and at its handover spot at the same time.
        waiting = [r for r in reserved if r is not own_spot]
        for offset, y in spots:
            for _ in range(200):
                x = round(rng.uniform(REGION[0], REGION[1]), 3)
                if not pick_ok(asset, x, y, yaw):
                    continue
                candidate = dict(obj, xy=[x, y], yaw=yaw, box=(x, y, hx, hy, top))
                # The episode starts in the capture pose, with both hands over the table.
                if any(overlaps(hb, (x - hx, x + hx, y - hy, y + hy, TABLE_Z, TABLE_Z + top), CLEARANCE)
                       for boxes in capture_boxes().values() for hb in boxes):
                    continue
                if inside_rack((x, y, hx, hy, top), storage, MUG_HANDLE if asset in MUGS else 0.0):
                    continue
                if not compatible(candidate, placed + waiting, storage):
                    continue
                # An object placed before the cabinet's own can still end up under the drawer
                # that opens later, which no later object can be placed around.
                if any(under_open_drawer(candidate["box"], storage, layer) for layer in layers):
                    continue
                if not inside_view(*camera, (x, y, hx, hy, top)):
                    continue
                entry = {k: v for k, v in obj.items() if k != 'offset'}
                entry['xy'] = [x, y]
                if yaw:
                    entry['yaw_deg'] = yaw
                if asset in MUGS and spot is None:
                    entry['roll_xy'] = [x, y]
                try:
                    load_layout({'name': 'candidate', 'storage': storage, 'objects': entries + [entry]})
                except ValueError:
                    continue
                placed.append(candidate)
                entries.append(entry)
                if spot is not None:
                    entry['handover'] = spot[1]
                obj['offset'] = offset
                break
            else:
                continue
            break
        else:
            return None
    return {'name': None, 'storage': storage, 'objects': entries}


def dump(layout):
    storage = list(layout['storage'].items())
    objects = [json.dumps(obj) for obj in layout['objects']]
    lines = ['{', f'  "name": {json.dumps(layout["name"])},', '  "storage": {']
    lines += [f'    {json.dumps(k)}: {json.dumps(v)}{"," if i < len(storage) - 1 else ""}'
              for i, (k, v) in enumerate(storage)]
    lines += ['  },', '  "objects": [']
    lines += [f'    {o}{"," if i < len(objects) - 1 else ""}' for i, o in enumerate(objects)]
    return '\n'.join(lines + ['  ]', '}']) + '\n'


camera = head_camera()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int)
    parser.add_argument('--drawer', type=int, default=1, choices=(1, 2, 3),
                        help='number of objects that go into a drawer')
    parser.add_argument('--handover', type=float, default=HANDOVER_CHANCE,
                        help='chance that an object changes hands; 0 keeps the layouts '
                             'of the generator that had no handovers')
    parser.add_argument('--fixed', action='store_true',
                        help='keep the cabinet and the rack where the real table has them and '
                             'put every object into its own drawer')
    parser.add_argument('--new-props', action='store_true',
                        help='add the second batch of drawer props (computer mouse, stapler, '
                             'tape roll, battery box) to the pool and read the pick-reach '
                             'grid that covers them')
    parser.add_argument('--drawer-assets',
                        help='comma separated drawer assets to sample from instead of the '
                             'default pool; every one of them needs an ASSETS entry')
    parser.add_argument('--pick-grid',
                        help='pick-reach grid to read instead of layouts/pick_reach.json')
    parser.add_argument('--out')
    parser.add_argument('--mug', choices=MUGS, help='mug colour to use instead of the seed\'s')
    parser.add_argument('--check', help='report an existing layout instead of sampling one')
    args = parser.parse_args()
    global FIXED, FIXTURE_GRID, DRAWER_ASSETS, PICK_GRID, PAIR_BY_LAYER
    if args.fixed:
        FIXED, FIXTURE_GRID = True, FIXED_FIXTURE_GRID
    if args.new_props:
        DRAWER_ASSETS = DRAWER_ASSETS + NEW_PROPS
        if not args.pick_grid and PICK_GRID_V2.exists():
            PICK_GRID = PICK_GRID_V2
    if args.drawer_assets:
        DRAWER_ASSETS = tuple(a.strip() for a in args.drawer_assets.split(',') if a.strip())
    if args.pick_grid:
        PICK_GRID = Path(args.pick_grid)
    if args.new_props or args.drawer_assets:
        PAIR_BY_LAYER = True
        for asset in DRAWER_ASSETS:
            if asset not in ASSETS or not ASSETS[asset].get('drawer_layers'):
                raise SystemExit(f'{asset} is not a drawer asset')
        print(f'== drawer pool {", ".join(DRAWER_ASSETS)}; pick grid {PICK_GRID.name}')
    if args.check:
        layout = load_layout(args.check)
        print(f'== {layout["name"]} lint: OK')
        report(layout, *camera)
        return
    layout = sample(args.seed, args.drawer, args.handover, args.mug, args.fixed)
    layout['name'] = Path(args.out).stem if args.out else f'tidy_s{args.seed}'
    load_layout(layout)
    print(f'== {layout["name"]} seed={args.seed} lint: OK')
    report(layout, *camera)
    if args.out:
        Path(args.out).write_text(dump(layout))
        print('WROTE', args.out)


if __name__ == '__main__':
    main()
