"""Sample a v6 tidy layout: only the cabinet, and its drawers are opened one layer at a time.

A v6 layout has no cup rack and no mug. Every drawer starts with one object standing in it
(``drawer_contents``), each of a different category; the table holds one to four objects,
which are listed in ``objects`` when a drawer of their category exists and in
``distractors`` when none does. The episode opens the drawers top to bottom: it looks at what
is inside, puts in the objects of that category if the table still has any, and closes the
drawer again — so ``tasks`` lists, per layer, the objects that belong in it.

Objects stand wherever the table allows — anywhere in the spawn strip that the probed pick
grid reaches, the head camera sees and the cabinet leaves free — not only in front of the
cabinet.
"""
import argparse
import functools
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gen_tidy_layout as gen
import gen_tidy_layout_v2 as g2
from layout_cfg import (ASSETS, PUSH_OPEN_W, TABLE_Z, check_layout, handle_z, load_layout,
                        object_radius)

OUT_DIR = ROOT / "layouts" / "drawer_pick_place"
CELLS = ROOT / "assets" / "grids" / "usable_cells_v5.json"
LAYERS = ("top", "mid", "bottom")
CONTENT_DX = 0.005        # behind the front panel, inside the drawer cavity
CONTENT_DY = 0.085        # off the cabinet centre: clear of the push gripper and of the side wall
CONTENT_DZ = 0.002        # dropped onto the drawer floor rather than spawned inside it
MAX_CONTENT_HEIGHT = 0.045   # an object in a drawer has to stay under the cabinet's top plate
SPAWN_X = (gen.REGION[0], gen.REGION[1])
SPAWN_Y = 0.55            # the spawn strip stops this far from the centre line
MIN_Y = 0.03              # a pick closer to the centre line than this is not reliably reachable
SPOT_TRIES = 4000         # samples per object before the table is called full
PLACE_ATTEMPTS = 6       # restarts, keeping the arrangement that fits the most objects
MIN_CABINET_X = 0.60     # the closest cabinet cells cannot reach a top-drawer placement
VIEW_HEIGHT_CAP = 0.045  # a taller prop only has to show its lower part to the head camera
HANDOVER_CHANCE = 0.3    # a task object may stand across the centre line and change hands
HANDOVER_TRIES = 8       # spots drawn in the middle before the object is left off the table
HANDOVER_PULL = gen.PULL_NOMINAL + 0.02   # the drawer can run a little past the pull it is held at
SETDOWN_GAP = 0.015       # the giver lets go this far above the table, as the runtime does
NEAR_BASE_X = 0.32       # a pick closer to the robot than this comes in from the side
TORSO_HALF_WIDTH = 0.14  # ... and only directly in front of the body, where the forearm
                         # would otherwise fold onto it; beside it a straight pick is best
GRASP_MAX_WIDTH = 0.085  # the fingers open 100 mm; a pick across a wider body slips
BODY_MARGIN = 0.01       # clearance kept between a hand and the robot's own body
BODY_SLICE = 0.02        # the body is profiled in slabs this thick
HAND_POINTS = 2500       # collider points kept per hand for the body test
BODY_PRIMS = ("base_link", "arm_base_link_1")   # the fixed parts of the robot itself
EXTRA_CHANCE = 0.4       # a second object of a category on the table may stay where it is

# The props added after the first pools; they are in the pools now, so a layout only ever
# needs this list to tell them apart (the page captions use it).
NEW_ASSETS = ("usb_drive", "usb_white", "tissue_pack", "iodine_bottle", "hand_cream_tube",
              "glue_stick", "medicine_bottle_white")
# gen_tidy_layout's size table is v1's; the v4 props are added to it here, for this module only.
gen.SIZE.update({"iodine_bottle": (0.049, 0.024, 0.047),
                 "hand_cream_tube": (0.048, 0.025, 0.027),
                 "usb_drive": (0.0195, 0.006, 0.012),
                 "tissue_pack": (0.036, 0.030, 0.020),
                 "usb_white": (0.033, 0.009, 0.012),
                 "glue_stick": (0.0475, 0.008, 0.015),
                 "medicine_bottle_white": (0.038, 0.019, 0.037)})

# Three kinds, one per drawer: every object in the environment belongs to one of them, so
# a layout never has an object that belongs in no drawer.
CATEGORY_POOL = {
    "electronics": ["mouse_black", "computer_mouse", "battery_box", "earbuds_case",
                    "usb_drive", "usb_white"],
    "stationery": ["stapler_blue", "eraser_2b", "stapler", "tape_roll", "glue_stick"],
    "medicine": ["lip_balm", "lipstick", "medicine_bottle_amber", "iodine_bottle",
                 "hand_cream_tube", "medicine_bottle_white", "tissue_pack"],
}


def category_of(asset):
    for name, pool in CATEGORY_POOL.items():
        if asset in pool:
            return name
    return None


def _usable(asset):
    return asset in ASSETS and bool(ASSETS[asset].get("drawer_layers"))


def _low(asset):
    return ASSETS[asset]["top"] <= MAX_CONTENT_HEIGHT


def _fits(asset, layer):
    """The asset has a validated placement in that drawer."""
    return layer is None or layer in ASSETS[asset]["drawer_layers"]


CONTENT_MAX_HX = 0.041    # the cavity is 167 mm deep and a content stands near its back wall
CONTENT_MAX_HY = 0.023    # ... and 85 mm off the centre, so it has to clear the side wall


# The three props that were laid down to fit a drawer are only validated as things the
# episode carries in and sets down; none of them has been tried as a drawer's own content.
LAID_DOWN = ("iodine_bottle", "hand_cream_tube", "medicine_bottle_white")


def _fits_content(asset):
    """The asset can stand in a drawer from the start."""
    hx, hy, _ = gen.SIZE[asset]
    return (_low(asset) and hx <= CONTENT_MAX_HX and hy <= CONTENT_MAX_HY
            and asset not in LAID_DOWN)


def cells():
    """Cabinet cells that reach all three drawers and show the bottom one to the head camera.

    The two closest cells (x = 0.58) are left out: the probe that measured reach only opens
    and closes the drawers, and at that distance the entry pose of a top-drawer placement is
    about a centimetre outside the arm's reach.
    """
    data = json.loads(CELLS.read_text())
    return [c for c in data["cabinet"]
            if all(c["layers"][l]["reach"] for l in LAYERS) and c["layers"]["bottom"]["in_view"]
            and c["x"] >= MIN_CABINET_X]


def plan(seed):
    """Which category each drawer holds, which object stands in it, and what is on the table.

    The table takes one object per category the episode works on, plus sometimes a second
    object of one of those categories, which stays where it is: a drawer takes one object.
    """
    rng = random.Random(f"{seed}/v6")
    categories = [name for name in sorted(CATEGORY_POOL)
                  if any(_usable(a) and _low(a) for a in CATEGORY_POOL[name])]
    drawer_categories = dict(zip(LAYERS, rng.sample(categories, len(LAYERS))))
    contents, used = {}, set()
    for layer, category in drawer_categories.items():
        pool = [a for a in CATEGORY_POOL[category]
                if _usable(a) and _fits_content(a) and _fits(a, layer) and a not in used]
        contents[layer] = rng.choice(pool)
        used.add(contents[layer])
    # One object per category at most, so no drawer has to take two and the category the
    # drawers left out gives the table its object that belongs nowhere. The walk continues
    # past a category with nothing left to offer, so the table is never empty.
    wanted = rng.randint(1, len(categories))
    table = []
    for category in rng.sample(categories, len(categories)):
        if len(table) >= wanted:
            break
        layer = next((l for l, c in drawer_categories.items() if c == category), None)
        pool = [a for a in CATEGORY_POOL[category]
                if _usable(a) and _fits(a, layer) and a not in used]
        if pool:
            table.append(rng.choice(pool))
            used.add(table[-1])
    extra = None
    if table and rng.random() < EXTRA_CHANCE:
        category = category_of(rng.choice(table))
        pool = [a for a in CATEGORY_POOL[category] if _usable(a) and a not in used]
        if pool:
            extra = rng.choice(pool)
            used.add(extra)
    return drawer_categories, contents, table, extra


def hits_cabinet(box, storage):
    """The object would touch the cabinet body or its front panel."""
    cx, cy = storage["cabinet"]["xy"]
    x, y, hx, hy, _top = box
    margin = gen.CLEARANCE
    return (x + hx + margin > cx - 0.121 and x - hx - margin < cx + 0.105
            and y + hy + margin > cy - 0.126 and y - hy - margin < cy + 0.126)


def pick_headings(asset, x, y):
    """Headings the pick of `asset` at (x, y) was probed feasible at, outward ones first.

    The grid stores the right arm's headings and the left arm mirrors them in y. A pick
    that comes in from the object's own side of the table keeps the forearm off the robot's
    body, which a straight approach cannot do for an object right in front of it. A lying
    body keeps the heading its own axis gives it.
    """
    if x > NEAR_BASE_X or abs(y) > TORSO_HALF_WIDTH or ASSETS[asset].get("axis"):
        return []
    side = 1.0 if y >= 0 else -1.0
    hx, hy, _ = gen.SIZE[asset]
    feasible = [v if y < 0 else -v for v in (gen.probed_yaws(asset) or [])
                if gen.pick_ok(asset, x, y, v if y < 0 else -v)]
    # The fingers close across the approach, so a turned hand spans a different width of
    # the body; a long one is wider than the gripper opens.
    feasible = [v for v in feasible
                if 2 * (hx * abs(math.sin(math.radians(v))) + hy * abs(math.cos(math.radians(v))))
                <= GRASP_MAX_WIDTH]
    outward = [v for v in feasible if v * side < 0]
    return sorted(outward or feasible, key=lambda v: -abs(v))[:2]


def pick_clear_yaw(spot, others, storage, yaw_deg):
    """gen_tidy_layout.pick_clear with the approach heading given.

    The v1 lint checks the pick against the object's own heading, which is the straight
    approach; a pick that comes in from the side sweeps another part of the table.
    """
    x, y = spot["xy"]
    a = ASSETS[spot["asset"]]
    target, layer = spot["target"], spot.get("layer", "top")
    side = "left" if y > 0 else "right"
    wrist = "tilt" if a.get("grasp") == "tilt" else "level"
    hx, hy, top = spot["box"][2:]
    d = a.get("grasp_dx", 0.015)
    fx, fy = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    boxes = [(o["box"][0] - o["box"][2], o["box"][0] + o["box"][2], o["box"][1] - o["box"][3],
              o["box"][1] + o["box"][3], TABLE_Z, TABLE_Z + o["box"][4]) for o in others]
    boxes += gen.cabinet_boxes(storage, layer if target == "cabinet" else None,
                               gen.PULL_NOMINAL + 0.005)
    for centre, opening in gen.pick_path(x, y, spot["asset"], target, yaw_deg):
        for hb in gen.hand_boxes(centre, gen.hand_parts(side, wrist, yaw_deg, opening)):
            if any(gen.overlaps(hb, b, gen.CLEARANCE) for b in boxes):
                return False
        if opening is not None and opening != gen.OPEN_W:
            held = (centre[0] + d * fx - hx, centre[0] + d * fx + hx,
                    centre[1] + d * fy - hy, centre[1] + d * fy + hy,
                    centre[2] - a["grasp_z"], centre[2] - a["grasp_z"] + top)
            if any(gen.overlaps(held, b, gen.CLEARANCE) for b in boxes):
                return False
    return True


def surface_points(prim, cache):
    """World points on a collider's surface: its vertices plus a point in the middle of
    every face and of every edge, so a slab of the body is not empty where the mesh is
    coarse."""
    if not prim.IsA(UsdGeom.Mesh):
        return gen.shape_points(prim, cache)
    mesh = UsdGeom.Mesh(prim)
    counts = mesh.GetFaceVertexCountsAttr().Get()
    faces = mesh.GetFaceVertexIndicesAttr().Get()
    if counts is None or faces is None:
        return gen.shape_points(prim, cache)
    w = np.asarray(cache.GetLocalToWorldTransform(prim)).T
    scale = np.linalg.norm(w[:3, :3], axis=0)
    rigid = w.copy()
    rigid[:3, :3] /= scale
    verts = (np.asarray(mesh.GetPointsAttr().Get(), float) * scale) @ rigid[:3, :3].T + w[:3, 3]
    counts = np.asarray(counts)
    faces = np.asarray(faces)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    corners = verts[faces]
    centroids = np.add.reduceat(corners, starts, axis=0) / counts[:, None]
    following = np.arange(len(faces)) + 1
    following[starts + counts - 1] = starts
    mids = 0.5 * (corners + verts[faces[following]])
    return np.concatenate([verts, centroids, mids])


@functools.lru_cache(maxsize=None)
def body_boxes():
    """World boxes (x0, x1, y0, y1, z0, z1) of the robot's own fixed body, profiled in
    z-slabs: the torso column with the head camera on it, and the two shoulder mounts.

    The body's own bounding box is mostly air — only the base plate at table height and
    the shoulders fill it, the column between them is a hand's width — so a hand is tested
    against the slabs the mesh really occupies. A hand that goes into one of these boxes
    hits the robot itself, which no physics collider in the simulation reports."""
    stage = Usd.Stage.Open(str(gen.default_scene()))
    cache = UsdGeom.XformCache()
    boxes = []
    for prim in stage.Traverse():
        if prim.GetName() not in BODY_PRIMS or not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        pts = surface_points(prim, cache)
        if pts is None or not len(pts):
            continue
        lo_z, hi_z = float(pts[:, 2].min()), float(pts[:, 2].max())
        for k in range(max(1, int(math.ceil((hi_z - lo_z) / BODY_SLICE)))):
            z0 = lo_z + k * BODY_SLICE
            z1 = min(z0 + BODY_SLICE, hi_z)
            slab = pts[(pts[:, 2] >= z0) & (pts[:, 2] <= z1)]
            if not len(slab):
                continue
            boxes.append((float(slab[:, 0].min()), float(slab[:, 0].max()),
                          float(slab[:, 1].min()), float(slab[:, 1].max()), z0, z1))
    return tuple(boxes)


@functools.lru_cache(maxsize=None)
def hand_points_thin(side):
    """One hand's collider points in the hand frame, thinned to a few thousand.

    gen_tidy_layout.hand_points keeps every vertex of every collider; the body test only
    needs the surface, and a millimetre of resolution is plenty at a centimetre of margin.
    """
    pts = np.concatenate([h for _, h in gen.hand_points()[side]])
    _, index = np.unique(np.round(pts, 3), axis=0, return_index=True)
    pts = pts[np.sort(index)]
    return pts[::max(1, len(pts) // HAND_POINTS)]


def points_in_body(centre, side, wrist, yaw_deg, slabs):
    """A collider point of the hand at `centre`, turned to `yaw_deg`, lies inside the body."""
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    M = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ gen.WRIST[wrist]
    pts = hand_points_thin(side) @ M.T + np.asarray(centre, float)
    for b in slabs:
        if ((pts[:, 0] > b[0] - BODY_MARGIN) & (pts[:, 0] < b[1] + BODY_MARGIN)
                & (pts[:, 1] > b[2] - BODY_MARGIN) & (pts[:, 1] < b[3] + BODY_MARGIN)
                & (pts[:, 2] > b[4] - BODY_MARGIN) & (pts[:, 2] < b[5] + BODY_MARGIN)).any():
            return True
    return False


def hand_clear_of_body(centre, side, wrist, yaw_deg, opening):
    """The hand's colliders at `centre`, turned to `yaw_deg`, stay out of the robot's body.

    gen_tidy_layout's hand boxes are a cheap first pass; where one of them touches the
    body, the collider points decide, because a turned hand's box is wider than the hand
    and would report hits that never happen. The points are those of the open gripper,
    which covers the sweep of the closing fingers.
    """
    hand = gen.hand_boxes(centre, gen.hand_parts(side, wrist, yaw_deg, opening))
    z_lo = min(b[4] for b in hand) - BODY_MARGIN
    z_hi = max(b[5] for b in hand) + BODY_MARGIN
    slabs = [b for b in body_boxes() if b[5] >= z_lo and b[4] <= z_hi]
    for b in slabs:
        for hb in hand:
            if (hb[0] - BODY_MARGIN < b[1] and b[0] - BODY_MARGIN < hb[1]
                    and hb[2] - BODY_MARGIN < b[3] and b[2] - BODY_MARGIN < hb[3]
                    and hb[4] - BODY_MARGIN < b[5] and b[4] - BODY_MARGIN < hb[5]):
                return not points_in_body(centre, side, wrist, yaw_deg, slabs)
    return True


def handover_boxes(storage, layer, standing):
    """What a hand at the handover spot has to stay out of: everything standing on the table
    and the cabinet with the drawer of `layer` open.

    The handover happens once that drawer has been pulled out and looked into, so both hands
    work beside an open drawer; gen_tidy_layout's own checks only knew about the drawer of
    the object being picked."""
    boxes = [(o["box"][0] - o["box"][2], o["box"][0] + o["box"][2],
              o["box"][1] - o["box"][3], o["box"][1] + o["box"][3],
              TABLE_Z, TABLE_Z + o["box"][4]) for o in standing]
    return boxes + gen.cabinet_boxes(storage, layer, HANDOVER_PULL)


def hand_clear_of_boxes(centre, side, wrist, yaw_deg, opening, boxes):
    """The hand's colliders at `centre`, turned to `yaw_deg`, stay out of `boxes`.

    As in the body test, gen_tidy_layout's hand boxes are only a first pass: a turned
    hand's box is wider than the hand and reports hits that never happen, so where one
    touches a box the collider points decide.
    """
    hand = gen.hand_boxes(centre, gen.hand_parts(side, wrist, yaw_deg, opening))
    margin = gen.CLEARANCE
    touched = [b for b in boxes if any(gen.overlaps(hb, b, margin) for hb in hand)]
    if not touched:
        return True
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    M = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ gen.WRIST[wrist]
    pts = hand_points_thin(side) @ M.T + np.asarray(centre, float)
    for b in touched:
        if ((pts[:, 0] > b[0] - margin) & (pts[:, 0] < b[1] + margin)
                & (pts[:, 1] > b[2] - margin) & (pts[:, 1] < b[3] + margin)
                & (pts[:, 2] > b[4] - margin) & (pts[:, 2] < b[5] + margin)).any():
            return False
    return True


def pick_body_clear(x, y, asset, target, yaw_deg, side=None, boxes=None):
    """The pick of `asset` at (x, y) with the hand turned to `yaw_deg` keeps the hand out of
    the robot's own body, from the standby pose to the top of the lift; with `boxes` it also
    keeps the hand, and the object it lifts, out of them."""
    a = ASSETS[asset]
    side = side or ("left" if y > 0 else "right")
    wrist = "tilt" if a.get("grasp") == "tilt" else "level"
    d = a.get("grasp_dx", 0.015)
    hx, hy, top = gen.footprint(asset, yaw_deg)
    reach = max(hx, hy)
    fx, fy = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    for centre, opening in gen.pick_path(x, y, asset, target, yaw_deg):
        if not hand_clear_of_body(centre, side, wrist, yaw_deg, opening):
            return False
        if boxes is None:
            continue
        if not hand_clear_of_boxes(centre, side, wrist, yaw_deg, opening, boxes):
            return False
        if opening is not None and opening != gen.OPEN_W:
            held = (centre[0] + d * fx - reach, centre[0] + d * fx + reach,
                    centre[1] + d * fy - reach, centre[1] + d * fy + reach,
                    centre[2] - a["grasp_z"], centre[2] - a["grasp_z"] + top)
            if any(gen.overlaps(held, b, gen.CLEARANCE) for b in boxes):
                return False
    return True


def carry_body_clear(asset, xy, heading, side, start=None, boxes=None):
    """The giver's hand stays out of the robot's body while it carries `asset` to `xy` and
    sets it down at `heading`, and while it leaves towards its own side afterwards; with
    `boxes` the hand and the object it carries also stay out of them."""
    a = ASSETS[asset]
    wrist = "tilt" if a.get("grasp") == "tilt" else "level"
    reach = a["grasp_dx"] if a.get("grasp") == "tilt" else 0.015
    top_z = TABLE_Z + gen.LIFT_Z["drawer"]
    fx, fy = math.cos(math.radians(heading)), math.sin(math.radians(heading))
    above = (xy[0] - reach * fx, xy[1] - reach * fy, top_z)
    low = (above[0], above[1], TABLE_Z + a["grasp_z"] + SETDOWN_GAP)
    sgn = 1.0 if side == "left" else -1.0
    # The hand is closed on the object down to the set-down and opens on the way out.
    closed = [(above, a["close_w"]), (low, a["close_w"])]
    closed += [((above[0], above[1], above[2] + (low[2] - above[2]) * f), a["close_w"])
               for f in (1 / 3, 2 / 3)]
    opened = [((above[0], sgn * 0.18, top_z), gen.OPEN_W)]
    if start is not None:
        for k in range(1, 4):
            f = k / 4
            opened.append(((start[0] + (above[0] - start[0]) * f,
                            start[1] + (above[1] - start[1]) * f, top_z), a["close_w"]))
    hx, hy, top = gen.footprint(asset, heading)
    wide = max(hx, hy)
    for centre, opening in closed + opened:
        if not hand_clear_of_body(centre, side, wrist, heading, opening):
            return False
        if boxes is None:
            continue
        if not hand_clear_of_boxes(centre, side, wrist, heading, opening, boxes):
            return False
        if (centre, opening) in closed:
            held = (centre[0] + reach * fx - wide, centre[0] + reach * fx + wide,
                    centre[1] + reach * fy - wide, centre[1] + reach * fy + wide,
                    centre[2] - a["grasp_z"], centre[2] - a["grasp_z"] + top)
            if any(gen.overlaps(held, b, gen.CLEARANCE) for b in boxes):
                return False
    return True


def keep_clear_headings(asset, entry, giver, receiver, fallbacks, start, boxes):
    """Reduce a handover entry to the headings that keep both hands out of the robot's body
    and out of everything standing on the table and the open drawer.

    False when a hand is left without one, in which case the object stays off the table.
    The receiver's straight pick and the giver's own pick headings are dropped from the
    fallbacks the runtime tries last when they would run into the body or the drawer.
    """
    a = ASSETS[asset]
    lying = bool(a.get("axis"))
    x, y = entry["xy"]
    hx, hy, top = gen.footprint(asset, 0.0)
    reach = max(hx, hy)
    standing = (x - reach, x + reach, y - reach, y + reach, TABLE_Z, TABLE_Z + top)
    if any(gen.overlaps(standing, b, gen.CLEARANCE) for b in boxes):
        return False
    if entry.get("heading") is not None:
        heading = float(entry["heading"])
        if not carry_body_clear(asset, entry["xy"], heading, giver, start, boxes) \
                or (lying and not pick_body_clear(x, y, asset, "cabinet", heading, receiver, boxes)):
            return False
    give = [v for v in entry.get("give_yaws", ())
            if carry_body_clear(asset, entry["xy"], v, giver, start, boxes)]
    fallback_ok = bool(fallbacks) and all(
        carry_body_clear(asset, entry["xy"], v, giver, start, boxes) for v in fallbacks)
    if not give and not fallback_ok:
        return False
    entry["give_yaws"] = give
    entry["no_fallback"] = not fallback_ok
    recv = [v for v in entry.get("yaws", ())
            if pick_body_clear(x, y, asset, "cabinet", v, receiver, boxes)]
    nominal = lying or pick_body_clear(x, y, asset, "cabinet", 0.0, receiver, boxes)
    if not recv and not nominal:
        return False
    if "yaws" in entry:
        entry["yaws"] = recv
    entry["no_nominal"] = not nominal and bool(recv)
    return True


# The runtime prefers a wrist angled 15 degrees down for the bottom handle, which sits
# lowest; the sweep of that drawer is checked with both wrists.
gen.WRIST["down15"] = np.array([[math.cos(math.radians(15)), 0.0, math.sin(math.radians(15))],
                                [0.0, 1.0, 0.0],
                                [-math.sin(math.radians(15)), 0.0, math.cos(math.radians(15))]])


@functools.lru_cache(maxsize=None)
def drawer_sweep(cx, cy, feet, layer, closing, wrist):
    """The hand's boxes along the moves that open `layer`'s drawer, pull it out and let go
    of its handle, or along the ones that push it shut again.

    An object that stands in that sweep is hit by the fingers opening on the handle or by
    the hand travelling behind it; no pick-path check looks at those poses."""
    side = "left" if cy > 0 else "right"
    hz = TABLE_Z + handle_z({"cabinet": {"feet_m": feet}}, layer)
    if closing:
        start = cx - gen.PUSH_PANEL_DX - gen.PULL_NOMINAL - 0.03
        poses = [(start - gen.PUSH_STANDOFF_DX, hz, PUSH_OPEN_W), (start, hz, PUSH_OPEN_W),
                 (cx - gen.PUSH_PANEL_DX + 0.006, hz, PUSH_OPEN_W),
                 (cx - gen.PUSH_PANEL_DX - 0.074, hz, PUSH_OPEN_W)]
    else:
        stem = cx - gen.HANDLE_DX + gen.STEM_DX - 0.04
        poses = [(stem - 0.14, hz + 0.03, gen.OPEN_W), (stem, hz + 0.03, gen.OPEN_W),
                 (stem, hz, gen.OPEN_W), (stem, hz, 0.012),
                 (stem - gen.PULL_NOMINAL, hz, 0.012), (stem - gen.PULL_NOMINAL, hz, gen.OPEN_W),
                 (stem - gen.PULL_NOMINAL - 0.05, hz, gen.OPEN_W)]
    boxes = []
    for x, z, opening in poses:
        boxes += gen.hand_boxes(np.array([x, cy, z]), gen.hand_parts(side, wrist, 0.0, opening))
    return tuple(boxes)


def sweep_clear(box, layer, storage, opened):
    """The object in `box` does not stand where the hand that opens or closes a drawer
    travels.

    Only the drawers the episode works are checked, and only against what is still on the
    table by then: an object of a higher layer has been put away before the lower drawers
    are touched, and an object of the layer itself is in the drawer before it is pushed
    shut. `layer` is None for an object that is never picked up."""
    cx, cy = storage["cabinet"]["xy"]
    feet = float(storage["cabinet"].get("feet_m", gen.CAB_FEET))
    order = {name: i for i, name in enumerate(LAYERS)}
    mine = order[layer] if layer is not None else len(LAYERS)
    for name in opened:
        if mine < order[name]:
            continue
        for wrist in (("level", "down15") if name == "bottom" else ("level",)):
            if any(gen.overlaps(hb, box, gen.CLEARANCE)
                   for hb in drawer_sweep(cx, cy, feet, name, False, wrist)):
                return False
            if mine == order[name]:
                continue
            if any(gen.overlaps(hb, box, gen.CLEARANCE)
                   for hb in drawer_sweep(cx, cy, feet, name, True, wrist)):
                return False
    return True


def lint_ok(storage, spots):
    """layout_cfg's own lint passes for `spots`.

    gen_tidy_layout.spot_clear measures every object with the fixed OBJECT_RADIUS, which
    is smaller than the radius of the tall props, so the search can keep a spot the lint
    then rejects."""
    try:
        check_layout({"storage": storage,
                      "objects": [{"asset": s["asset"], "xy": s["xy"], "target": s["target"],
                                   "layer": s.get("layer", "top")} for s in spots]})
    except ValueError:
        return False
    return True


def place(rng, storage, entries, camera, placed=(), opened=None, distractor=None):
    """One spot per (asset, layer, side) entry, anywhere the table allows it.

    `side` is +1 or -1 for the half of the table the object stands on, or None for the
    cabinet's own half. An object the table has no room left for is left off it; its drawer
    then holds nothing to match and the episode only opens it, looks in and closes it again.
    `opened` lists the drawers the episode works and `distractor` names the object that is
    never picked up; both are worked out from `entries` when they are not given.
    """
    placed = list(placed)
    cabinet_side = 1.0 if storage["cabinet"]["xy"][1] >= 0 else -1.0
    if opened is None:
        order = {name: i for i, name in enumerate(LAYERS)}
        wanted = [e[1] for e in entries if len(e) == 3 and e[1] in order and e[0] != distractor]
        opened = LAYERS[:max((order[name] for name in wanted), default=0) + 1]
    for entry in entries:
        asset, layer, side = entry if len(entry) == 3 else (entry[0], entry[1], None)
        side = cabinet_side if side is None else side
        best, best_gap = None, -1.0
        for _ in range(SPOT_TRIES):
            x = round(rng.uniform(*SPAWN_X), 3)
            # The arm that opens the drawer also picks, so objects stand on the cabinet's side
            # of the table: in front of it or beside it, never across the centre line.
            y = round(side * rng.uniform(MIN_Y, SPAWN_Y), 3)
            yaw = 0.0
            if ASSETS[asset].get("axis"):
                yaws = gen.probed_yaws(asset)
                if yaws:
                    yaw = min(yaws, key=lambda v: abs(v - rng.uniform(-60.0, 60.0)))
            if not gen.pick_ok(asset, x, y, yaw):
                continue
            hx, hy, top = gen.footprint(asset, yaw)
            box = (x, y, hx, hy, top)
            if not gen.inside_view(*camera, (x, y, hx, hy, min(top, VIEW_HEIGHT_CAP))) \
                    or hits_cabinet(box, storage):
                continue
            if not sweep_clear((x - hx, x + hx, y - hy, y + hy, TABLE_Z, TABLE_Z + top),
                               None if asset == distractor else layer, storage, opened):
                continue
            # The lint's own rules, centre based: nothing spawns inside the cabinet, and
            # nothing in the cabinet's band stands where the open drawer comes out over it.
            cx, cy = storage["cabinet"]["xy"]
            radius = object_radius(asset)
            if abs(x - cx) < 0.105 + radius and abs(y - cy) < 0.13 + radius:
                continue
            if abs(y - cy) < gen.CABINET_HALF_WIDTH + radius \
                    and x > cx - gen.HANDLE_TIP_DX - gen.PULL_NOMINAL - radius:
                continue
            if any(gen.overlaps(hb, (x - hx, x + hx, y - hy, y + hy, TABLE_Z, TABLE_Z + top), gen.CLEARANCE)
                   for boxes in gen.capture_boxes().values() for hb in boxes):
                continue
            if any(gen.under_open_drawer(box, storage, other) for other in LAYERS):
                continue
            if not gen.spot_clear((x, y), asset, "cabinet", layer, yaw, storage, placed):
                continue
            if (asset in NEW_ASSETS or any(o["asset"] in NEW_ASSETS for o in placed)) and any(
                    gen.overlaps((other["box"][0] - other["box"][2], other["box"][0] + other["box"][2],
                                  other["box"][1] - other["box"][3], other["box"][1] + other["box"][3],
                                  TABLE_Z, TABLE_Z + other["box"][4]),
                                 (x - hx, x + hx, y - hy, y + hy, TABLE_Z, TABLE_Z + top),
                                 gen.CLEARANCE) for other in placed):
                continue
            # The strip the table offers is narrow, so the spot kept is the one furthest
            # from everything already standing: the next object needs room for its own pick
            # and for the picks of those waiting beside it.
            gap = min((math.hypot(x - p["xy"][0], y - p["xy"][1]) for p in placed), default=0.0)
            if gap <= best_gap:
                continue
            spot = {"xy": [x, y], "asset": asset, "target": "cabinet", "layer": layer,
                    "yaw_deg": yaw, "box": box, "far": side != cabinet_side}
            if not lint_ok(storage, placed + [spot]):
                continue
            yaws = [v for v in pick_headings(asset, x, y) if pick_clear_yaw(spot, placed, storage, v)]
            yaws = [v for v in yaws if pick_body_clear(x, y, asset, "cabinet", v)]
            nominal = pick_body_clear(x, y, asset, "cabinet", yaw)
            if not yaws and not nominal:
                continue
            best, best_gap = (x, y, yaw, box, yaws, nominal), gap
        if best is not None:
            x, y, yaw, box, yaws, nominal = best
            spot = {"xy": [x, y], "asset": asset, "target": "cabinet", "layer": layer,
                    "yaw_deg": yaw, "box": box, "far": side != cabinet_side,
                    "pick_yaws": yaws, "no_nominal": bool(yaws) and not nominal}
            placed.append(spot)
    if not placed:
        raise RuntimeError("no spot on the table for any object")
    return placed


def build(seed, swap=None, extras=False, attempts=PLACE_ATTEMPTS, handovers=True):
    rng = random.Random(f"{seed}/v6/spots")
    camera = gen.camera
    drawer_categories, contents, table, extra = plan(seed)
    cell = rng.choice(cells())
    storage = {"cabinet": {"xy": [cell["x"], cell["side"] * cell["abs_y"]], "yaw_deg": 180.0,
                           "feet_m": gen.CAB_FEET}}
    cabinet_side = 1.0 if storage["cabinet"]["xy"][1] >= 0 else -1.0
    hand = random.Random(f"{seed}/v6/handover")
    entries = []
    for asset in table:
        category = category_of(asset)
        layer = next((l for l, c in drawer_categories.items() if c == category), "bottom")
        # Only an object that has to reach a drawer is worth carrying across the centre line.
        far = (handovers and category in drawer_categories.values()
               and hand.random() < HANDOVER_CHANCE)
        entries.append((asset, layer, -cabinet_side if far else None))
    if extra:
        entries.append((extra, "bottom", None))
    order = {name: i for i, name in enumerate(LAYERS)}
    wanted = [layer for asset, layer, _ in entries if layer in order and asset != extra]
    opened = LAYERS[:max((order[name] for name in wanted), default=0) + 1]
    placed = []
    for attempt in range(attempts):
        candidate = place(random.Random(f"{seed}/v6/spots/{attempt}"), storage, entries, camera,
                          opened=opened, distractor=extra)
        if len(candidate) > len(placed):
            placed = candidate
        if len(placed) == len(entries):
            break
    if handovers:
        # An object across the centre line is brought to the middle by the arm on its side
        # and taken from there by the arm on the cabinet's side. The handover happens once
        # the drawer is open, so a middle that the open drawer or the other objects leave no
        # room in sends the object back to the cabinet's side of the table instead.
        kept, homeless = [], []
        for spot in placed:
            if spot["far"] and category_of(spot["asset"]) in drawer_categories.values():
                obj = {"asset": spot["asset"], "target": "cabinet", "layer": spot["layer"]}
                # Both arms come at the middle from their own side of the table: a straight
                # approach folds the forearm against the robot's body on the way there.
                giver = "right" if storage["cabinet"]["xy"][1] > 0 else "left"
                receiver = "left" if giver == "right" else "right"
                sign = {"right": 1.0, "left": -1.0}
                fallbacks = list(spot["pick_yaws"])
                if not fallbacks or not spot["no_nominal"]:
                    fallbacks.append(spot["yaw_deg"])
                # The middle of the table is right in front of the body, and the spot the
                # band offers first is often too close for a hand turned sideways, so a few
                # are drawn before the object is left off the table.
                entry = None
                boxes = handover_boxes(storage, spot["layer"], placed)
                for attempt in range(HANDOVER_TRIES):
                    found = gen.handover_spot(
                        random.Random(f"{seed}/v6/handover/{spot['asset']}/{attempt}"),
                        obj, storage, placed)
                    if found is None:
                        break
                    xy, candidate = found[1]["xy"], dict(found[1])
                    give = gen.handover_yaws(spot["asset"], xy[0], xy[1], giver) or []
                    recv = gen.handover_yaws(spot["asset"], xy[0], xy[1], receiver) or []
                    # The hand turned fully sideways is the pose this robot is built for:
                    # the arm reaches across from its own side and never crosses in front
                    # of the body. The probed angled headings stand behind it, the straight
                    # one last.
                    candidate["give_yaws"] = ([sign[giver] * 90.0]
                                              + sorted([v for v in give if v * sign[giver] > 0]
                                                       or give, key=lambda v: -abs(v))[:2])
                    if recv:
                        candidate["yaws"] = ([sign[receiver] * 90.0]
                                             + sorted([v for v in recv if v * sign[receiver] > 0]
                                                      or recv, key=lambda v: -abs(v))[:3])
                    if keep_clear_headings(spot["asset"], candidate, giver, receiver,
                                           fallbacks, spot["xy"], boxes):
                        entry = candidate
                        break
                if entry is None:
                    homeless.append(spot)
                    continue
                spot["handover"] = entry
            kept.append(spot)
        for spot in homeless:
            # The middle of the table is free while the layout is planned, but an object
            # stands there for the length of a handover, so the search treats every
            # handover spot as taken as well.
            taken = list(kept)
            for other in kept:
                if other.get("handover"):
                    x, y = other["handover"]["xy"]
                    hx, hy, top = gen.footprint(other["asset"], 0.0)
                    taken.append({"xy": [x, y], "asset": other["asset"], "target": "cabinet",
                                  "layer": other["layer"], "yaw_deg": 0.0, "far": False,
                                  "box": (x, y, max(hx, hy), max(hx, hy), top)})
            rehomed = place(random.Random(f"{seed}/v6/rehome/{spot['asset']}"), storage,
                            [(spot["asset"], spot["layer"], None)], camera, placed=taken,
                            opened=opened, distractor=extra)
            if len(rehomed) > len(taken):
                kept.append(rehomed[-1])
        placed = kept
    objects, distractors, tasks = [], [], {layer: [] for layer in LAYERS}
    for spot in placed:
        asset, layer = spot["asset"], spot["layer"]
        category = category_of(asset)
        entry = {"asset": asset, "xy": spot["xy"], "yaw_deg": spot["yaw_deg"]}
        if asset == extra:
            entry["z"] = TABLE_Z
            distractors.append(entry)
        elif category in drawer_categories.values():
            entry.update({"target": "cabinet", "layer": layer})
            if spot.get("handover"):
                entry["handover"] = spot["handover"]
            if spot.get("pick_yaws"):
                entry["pick_yaws"] = spot["pick_yaws"]
            if spot.get("no_nominal"):
                entry["no_nominal"] = True
            objects.append(entry)
            tasks[layer].append(asset)
        else:
            entry["z"] = TABLE_Z
            distractors.append(entry)
    if not objects:
        raise RuntimeError(f"seed {seed}: no task object fits the table")
    categories = {**{o["asset"]: category_of(o["asset"]) for o in objects},
                  **{o["asset"]: category_of(o["asset"]) for o in distractors},
                  **{c["asset"]: drawer_categories[c["layer"]] for c in []}}
    if extras:
        raise SystemExit("every prop is in the category pools now; --extras is gone")
    cx, cy = storage["cabinet"]["xy"]
    drawer_contents = []
    for layer in LAYERS:
        floor = TABLE_Z + handle_z(storage, layer) - 0.030
        drawer_contents.append({"asset": contents[layer], "layer": layer,
                                "xy": [round(cx + CONTENT_DX, 4), round(cy + CONTENT_DY, 4)],
                                "z": round(floor + CONTENT_DZ, 4)})
    layout = {
        "name": f"tidy6x_s{seed}" + ("_x" if extras else ""),
        "storage": storage,
        "objects": objects,
        "distractors": distractors,
        "drawer_contents": drawer_contents,
        "categories": {**categories,
                       **{c["asset"]: drawer_categories[c["layer"]] for c in drawer_contents}},
        "drawer_categories": drawer_categories,
        "tasks": [{"layer": layer, "objects": tasks[layer]} for layer in LAYERS],
        "visual": g2.visual_block(seed),
    }
    load_layout(layout)
    return layout


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int)
    parser.add_argument("--seeds", help="comma separated seeds; one layout per seed")
    parser.add_argument("--out", help="path to write; the default is layouts_v6/<name>.json")
    parser.add_argument("--no-handovers", action="store_true",
                        help="keep every object on the cabinet's own half of the table")
    parser.add_argument("--attempts", type=int, default=PLACE_ATTEMPTS,
                        help="restarts of the placement search; more of them fit more objects "
                             "on the table, at the cost of the layouts that were collected "
                             "with the default")
    parser.add_argument("--extras", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else [args.seed]
    if any(s is None for s in seeds):
        raise SystemExit("--seed or --seeds is required")
    OUT_DIR.mkdir(exist_ok=True)
    for seed in seeds:
        layout = build(seed, extras=args.extras, attempts=args.attempts,
                       handovers=not args.no_handovers)
        path = Path(args.out) if args.out and len(seeds) == 1 else OUT_DIR / f'{layout["name"]}.json'
        path.write_text(json.dumps(layout, ensure_ascii=False, indent=1) + "\n")
        print(f'== {layout["name"]} seed={seed} cabinet {layout["storage"]["cabinet"]["xy"]}')
        for task in layout["tasks"]:
            content = next(c["asset"] for c in layout["drawer_contents"] if c["layer"] == task["layer"])
            print(f'  {task["layer"]:6s} drawer holds {content} ({layout["drawer_categories"][task["layer"]]})'
                  f' -> place: {task["objects"] or "none (look and close)"}')
        print(f'  distractors: {[o["asset"] for o in layout["distractors"]]}')
        print("WROTE", path)


if __name__ == "__main__":
    main()
