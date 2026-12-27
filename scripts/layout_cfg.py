"""Layout description for the tidying tasks: storage fixtures and scattered objects.

A layout is a JSON file in ``layouts/`` (or an explicit path):

    {"name": "wall_a",
     "storage": {"cabinet": {"xy": [0.53, -0.20], "yaw_deg": 180},
                 "bin": {"xy": [0.58, 0.40]},
                 "rack": {"xy": [0.56, 0.22]}},
     "objects": [{"asset": "medicine_bottle_amber", "xy": [0.26, 0.14], "target": "bin"}]}

``flow_waypoints`` expands a layout into the gripper-centre targets of one task flow so
that the working arm can be chosen by reachability before any physics runs.
``tidy_tasks`` lists every object of the layout with the storage task that tidies it;
``curobo_tasks2.py --tidy`` runs those tasks one after another in a single episode.
"""
import json
from pathlib import Path

import numpy as np

LAYOUT_DIR = Path(__file__).resolve().parents[1] / "layouts"
TABLE_Z = 0.80
# Handle heights in the cabinet asset, measured from the bottom of its body. The real
# cabinet stands on four corner feet the asset does not model, so on the table every
# handle sits CAB_FEET higher; handle_z() gives the height above the table.
# The cabinet asset has no feet: the environment carries its body this far above the table
# on four corner pads. Measured on the real cabinet, the handle balls sit 60 / 145 / 230 mm
# above the table, which is the asset's own 54.7 / 140.0 / 227.3 mm plus 5 mm.
CAB_FEET = 0.005
CAB_BODY_BOTTOM = 0.0      # the bottom plate of the body collider sits on the asset origin
SLOT_Z = {"bottom": 0.0547, "mid": 0.1400, "top": 0.2273}


def handle_z(storage, layer):
    """Height of a drawer handle above the table for the cabinet `storage` places."""
    return SLOT_Z[layer] + float(storage["cabinet"].get("feet_m", CAB_FEET))
HANDLE_DX = 0.132      # handle ball in front of the cabinet origin
STEM_DX = 0.0055       # ball stem behind the ball centre
PANEL_DX = 0.107       # inner face of a drawer front panel, in front of the cabinet origin
FACE_DX = 0.105        # cabinet front face
HANDLE_TIP_DX = 0.1435  # front of the handle ball
FINGERTIP_FWD = 0.0383  # fingertip contact face ahead of the gripper centre
# The outer face of a drawer front panel, and the gripper centre with the fingertips
# resting on it: the episode closes a drawer with the gripper open, pushing the panel
# beside the handle instead of clamping the ball.
PANEL_FACE_DX = PANEL_DX + 0.014
PUSH_PANEL_DX = PANEL_FACE_DX + FINGERTIP_FWD
PUSH_OPEN_W = 0.10     # the gripper stays this wide open while it pushes a drawer shut
DRAWER_TRAVEL = 0.16   # drawer joint upper limit
CABINET_HALF_WIDTH = 0.13
PEG_DX = 0.055         # near peg in front of the rack origin
CLEAR_DY = 0.23        # sideways clearance from the cabinet centre while its drawer is open
PULL_NOMINAL = 0.13    # drawer travel the episode pulls to and the reachability probe assumes
# The open hand lifts this far off the handle before it swings sideways out of the open
# drawer's way, and the push waits at least this high above the table until it is in front
# of the cabinet: both keep the hand's underside above everything still standing there.
HANDLE_CLEAR_LIFT = 0.09
PUSH_APPROACH_MIN_Z = TABLE_Z + 0.16
PUSH_STANDOFF_DX = 0.065   # the push approach waits this far in front of the push start
ROLL_XY = (0.35, 0.16)  # default wrist-roll station of the mugrack flow (x, |y|)
SCENARIO_TARGET = {"trash": "bin", "drawer": "cabinet", "mugrack": "rack"}
LIFT_Z = {"trash": 0.20, "drawer": 0.22, "mugrack": 0.24}
# Every tabletop object fits in this radius, and each fixture in this half footprint.
OBJECT_RADIUS = 0.04
FIXTURE_FOOTPRINT = {"cabinet": (0.105, 0.13), "bin": (0.08, 0.08), "rack": (0.09, 0.045)}


def object_radius(asset):
    """The room one object needs around its centre; never less than the common radius.

    A prop larger than the common radius records its own in ASSETS, so the lint and the
    generators keep clear of it by its real size.
    """
    return max(OBJECT_RADIUS, ASSETS.get(asset, {}).get("radius", 0.0))
# Between two tasks an arm parks high above its own side of the table: the low home pose
# cannot be reached from a fixture in a straight joint move without sweeping over the
# objects that are still waiting to be tidied.
PARK_XY = {"left": (0.30, 0.25), "right": (0.30, -0.25)}
PARK_Z = TABLE_Z + 0.35
# Physically validated grasp parameters per asset. ``drawer_layers`` lists the cabinet
# drawers the asset fits in. ``grasp`` "tilt" holds the object with the fingers angled
# down (planner candidate 2): with the level gripper the pads ride above anything shorter
# than ~45 mm, and its 56 mm tall finger base cannot get over a drawer front panel.
# ``grasp_dx`` is how far behind the object centre the gripper centre stops and ``top`` is
# the height of the asset standing on the table.
# The three mugs share one geometry and differ only in colour.
MUG = {"prim": "/mug_link", "prop": "Mug", "grasp_z": 0.055, "close_w": 0.078, "top": 0.088}
MUGS = ("mug_blue", "mug_cream", "mug_pink")
ASSETS = {
    "medicine_bottle_amber": {"file": "medicine_bottle_amber/medicine_bottle_amber.usda",
                              "prim": "/bottle_link", "prop": "Bottle",
                              "grasp": "tilt", "grasp_z": 0.038, "grasp_dx": 0.008,
                              "close_w": 0.030, "top": 0.052, "radius": 0.018,
                              "drawer_layers": ("top", "mid", "bottom")},
    "mug_blue": {"file": "mug_blue/mug_blue.usda", **MUG},
    "mug_cream": {"file": "mug_cream/mug_cream.usda", **MUG},
    "mug_pink": {"file": "mug_pink/mug_pink.usda", **MUG},
    "earbuds_case": {"file": "earbuds_case/earbuds_case.usda", "prim": "/case_link",
                     "prop": "Case", "grasp": "tilt", "grasp_z": 0.038, "grasp_dx": 0.018,
                     "close_w": 0.036, "top": 0.022,
                     "drawer_layers": ("top", "mid", "bottom")},
    "lipstick": {"file": "lipstick/lipstick.usda", "prim": "/lipstick_link",
                 "prop": "Lipstick", "grasp": "tilt", "grasp_z": 0.038, "grasp_dx": 0.018,
                 "close_w": 0.015, "axis": "x", "top": 0.020,
                 "drawer_layers": ("top", "mid", "bottom")},
    "cap_red": {"file": "cap_red/cap_red.usda", "prim": "/cap_link", "prop": "CapRed",
                "grasp": "tilt", "grasp_z": 0.038, "grasp_dx": 0.018, "close_w": 0.026,
                "top": 0.015},
    "cap_green": {"file": "cap_green/cap_green.usda", "prim": "/cap_link", "prop": "CapGreen",
                  "grasp": "tilt", "grasp_z": 0.038, "grasp_dx": 0.018, "close_w": 0.026,
                  "top": 0.015},
    "eraser": {"file": "eraser/eraser.usda", "prim": "/eraser_link", "prop": "Eraser",
               "grasp": "tilt", "grasp_z": 0.038, "grasp_dx": 0.018, "close_w": 0.017,
               "axis": "x", "top": 0.012},
    # Second batch of drawer props, built by scripts/build_table_props_v2.py. They take the
    # same tilted grasp as the earbuds case: with grasp_dx 0.018 the part of the pads that
    # reaches below the top of the object spans its middle (x -0.021..+0.016 m for the
    # flattest one, the earbuds case -0.024..+0.016), and close_w is the width of the
    # collider the pads squeeze there less the 6 mm of interference the props above use.
    "computer_mouse": {"file": "computer_mouse/computer_mouse.usda", "prim": "/mouse_link",
                       "prop": "Mouse", "grasp": "tilt", "grasp_z": 0.038, "grasp_dx": 0.018,
                       "close_w": 0.032, "top": 0.030,
                       "drawer_layers": ("top", "mid", "bottom")},
    "stapler": {"file": "stapler/stapler.usda", "prim": "/stapler_link", "prop": "Stapler",
                "grasp": "tilt", "grasp_z": 0.038, "grasp_dx": 0.018, "close_w": 0.023,
                "top": 0.032, "drawer_layers": ("top", "mid", "bottom")},
    "tape_roll": {"file": "tape_roll/tape_roll.usda", "prim": "/tape_link", "prop": "TapeRoll",
                  "grasp": "tilt", "grasp_z": 0.038, "grasp_dx": 0.018, "close_w": 0.040,
                  "top": 0.021, "drawer_layers": ("top", "mid", "bottom")},
    "battery_box": {"file": "battery_box/battery_box.usda", "prim": "/battery_link",
                    "prop": "BatteryBox", "grasp": "tilt", "grasp_z": 0.038, "grasp_dx": 0.018,
                    "close_w": 0.026, "top": 0.019,
                    "drawer_layers": ("top", "mid", "bottom")},
    # Third batch of drawer props, built by scripts/build_table_props_v3.py from the
    # photographs. They take the same tilted grasp, so they reuse the 2:0.038:0.018 class
    # of the pick-reach grids, and close_w is again the collider width the pads squeeze
    # less 6 mm. The two long ones (100 mm stapler, 90 mm mouse) stay out of the mid
    # drawer: its tray plate is only 95 x 62 mm, so they would overhang it.
    "stapler_blue": {"file": "stapler_blue/stapler_blue.usda", "prim": "/stapler_link",
                     "prop": "StaplerBlue", "grasp": "tilt", "grasp_z": 0.038,
                     "grasp_dx": 0.018, "close_w": 0.039, "top": 0.045,
                     "drawer_layers": ("top", "bottom")},
    "eraser_2b": {"file": "eraser_2b/eraser_2b.usda", "prim": "/eraser_link",
                  "prop": "Eraser2B", "grasp": "tilt", "grasp_z": 0.038, "grasp_dx": 0.018,
                  "close_w": 0.017, "axis": "x", "top": 0.012,
                  "drawer_layers": ("top", "mid", "bottom")},
    "mouse_black": {"file": "mouse_black/mouse_black.usda", "prim": "/mouse_link",
                    "prop": "MouseBlack", "grasp": "tilt", "grasp_z": 0.038,
                    "grasp_dx": 0.018, "close_w": 0.052, "top": 0.035,
                    "drawer_layers": ("top", "bottom")},
    "lip_balm": {"file": "lip_balm/lip_balm.usda", "prim": "/lip_balm_link",
                 "prop": "LipBalm", "grasp": "tilt", "grasp_z": 0.038, "grasp_dx": 0.018,
                 "close_w": 0.016, "axis": "x", "top": 0.021,
                 "drawer_layers": ("top", "bottom")},
    # Fourth batch, modelled from photographs by build_table_props_v4.py. Only the tissue
    # pack can be worked on: the bottle and the tube stand taller than a drawer cavity is
    # high, and the 4.5 mm drive lies below the lowest the tilted fingers reach.
    # Laid down by build_table_props_v6.py, so they fit a drawer lying, with their
    # cross-sections scaled down to stand under 48 mm. All three stay out of the top
    # drawer: carried that high, the hand's approach into it is out of reach.
    "iodine_bottle": {"file": "iodine_bottle/iodine_bottle.usda", "prim": "/iodine_link",
                      "prop": "IodineBottle", "grasp": "tilt", "grasp_z": 0.038,
                      "grasp_dx": 0.018, "close_w": 0.041, "axis": "x", "top": 0.047,
                      "radius": 0.055, "drawer_layers": ("mid", "bottom")},
    "hand_cream_tube": {"file": "hand_cream_tube/hand_cream_tube.usda", "prim": "/tube_link",
                        "prop": "HandCreamTube", "grasp": "tilt", "grasp_z": 0.038,
                        "grasp_dx": 0.018, "close_w": 0.042, "axis": "x", "top": 0.027,
                        "radius": 0.054, "drawer_layers": ("mid", "bottom")},
    # Both drives are modelled 12 mm thick, the height the tilted fingers were validated on
    # (the eraser); the real ones are 4.5 and 10 mm, which lie below their reach.
    "usb_drive": {"file": "usb_drive/usb_drive.usda", "prim": "/usb_link", "prop": "UsbDrive",
                  "grasp": "tilt", "grasp_z": 0.038, "grasp_dx": 0.018, "close_w": 0.006,
                  "top": 0.012, "radius": 0.021,
                  "drawer_layers": ("top", "mid", "bottom")},
    "tissue_pack": {"file": "tissue_pack/tissue_pack.usda", "prim": "/tissue_link",
                    "prop": "TissuePack", "grasp": "tilt", "grasp_z": 0.038, "grasp_dx": 0.018,
                    "close_w": 0.054, "top": 0.020, "radius": 0.047,
                    "drawer_layers": ("top", "mid", "bottom")},
    # Fifth batch (build_table_props_v5.py). None of the three can be worked on: at 8 mm the
    # drive lies below the lowest the tilted fingers reach, the glue stick is too long for a
    # drawer and the bottle too tall.
    "usb_white": {"file": "usb_white/usb_white.usda", "prim": "/usb_white_link",
                  "prop": "UsbWhite", "grasp": "tilt", "grasp_z": 0.038, "grasp_dx": 0.018,
                  "close_w": 0.012, "top": 0.012, "radius": 0.034,
                  "drawer_layers": ("top", "mid", "bottom")},
    "glue_stick": {"file": "glue_stick/glue_stick.usda", "prim": "/glue_link",
                   "prop": "GlueStick", "grasp": "tilt", "grasp_z": 0.038,
                   "grasp_dx": 0.018, "close_w": 0.009, "axis": "x", "top": 0.015,
                   "radius": 0.048, "drawer_layers": ("top", "mid", "bottom")},
    "medicine_bottle_white": {"file": "medicine_bottle_white/medicine_bottle_white.usda",
                              "prim": "/medicine_white_link", "prop": "MedicineWhite",
                              "grasp": "tilt", "grasp_z": 0.038, "grasp_dx": 0.018,
                              "close_w": 0.030, "axis": "x", "top": 0.037, "radius": 0.042,
                              "drawer_layers": ("mid", "bottom")},
}
# The hand holds a drawer handle level: it is this wide, reaches this far below the handle
# centre, and spans this far behind and ahead of the gripper centre.
HAND_HALF_WIDTH = 0.06
HAND_DROP = 0.045
HAND_BACK = 0.16
HAND_FRONT = 0.04
# Where an object is set down in each drawer, relative to the centre of the exposed cavity:
# (world y offset from the cabinet centre, surface height above the drawer floor, hover
# height above the release pose). The asset's mid drawer ships with a tray plate and three
# boxes, which the scene switches off (deactivate_drawer_tray), so every drawer takes its
# object on its own floor. The hover only has to clear the top of the open drawer's own front panel
# on the way in: in this column the fingertips stay in front of the closed drawers' handles,
# and a taller hover puts the mid-layer transfer out of the working arm's reach.
DRAWER_PLACE = {"top": (-0.03, 0.0, 0.10), "mid": (-0.035, 0.0, 0.08), "bottom": (-0.045, 0.0, 0.13)}
# Every drawer takes its object a little to one side of the cabinet centre, which leaves
# the other side free for the object a drawer may already hold (v6) and keeps the hand
# that pushes the drawer shut clear of it.
# Real-robot feedback on the drawer placement: the hand clipped the drawer's side wall when it
# entered too low, and the handle of the drawer above when it went in too far. The entry
# therefore starts higher (most for the top drawer) and stops short of those handles; only at
# the placement height does it advance to the placement spot, and the retreat lifts well clear
# before it leaves sideways.
ENTRY_LIFT = {"top": 0.05, "mid": 0.02, "bottom": 0.01}
ENTRY_SETBACK = 0.02      # the traverse stops this far short of the placement spot
RETREAT_LIFT = 0.06
# Half of each drawer asset's longest horizontal side, metres: how far it can stick out ahead
# of the hand when it is carried into a drawer.
HALF_EXTENT = {
    "battery_box": 0.029, "computer_mouse": 0.033, "earbuds_case": 0.030, "eraser_2b": 0.021,
    "lip_balm": 0.039, "lipstick": 0.036, "medicine_bottle_amber": 0.018, "mouse_black": 0.045,
    "stapler": 0.034, "stapler_blue": 0.050, "tape_roll": 0.023,
    "usb_drive": 0.0195, "tissue_pack": 0.036, "usb_white": 0.033,
    "iodine_bottle": 0.049, "hand_cream_tube": 0.048, "medicine_bottle_white": 0.038,
    "glue_stick": 0.048,
}


def entry_setback(obj):
    """How far short of the placement spot the hand stops while it crosses into the drawer.

    A long object sticks out ahead of the hand, so it needs more room in front of the handles
    of the drawers above it.
    """
    return ENTRY_SETBACK + max(0.0, HALF_EXTENT.get(obj.get("asset", ""), 0.03) - 0.03)


# The cabinet asset's middle drawer ships with a tray plate and three boxes standing on its
# floor. The task wants three identical drawers, so they are switched off when the cabinet is
# added to the scene; the sizes identify them, the drawer shell has none of them.
TRAY_BOX_SIZES = ((0.094, 0.062, 0.012), (0.054, 0.042, 0.026),
                  (0.050, 0.040, 0.022), (0.046, 0.046, 0.020))


def deactivate_drawer_tray(stage, cabinet_path="/World/Cabinet"):
    """Switch off the tray plate and the three boxes in the cabinet's middle drawer."""
    from pxr import Usd, UsdGeom
    drawer = stage.GetPrimAtPath(f"{cabinet_path}/Geometry/base_link/drawer2_link")
    if not drawer:
        return 0
    bbox = UsdGeom.BBoxCache(0, ["default", "render", "proxy", "guide"])
    switched = 0
    for prim in list(Usd.PrimRange(drawer)):
        if not (prim.IsA(UsdGeom.Mesh) or prim.IsA(UsdGeom.Cube)):
            continue
        box = bbox.ComputeWorldBound(prim).ComputeAlignedRange()
        size = tuple(round(float(box.GetMax()[i] - box.GetMin()[i]), 3) for i in range(3))
        if any(all(abs(a - b) <= 0.003 for a, b in zip(size, want)) for want in TRAY_BOX_SIZES):
            prim.SetActive(False)
            switched += 1
    return switched
# The closed drawers above an open one overhang its cavity, front panel and handle ball
# included, so the object comes straight down in the column between the open drawer's own
# panel and their balls instead of in the middle of the cavity.
COLUMN_DEPTH = 0.5 * (FACE_DX - HANDLE_TIP_DX)
# The tilted hand reaches this far behind its gripper centre (measured on the finger
# collision meshes), so the centre of a drawer placement has to stay that far in front of
# the inner face of the open drawer's own front panel.
HAND_REAR = 0.0422
PLACE_MARGIN = 0.006


def drawer_place(obj, layer):
    """(extra depth, y offset, surface height, hover) of one object's placement in a drawer."""
    dy, dz, hover = DRAWER_PLACE[layer]
    if layer != "top":
        return COLUMN_DEPTH, dy, dz, hover
    if obj.get("grasp") == "tilt":
        # The tilted hand reaches further behind its centre and tops out lower than the
        # level one, so the object goes deeper in the cavity and the top drawer is
        # approached with a lower hover.
        return 0.02, dy, dz, 0.05
    return 0.0, dy, dz, hover


def drawer_place_x(obj, layer, pull, cabinet_x):
    """World x of an object's centre when it is set down in a drawer pulled open by `pull`."""
    depth = drawer_place(obj, layer)[0]
    panel = cabinet_x - PANEL_DX - pull       # inner face of the open drawer's front panel
    x = 0.5 * (panel + cabinet_x - FACE_DX) + depth
    if obj.get("grasp") == "tilt":
        x = max(x, panel + HAND_REAR + PLACE_MARGIN + obj.get("grasp_dx", 0.015))
    return x


def check_layout(layout):
    """Reject a layout that cannot work before any physics runs.

    An object is lifted straight up from where it spawned, so it must not spawn under the
    footprint of its own open drawer; nothing may spawn inside a fixture or on top of
    another object either, and a drawer takes a single object. The hand also sweeps the
    table in front of the cabinet while it pulls and pushes a drawer handle, so whatever
    is still on the table then has to stand out of its way.
    """
    for i, obj in enumerate(layout["objects"]):
        x, y = (float(v) for v in obj["xy"])
        radius = object_radius(obj["asset"])
        handover = obj.get("handover")
        if handover is not None and ("xy" not in handover
                                     or not ("yaws" in handover or "heading" in handover)):
            raise ValueError(f"{obj['asset']} handover needs xy and yaws and/or heading: {handover}")
        for key, (hx, hy) in FIXTURE_FOOTPRINT.items():
            if key not in layout["storage"]:
                continue
            fx, fy = fixture_xy(layout, key)
            if abs(x - fx) < hx + radius and abs(y - fy) < hy + radius:
                raise ValueError(f"{obj['asset']} at {obj['xy']} spawns inside the {key}")
        if obj["target"] == "cabinet":
            cx, cy = fixture_xy(layout, "cabinet")
            limit = cx - HANDLE_TIP_DX - PULL_NOMINAL - radius
            if abs(y - cy) < CABINET_HALF_WIDTH + radius and x > limit:
                raise ValueError(f"{obj['asset']} at {obj['xy']} spawns under its own open drawer; "
                                 f"put it at x < {limit:.3f} or outside |y - {cy}| < "
                                 f"{CABINET_HALF_WIDTH + radius}")
        for other in layout["objects"][i + 1:]:
            ox, oy = (float(v) for v in other["xy"])
            if np.hypot(x - ox, y - oy) < radius + object_radius(other["asset"]):
                raise ValueError(f"{obj['asset']} and {other['asset']} spawn on top of each other")
            # Every layer has a single set-down spot, so a second object would land on the first.
            if obj["target"] == "cabinet" and other["target"] == "cabinet" \
                    and other["layer"] == obj["layer"]:
                raise ValueError(f"{obj['asset']} and {other['asset']} both go into the "
                                 f"{obj['layer']} drawer; a drawer takes one object")

    cx, cy = fixture_xy(layout, "cabinet")
    grip_x = cx - HANDLE_DX + STEM_DX - 0.04      # gripper centre on the closed handle
    # The push waits in front of the open drawer before it descends onto the panel, which
    # is the farthest back the hand gets.
    push_wait_x = cx - PUSH_PANEL_DX - PULL_NOMINAL - 0.03 - PUSH_STANDOFF_DX
    for i, obj in enumerate(layout["objects"]):
        if obj["target"] != "cabinet":
            continue
        underside = handle_z(layout["storage"], obj["layer"]) - HAND_DROP
        for other in layout["objects"][i:]:
            x, y = (float(v) for v in other["xy"])
            top = ASSETS[other["asset"]]["top"]
            other_radius = object_radius(other["asset"])
            if top > underside:
                if (abs(y - cy) < HAND_HALF_WIDTH + other_radius
                        and min(grip_x - PULL_NOMINAL, push_wait_x) - HAND_BACK < x < grip_x + HAND_FRONT):
                    raise ValueError(f"{other['asset']} at {other['xy']} stands in the path of the hand "
                                     f"on the {obj['layer']} drawer handle")
            if top > underside + HANDLE_CLEAR_LIFT:
                if (abs(y - cy) < CLEAR_DY + HAND_HALF_WIDTH + other_radius
                        and x < grip_x - PULL_NOMINAL + HAND_FRONT):
                    raise ValueError(f"{other['asset']} at {other['xy']} stands where the hand swings "
                                     f"clear of the {obj['layer']} drawer")


def load_layout(source):
    """Read a layout from a name, a path, or an already parsed dict."""
    if isinstance(source, dict):
        layout = json.loads(json.dumps(source))
    else:
        path = Path(source).expanduser()
        if not path.exists():
            path = LAYOUT_DIR / (path.name if path.suffix else path.name + ".json")
        layout = json.loads(path.read_text())
        layout.setdefault("name", path.stem)
    for key in layout["storage"]:
        layout["storage"][key].setdefault("yaw_deg", 180.0 if key == "cabinet" else 0.0)
    layout["storage"]["cabinet"].setdefault("feet_m", CAB_FEET)
    for obj in layout["objects"]:
        if obj["target"] not in SCENARIO_TARGET.values():
            raise ValueError(f"object target must be a storage fixture: {obj}")
        if obj["asset"] not in ASSETS:
            raise ValueError(f"unknown asset {obj['asset']}")
        obj.setdefault("yaw_deg", 0.0)
        obj.setdefault("layer", "top")
    check_layout(layout)
    return layout


def fixture_xy(layout, key):
    return tuple(float(v) for v in layout["storage"][key]["xy"])


def scenario_object(layout, scenario):
    """The object a scenario tidies: the one whose target is the scenario's fixture."""
    target = SCENARIO_TARGET[scenario]
    matches = [o for o in layout["objects"] if o["target"] == target]
    if len(matches) != 1:
        raise ValueError(f"layout {layout.get('name')} needs exactly one object targeting "
                         f"{target}, found {len(matches)}")
    return {**ASSETS[matches[0]["asset"]], **matches[0]}


def tidy_tasks(layout):
    """[(object, scenario, layer)] for every object, in the order the layout lists them."""
    tasks = []
    for entry in layout["objects"]:
        obj = {**ASSETS[entry["asset"]], **entry}
        scenario = next(k for k, v in SCENARIO_TARGET.items() if v == obj["target"])
        layer = obj["layer"] if scenario == "drawer" else "top"
        if scenario == "drawer" and layer not in obj["drawer_layers"]:
            raise ValueError(f"{obj['asset']} does not fit the {layer} drawer; usable layers: "
                             f"{', '.join(obj['drawer_layers'])}")
        tasks.append((obj, scenario, layer))
    return tasks


def park_xyz(side):
    """Gripper-centre target an arm parks at between two tasks."""
    x, y = PARK_XY[side]
    return (x, y, PARK_Z)


def roll_station(obj, side):
    """Where the mugrack flow rolls the wrist 180 degrees (level gripper, lift height)."""
    sgn = 1.0 if side == "left" else -1.0
    rx, ry = obj.get("roll_xy", (ROLL_XY[0], sgn * ROLL_XY[1]))
    return (float(rx), float(ry), TABLE_Z + LIFT_Z["mugrack"])


def flow_waypoints(layout, scenario, layer, side, obj=None):
    """Gripper-centre targets of one flow as [{"label", "xyz", "pitch", "prefer", "mode"}].

    `pitch` 0 is the level gripper, 180 the wrist rolled upside down to seat a mug;
    `prefer` indexes the planner's wrist-orientation candidates and `mode` names the
    group they are solved in (level, tilt, rolled).
    """
    obj = obj or scenario_object(layout, scenario)
    if scenario == "drawer" and layer not in obj["drawer_layers"]:
        raise ValueError(f"{obj['asset']} does not fit the {layer} drawer; usable layers: "
                         f"{', '.join(obj['drawer_layers'])}")
    x, y = (float(v) for v in obj["xy"])
    gz = TABLE_Z + obj["grasp_z"]
    sgn = 1.0 if side == "left" else -1.0

    def level(label, xyz):
        return {"label": label, "xyz": tuple(xyz), "pitch": 0.0, "prefer": (0,), "mode": "level"}

    def tilted(label, xyz):
        return {"label": label, "xyz": tuple(xyz), "pitch": 0.0, "prefer": (2,), "mode": "tilt"}

    def rolled(label, xyz):
        return {"label": label, "xyz": tuple(xyz), "pitch": 180.0, "prefer": (5,), "mode": "rolled"}

    # Everything from the pick to the release keeps the grasp orientation.
    grip = tilted if obj.get("grasp") == "tilt" else level
    pts = [grip("standby", (x - 0.12, y, gz + 0.10)),
           grip("grasp", (x - obj.get("grasp_dx", 0.015), y, gz)),
           grip("lift", (x, y, TABLE_Z + LIFT_Z[scenario]))]
    if scenario == "trash":
        bx, by = fixture_xy(layout, "bin")
        pts += [grip("carry", (bx, by, TABLE_Z + 0.34)), grip("lower", (bx, by, TABLE_Z + 0.20)),
                grip("retreat_back", (bx - 0.10, by, TABLE_Z + 0.20)),
                grip("retreat_up", (bx - 0.10, by, TABLE_Z + 0.30))]
    elif scenario == "drawer":
        cx, cy = fixture_xy(layout, "cabinet")
        hz = TABLE_Z + handle_z(layout["storage"], layer)
        stem_x = cx - HANDLE_DX + STEM_DX
        clear_y = cy + sgn * CLEAR_DY
        _, dy, dz, hover = drawer_place(obj, layer)
        place_x = drawer_place_x(obj, layer, PULL_NOMINAL, cx) - obj.get("grasp_dx", 0.015)
        place_z = TABLE_Z + handle_z(layout["storage"], layer) - 0.030 + dz + 0.008 + obj["grasp_z"]
        push_x = cx - PUSH_PANEL_DX - PULL_NOMINAL   # gripper centre with the fingertips on the open panel
        approach_z = max(hz + 0.03, PUSH_APPROACH_MIN_Z)
        entry_x = place_x - entry_setback(obj)
        entry_z = place_z + hover + ENTRY_LIFT[layer]
        retreat_z = place_z + hover + RETREAT_LIFT
        pts += [level("handle_standby", (stem_x - 0.18, cy, hz + 0.03)),
                level("handle_descend", (stem_x - 0.04, cy, hz)),
                level("handle_pull", (stem_x - 0.04 - PULL_NOMINAL, cy, hz)),
                level("handle_clear", (stem_x - 0.09 - PULL_NOMINAL, clear_y, hz + HANDLE_CLEAR_LIFT)),
                grip("place_shift", (x, clear_y, TABLE_Z + LIFT_Z["drawer"])),
                grip("place_raise", (entry_x, clear_y, entry_z)),
                grip("place_transfer", (entry_x, cy + dy, entry_z)),
                grip("place_descend", (entry_x, cy + dy, place_z + hover)),
                grip("place_advance", (place_x, cy + dy, place_z + hover)),
                grip("place_lower", (place_x, cy + dy, place_z)),
                grip("place_retreat_up", (place_x, cy + dy, retreat_z)),
                grip("place_retreat_side", (place_x, clear_y, retreat_z)),
                level("place_home", (0.30, clear_y, TABLE_Z + 0.25)),
                level("push_approach", (push_x - PUSH_STANDOFF_DX, clear_y, approach_z)),
                level("push_standoff", (push_x - PUSH_STANDOFF_DX, cy, approach_z)),
                level("push_start", (push_x, cy, hz)),
                level("push_end", (cx - PUSH_PANEL_DX, cy, hz)),
                level("push_back", (cx - PUSH_PANEL_DX - 0.08, cy, hz))]
    else:
        rx, ry = fixture_xy(layout, "rack")
        roll = roll_station(obj, side)
        peg_x, peg_y = rx - PEG_DX - 0.015, ry
        seat_z = TABLE_Z + 0.093
        above = (peg_x, peg_y, seat_z + 0.10)
        pts += [level("roll", roll),
                rolled("carry_mid", tuple(0.5 * (a + b) for a, b in zip(roll, above))),
                rolled("carry_above", above), rolled("seat", (peg_x, peg_y, seat_z)),
                rolled("retreat_back", (peg_x - 0.07, peg_y, seat_z)),
                rolled("retreat_up", (peg_x - 0.07, peg_y, seat_z + 0.12))]
    return pts


def arm_seeds(planner, side):
    """Joint seeds for the batched reachability query: home plus one solved pose per wrist mode."""
    sgn = 1.0 if side == "left" else -1.0
    home = planner.home[side]
    seeds = {"level": [home], "tilt": [], "rolled": []}
    q, info = planner.solve(side, [0.35, sgn * 0.25, TABLE_Z + 0.25], 0.0, 0.0, home,
                            prefer=(2, 3), restrict=True)
    if info["ok"]:
        seeds["level"].append(q)
    q, info = planner.solve(side, [0.35, sgn * 0.25, TABLE_Z + 0.25], 0.0, 0.0, home,
                            prefer=(2,), restrict=True)
    if info["ok"]:
        seeds["tilt"].append(q)
    q, info = planner.solve(side, [0.35, sgn * 0.20, TABLE_Z + 0.24], 180.0, 0.0, home,
                            prefer=(5,), restrict=True)
    if info["ok"]:
        seeds["rolled"].append(q)
    return seeds


def arm_reach(planner, side, waypoints, seeds):
    """{label: reachable} for one arm; the query is batched per wrist mode."""
    result = {}
    # The episode rolls the level grasp orientation about the approach axis, which lands
    # 15 deg away from the planner's rolled candidate, so reachability uses the real one.
    rolled = np.diag([1.0, -1.0, -1.0]) @ planner._candidate_rotations(side, 0.0, 0.0)[0]
    for key in ("level", "tilt", "rolled"):
        group = [w for w in waypoints if w["mode"] == key]
        if not group:
            continue
        ok = np.zeros(len(group), dtype=bool)
        for seed in seeds[key]:
            if key == "rolled":
                ok |= planner.reachable(side, [w["xyz"] for w in group], 180.0, 0.0, seed,
                                        rotation=rolled)
            else:
                ok |= planner.reachable(side, [w["xyz"] for w in group], group[0]["pitch"], 0.0, seed,
                                        prefer=group[0]["prefer"], restrict=True)
        result.update({w["label"]: bool(o) for w, o in zip(group, ok)})
    return result


def choose_arm(planner, layout, scenario, layer, obj=None):
    """Pick the arm that reaches every gripper target of the flow.

    Returns (side, {side: {label: reachable}}). When both arms reach everything the one
    on the fixture's side of the table wins; when neither does, the arm with the most
    reachable targets is returned and the task itself reports the failing waypoint.
    """
    report = {s: arm_reach(planner, s, flow_waypoints(layout, scenario, layer, s, obj),
                           arm_seeds(planner, s)) for s in ("left", "right")}
    preferred = "left" if fixture_xy(layout, SCENARIO_TARGET[scenario])[1] >= 0 else "right"
    order = [preferred, "right" if preferred == "left" else "left"]
    side = next((s for s in order if all(report[s].values())),
                max(order, key=lambda s: sum(report[s].values())))
    return side, report
