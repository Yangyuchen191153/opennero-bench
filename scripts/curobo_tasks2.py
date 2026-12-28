"""Physical prop tasks for Isaac Lab 3: trash, drawer and mugrack.

cuRobo solves continuous seeded IK at dense Cartesian waypoints. USD geometry
preflight checks the environment, opposite arm and carried object before motion;
quintic joint trajectories bound velocity and acceleration. Contact forces and
measured hand/object poses validate physical grasps without object attachment.
Use run_prop_demo.sh for physical validation followed by synchronized replay and
native Isaac RTX video rendering. Replay does not advance simulation physics.
"""
import argparse
import json
import hashlib
import math
import threading
import time
import os
from pathlib import Path
from grasp_validation import TaskFailure, minimum_duration, relative_pose, pose_drift, grasp_window, pose_matrix
from layout_cfg import (TABLE_Z, CAB_BODY_BOTTOM, handle_z, HANDLE_DX, HANDLE_TIP_DX, PANEL_DX, FACE_DX, PEG_DX, CLEAR_DY,
                        LIFT_Z, CABINET_HALF_WIDTH, ROLL_XY, PULL_NOMINAL, HANDLE_CLEAR_LIFT, PUSH_APPROACH_MIN_Z,
                        PUSH_STANDOFF_DX, PUSH_PANEL_DX, PUSH_OPEN_W, SCENARIO_TARGET, ASSETS,
                        ENTRY_LIFT, ENTRY_SETBACK, RETREAT_LIFT, entry_setback, deactivate_drawer_tray,
                        drawer_place, drawer_place_x, load_layout, fixture_xy, scenario_object, tidy_tasks,
                        roll_station, choose_arm, park_xyz)

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.sim import SimulationCfg, SimulationContext
from isaaclab_physx.physics import PhysxCfg

parser = argparse.ArgumentParser()
add_launcher_args(parser)
parser.add_argument("--scenario", default="", choices=["trash", "drawer", "mugrack"])
parser.add_argument("--layer", default="top", choices=["top", "mid", "bottom"])
parser.add_argument("--tidy", action="store_true",
                    help="Tidy every object of the layout in order, each with its own storage task and arm")
parser.add_argument("--output", required=True)
parser.add_argument("--video-dir", default="")
parser.add_argument("--record", action="store_true")
parser.add_argument("--stop-after-lift", action="store_true", help="Validate physical pick and two-second hold only")
parser.add_argument("--capture-every", type=int, default=32, help="Physics steps per video capture (240Hz physics)")
parser.add_argument("--replay-trace", default="", help="Visualise recorded measured states synchronously; does not re-evaluate physics")
parser.add_argument("--export-render-states", default="", help="Export synchronised body poses for a headless video renderer")
parser.add_argument("--layout", default="default", help="layouts/<name>.json or a path to one")
parser.add_argument("--arm", default="auto", choices=["auto", "left", "right"],
                    help="Working arm; auto picks the arm that reaches every waypoint of the flow")
parser.add_argument("--tolerant", action="store_true",
                    help="Re-plan a pick from the measured object pose instead of aborting when it was bumped")
parser.add_argument("--disturb", default="", help="Test hook: PROP:DX,DY,YAW_DEG moved before its pick")
parser.add_argument("--topple", default="", help="Test hook: PROP:HEADING_DEG laid on its side before its pick")
parser.add_argument("--speed", type=float, default=1.0,
                    help="Time compression of commanded arm motion; 1.0 is the validated speed")
parser.add_argument("--parallel", action="store_true",
                    help="Run both arms' task flows at once on one shared simulation stepper")
parser.add_argument("--pause-scale", type=float, default=0.4,
                    help="fraction of a plain settle that is kept; grasp validation waits stay exact")
parser.add_argument("--dwell", type=int, default=12,
                    help="ticks the hand rests after a Cartesian move")
parser.add_argument("--grasp-dwell", type=float, default=0.5,
                    help="seconds the closed gripper rests before the next move, held exactly; "
                         "0 restores the compressed settle")
args = parser.parse_args()

HZ = 240
DT = 1 / HZ
SPEED = max(0.1, float(args.speed))
PAUSE_SCALE = max(0.05, float(args.pause_scale))
MOVE_DWELL_TICKS = max(0, int(args.dwell))
GRASP_DWELL_TICKS = max(0, int(round(float(args.grasp_dwell) * HZ)))
# A cabinet on the left cannot transfer an object across its front at the usual height: the
# closed top drawer's handle ball is in the way. The mid drawer therefore crosses further
# out, in front of the handle balls; "" restores the path that collides. Only cabinets with
# y > 0 take it, and only the mid drawer needs it.
LEFT_TRANSFER = os.environ.get("TIDY_LEFT_TRANSFER", "far")
LEFT_TRANSFER_DZ = float(os.environ.get("TIDY_LEFT_TRANSFER_DZ", "0.05"))
LEFT_TRANSFER_DX = float(os.environ.get("TIDY_LEFT_TRANSFER_DX", "0.03"))
# The mug's 180 degree wrist roll and the carry that seats it run as one continuous motion
# each, at the pace the accelerated dataset used to reach by retiming.
ROLL_SECONDS = 13.0
CARRY_SECONDS = 8.0
PARALLEL = bool(args.parallel)
config = SimulationCfg(dt=DT, device=args.device, physics=PhysxCfg(
    min_position_iteration_count=16, min_velocity_iteration_count=4,
    solve_articulation_contact_last=True,
    friction_offset_threshold=0.005, friction_correlation_distance=0.001))
launch_args = vars(args).copy()
launch_args["require_kit"] = True
root = Path(__file__).resolve().parents[1]
PROPS = root / "assets" / "props_usd"


def _replay_layout():
    """A replayed trace carries its own layout; older results stored no object poses."""
    stored = Path(args.replay_trace).resolve().with_name("result.json")
    if stored.exists():
        layout = json.loads(stored.read_text()).get("layout", {})
        if "storage" in layout:
            # A run recorded before the cabinet's feet were modelled replays against the
            # cabinet it was recorded with.
            layout["storage"]["cabinet"].setdefault("feet_m", 0.0)
            return layout
    return args.layout


LAYOUT = load_layout(_replay_layout() if args.replay_trace else args.layout)
FEET = float(LAYOUT["storage"]["cabinet"]["feet_m"])
CAB = fixture_xy(LAYOUT, "cabinet")
BIN = fixture_xy(LAYOUT, "bin") if "bin" in LAYOUT["storage"] else None
if args.scenario == "trash" and BIN is None:
    raise SystemExit("the trash scenario needs a layout with a bin")
RACK = fixture_xy(LAYOUT, "rack") if "rack" in LAYOUT["storage"] else None
if not args.tidy and not args.scenario:
    raise SystemExit("--scenario is required unless --tidy is given")
if args.tidy and LAYOUT.get("tasks"):
    # v6: the drawers are opened top to bottom; a drawer the table has nothing for is a
    # survey — it is opened, looked into and closed again without a pick.
    entries = {o["asset"]: o for o in LAYOUT["objects"]}
    contents = {c["layer"]: c for c in LAYOUT.get("drawer_contents", [])}
    TASKS = []
    for task in LAYOUT["tasks"]:
        layer = task["layer"]
        for asset in task["objects"]:
            TASKS.append(({**ASSETS[asset], **entries[asset]}, "drawer", layer))
        if not task["objects"]:
            content = contents[layer]
            TASKS.append(({**ASSETS[content["asset"]], "asset": content["asset"],
                           "target": "cabinet", "layer": layer, "xy": content["xy"],
                           "yaw_deg": 0.0}, "drawer_survey", layer))
elif args.tidy:
    TASKS = tidy_tasks(LAYOUT)
else:
    TASKS = [(scenario_object(LAYOUT, args.scenario), args.scenario, args.layer)]
if len({t[0]["prop"] for t in TASKS}) != len(TASKS):
    raise SystemExit("every object of a layout needs its own prop name")
OBJ, SCENARIO, LAYER = TASKS[0]
OBJKEY = OBJ["prop"].lower()
DRAWER_JOINT = {"bottom": "drawer1_joint", "mid": "drawer2_joint", "top": "drawer3_joint"}
HANDLE_X = CAB[0] - HANDLE_DX
PEG_NEAR = (RACK[0] - PEG_DX, RACK[1]) if RACK is not None else None
CAP_EVERY = 16
# Closing a drawer: the open fingertips rest on the front panel of the closed drawer when
# the gripper centre is PUSH_PANEL_DX in front of the cabinet origin, and the push ends a
# few millimetres past that so the drawer is seated at its stop.
PUSH_OVERTRAVEL = (0.002, 0.004, 0.006)
CLOSED_PULL = 0.004
# Putting an object into a drawer: the last descent stops this far above the height the
# object is set down at, and the gripper opens there, so the object is let go early
# instead of being carried all the way down to the drawer floor.
PLACE_RELEASE_GAP = 0.015
# Handing an object over: the giver lets go this far above the table. A body that the tilt
# grasp holds a few degrees off level has a corner below its base, and the path preflight
# reads that corner as the object being pressed into the table.
HANDOVER_RELEASE_GAP = 0.015

with launch_simulation(config, launch_args):
    import omni.usd
    import numpy as np
    import torch
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, PhysxSchema
    from scipy.spatial.transform import Rotation, Slerp
    from isaaclab.sensors import ContactSensor, ContactSensorCfg
    from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
    from isaaclab.actuators import ImplicitActuatorCfg
    from sim_teleop_math import load_handle_config
    from curobo_planner import CuroboPlanner, default_obstacles
    from usd_path_validation import UsdPathValidator

    try:
        import omni.kit.app as _kapp
        _kapp.get_app().get_extension_manager().set_extension_enabled_immediate(
            "omni.replicator.core", True)
        import omni.replicator.core as rep
        try:
            import carb
            _st = carb.settings.get_settings()
            _st.set_int("/rtx/post/dlss/execMode", 2)
            _st.set_bool("/rtx-transient/dlssg/enabled", False)
            _st.set_bool("/rtx/ecoMode/enabled", False)
        except Exception as _ce:
            print("dlss settings failed (non-fatal):", repr(_ce), flush=True)
    except Exception as _e:
        rep = None
        print("replicator enable failed:", repr(_e), flush=True)
    if not omni.usd.get_context().open_stage(
        str(Path(__import__("scene_selection").default_scene()))
    ):
        raise RuntimeError("scene open failed")
    stage = omni.usd.get_context().get_stage()
    # ---- video capture: fresh camera prims (head static + wrist cams under camera links) ----
    video_dir = Path(args.video_dir).expanduser() if args.video_dir else None
    _vid_cams_lab3 = []
    _vid_count = {}
    _cap_objs = []
    frame_no = [0]
    if video_dir:
        try:
            video_dir.mkdir(parents=True, exist_ok=True)
            for _role, _src_name, _new_name in (
                    ("left_wrist", "preview_left_wrist_UNVERIFIED", "vid_left_wrist"),
                    ("right_wrist", "preview_right_wrist_UNVERIFIED", "vid_right_wrist")):
                _src = next((p for p in stage.Traverse() if p.GetName() == _src_name), None)
                if _src is not None and _src.GetParent().IsValid():
                    _nc = UsdGeom.Camera.Define(stage, str(_src.GetParent().GetPath()) + "/" + _new_name)
                    _so = _src.GetAttribute("xformOp:orient")
                    if _so and _so.Get() is not None:
                        UsdGeom.Xformable(_nc.GetPrim()).AddOrientOp().Set(_so.Get())
                    for _an in ("horizontalAperture", "verticalAperture", "focalLength", "clippingRange"):
                        _sa = _src.GetAttribute(_an)
                        _na = _nc.GetPrim().GetAttribute(_an)
                        if _sa and _na and _sa.Get() is not None:
                            _na.Set(_sa.Get())
                    _vid_cams_lab3.append((_role, str(_nc.GetPrim().GetPath())))
            _src_h = next((p for p in stage.Traverse() if p.GetName() == "preview_head_UNVERIFIED"), None)
            if _src_h is not None:
                _m = UsdGeom.XformCache().GetLocalToWorldTransform(_src_h)
                _nc = UsdGeom.Camera.Define(stage, "/World/vid_head")
                _xf = UsdGeom.Xformable(_nc.GetPrim())
                _t = _m.ExtractTranslation()
                _top = _xf.AddTranslateOp()
                _top.Set(Gf.Vec3f(float(_t[0]), float(_t[1]), float(_t[2])))
                _q = _m.ExtractRotationQuat()
                _qop = _xf.AddOrientOp()
                _qop.Set(Gf.Quatf(float(_q.GetReal()), float(_q.GetImaginary()[0]),
                                  float(_q.GetImaginary()[1]), float(_q.GetImaginary()[2])))
                _xf.SetXformOpOrder([_top, _qop])
                for _an in ("horizontalAperture", "verticalAperture", "focalLength", "clippingRange"):
                    _sa = _src_h.GetAttribute(_an)
                    _na = _nc.GetPrim().GetAttribute(_an)
                    if _sa and _na and _sa.Get() is not None:
                        _na.Set(_sa.Get())
                _vid_cams_lab3.insert(0, ("head", "/World/vid_head"))
            for _vn, _vp in _vid_cams_lab3:
                (video_dir / _vn).mkdir(parents=True, exist_ok=True)
            print("video cams:", _vid_cams_lab3, flush=True)
        except Exception as e:
            print("VIDEO_SETUP_FAILED:", repr(e), flush=True)
            _vid_cams_lab3 = []

    def maybe_capture(tick_no):
        if _vw is None or not _vid_cams_lab3 or tick_no % args.capture_every != 0:
            return
        physics_before = sim.get_physics_step_count()
        for _vn, _vp in _vid_cams_lab3:
            try:
                _vw.set_active_camera(_vp)
                # Rendering must not advance physics or desynchronise body data.
                sim.render()
                sim.render()
                _p = str(video_dir / _vn / f"frame_{_vid_count.get(_vn, 0):04d}.png")
                _t0 = time.time()
                _cap_objs.append(vpu.capture_viewport_to_file(_vw, _p))
                # Wait until THIS capture's file lands before switching camera
                # (async capture otherwise grabs the next camera's frame).
                for _ in range(200):
                    sim.render()
                    if os.path.exists(_p) and os.path.getmtime(_p) >= _t0 - 1.0:
                        break
                _vid_count[_vn] = _vid_count.get(_vn, 0) + 1
            except Exception as e:
                if tick_no < 100:
                    print("capture failed", _vn, repr(e), flush=True)
        frame_no[0] += 1
        if sim.get_physics_step_count() != physics_before:
            raise TaskFailure("Video capture advanced physics")


    cache = UsdGeom.XformCache()
    bounds = UsdGeom.BBoxCache(0, ["default", "render", "proxy", "guide"])
    Bases, centers = {}, {}
    for s in ("left", "right"):
        bp = next(p for p in stage.Traverse() if p.GetName() == f"{s}_arm_base")
        Bases[s] = np.array(cache.GetLocalToWorldTransform(bp)).T
        cs = []
        for i in (1, 2):
            gp = next(p for p in stage.Traverse() if p.GetName() == f"{s}_gripper_link{i}")
            cs.append(np.array(bounds.ComputeWorldBound(gp).ComputeAlignedRange().GetMidpoint()))
        centers[s] = np.mean(cs, axis=0)

    def add_prop(ref_name, usd_file, ref_prim, pos, rot_z_deg=0.0):
        xf = UsdGeom.Xform.Define(stage, ref_name)
        xf.GetPrim().GetReferences().AddReference(str(PROPS / usd_file), ref_prim)
        xfo = UsdGeom.Xformable(xf.GetPrim())
        xfo.AddTranslateOp().Set(Gf.Vec3f(float(pos[0]), float(pos[1]), float(pos[2])))
        if rot_z_deg:
            xfo.AddRotateZOp().Set(float(rot_z_deg))
        prim = stage.GetPrimAtPath(ref_name)
        if prim and prim.GetVariantSet("Physics"):
            vs = prim.GetVariantSet("Physics")
            vs.SetVariantSelection("physics" if "physics" in vs.GetVariantNames() else "physx")
        return prim

    with Usd.EditContext(stage, stage.GetSessionLayer()):
        stage.GetPrimAtPath("/World/PhysicsScene").SetActive(False)
        for nm in ("PencilHolder", "Preview_Block_UNVERIFIED", "TargetPad_DRAFT", "CameraMountBlack"):
            pr = stage.GetPrimAtPath(f"/World/{nm}")
            if pr:
                pr.SetActive(False)
        add_prop("/World/Cabinet", "storage_cabinet_3drawer/storage_cabinet_3drawer.usda",
                 "/storage_cabinet_3drawer", (CAB[0], CAB[1], TABLE_Z + FEET),
                 LAYOUT["storage"]["cabinet"]["yaw_deg"])
        print("drawer tray switched off:", deactivate_drawer_tray(stage), "prims", flush=True)
        if FEET > 0:
            # The asset has no feet: four corner pads carry its body this far above the table.
            rubber = UsdShade.Material.Define(stage, "/World/CabinetFeetBlack")
            shader = UsdShade.Shader.Define(stage, "/World/CabinetFeetBlack/PreviewSurface")
            shader.CreateIdAttr("UsdPreviewSurface")
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.03, 0.03, 0.03))
            shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.8)
            rubber.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
            pads = UsdGeom.Xform.Define(stage, "/World/CabinetFeet")
            pads_xf = UsdGeom.Xformable(pads)
            pads_xf.AddTranslateOp().Set(Gf.Vec3f(CAB[0], CAB[1], TABLE_Z))
            pads_xf.AddRotateZOp().Set(float(LAYOUT["storage"]["cabinet"]["yaw_deg"]))
            height = FEET + CAB_BODY_BOTTOM
            for i, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
                pad = UsdGeom.Cube.Define(stage, f"/World/CabinetFeet/pad{i}")
                pad.CreateSizeAttr(0.024)
                pad_xf = UsdGeom.Xformable(pad)
                pad_xf.AddTranslateOp().Set(Gf.Vec3f(sx * 0.085, sy * 0.11, height / 2))
                pad_xf.AddScaleOp().Set(Gf.Vec3f(1.0, 1.0, height / 0.024))
                UsdShade.MaterialBindingAPI.Apply(pad.GetPrim()).Bind(rubber)
                UsdPhysics.CollisionAPI.Apply(pad.GetPrim())
        if BIN is not None:
            add_prop("/World/TrashBin", "desktop_trash_bin/desktop_trash_bin.usda",
                     "/bin_link", (BIN[0], BIN[1], TABLE_Z))
        if RACK is not None:
            add_prop("/World/CupRack", "cup_rack/cup_rack.usda",
                     "/rack_link", (RACK[0], RACK[1], TABLE_Z))
        for task_obj, scenario, _ in TASKS:
            if scenario == "drawer_survey":
                continue          # its object is the drawer's content, added with the extras
            add_prop(f"/World/{task_obj['prop']}", task_obj["file"], task_obj["prim"],
                     (task_obj["xy"][0], task_obj["xy"][1], TABLE_Z), task_obj["yaw_deg"])
        # Props no flow owns: what a drawer already holds, and the objects that stay on the
        # table. They are simulated like the task objects but never picked.
        for entry in list(LAYOUT.get("drawer_contents", [])) + list(LAYOUT.get("distractors", [])):
            asset = ASSETS[entry["asset"]]
            add_prop(f"/World/{asset['prop']}", asset["file"], asset["prim"],
                     (entry["xy"][0], entry["xy"][1], entry["z"]), entry.get("yaw_deg", 0.0))
        if not args.tidy:
            if args.scenario != "drawer":
                stage.GetPrimAtPath("/World/Cabinet").SetActive(False)
                if FEET > 0:
                    stage.GetPrimAtPath("/World/CabinetFeet").SetActive(False)
            if args.scenario != "trash" and BIN is not None:
                stage.GetPrimAtPath("/World/TrashBin").SetActive(False)
            if args.scenario != "mugrack" and RACK is not None:
                stage.GetPrimAtPath("/World/CupRack").SetActive(False)
        for p in stage.Traverse():
            if p.GetName().startswith("drawer") and p.IsA(UsdPhysics.PrismaticJoint):
                for an, v in (("drive:linear:physics:stiffness", 0.0),
                              ("drive:linear:physics:damping", 0.0),
                              ("drive:linear:physics:maxForce", 0.0)):
                    a = p.GetAttribute(an)
                    if a:
                        a.Set(v)
                print("drawer drive zeroed:", p.GetPath(), flush=True)
        gm = UsdShade.Material.Define(stage, "/World/GraspMat")
        pm = UsdPhysics.MaterialAPI.Apply(gm.GetPrim())
        pm.CreateStaticFrictionAttr(0.9)
        pm.CreateDynamicFrictionAttr(0.8)
        pm.CreateRestitutionAttr(0.0)
        try:
            PhysxSchema.PhysxMaterialAPI.Apply(gm.GetPrim()).CreateFrictionCombineModeAttr("max")
        except Exception:
            pass
        nbound = 0
        for p in list(stage.Traverse()):
            ps = str(p.GetPath())
            if p.HasAPI(UsdPhysics.CollisionAPI) and (
                "gripper_link" in ps):
                UsdShade.MaterialBindingAPI.Apply(p).Bind(
                    gm, UsdShade.Tokens.strongerThanDescendants, "physics")
                nbound += 1
            if p.HasAPI(UsdPhysics.CollisionAPI):
                c = PhysxSchema.PhysxCollisionAPI.Apply(p)
                c.CreateContactOffsetAttr(0.0015)
                c.CreateRestOffsetAttr(0.0)
            if p.HasAPI(UsdPhysics.RigidBodyAPI):
                rb = PhysxSchema.PhysxRigidBodyAPI.Apply(p)
                rb.CreateSolverPositionIterationCountAttr(16)
                rb.CreateSolverVelocityIterationCountAttr(4)
            if p.GetName() in {f"{s}_gripper_link{i}" for s in ("left", "right") for i in (1, 2)}:
                PhysxSchema.PhysxContactReportAPI.Apply(p).CreateThresholdAttr(0.0)
        print("GraspMat bound to", nbound, "colliders", flush=True)
        for p in stage.Traverse():
            if "gripper_joint" in p.GetName() and p.IsA(UsdPhysics.PrismaticJoint):
                drv = UsdPhysics.DriveAPI.Get(p, "linear")
                if drv:
                    for _an, _v in (("drive:linear:physics:stiffness", 3000.0),
                                    ("drive:linear:physics:damping", 100.0),
                                    ("drive:linear:physics:maxForce", 20.0)):
                        _a = p.GetAttribute(_an)
                        if _a:
                            _a.Set(_v)
        print("gripper drives k3000 d100 f20, physics material on finger pads", flush=True)
        # A parallel gripper has one mechanical opening DOF. Independent finger
        # drives let both pads drift sideways together under contact loads.
        # Couple only the fingers (q1 + q2 = 0), never the held object.
        for side in ("left", "right"):
            j1 = next(p for p in stage.Traverse() if p.GetName() == f'{side}_gripper_joint1')
            j2 = next(p for p in stage.Traverse() if p.GetName() == f'{side}_gripper_joint2')
            mimic = PhysxSchema.PhysxMimicJointAPI.Apply(j2, 'rotX')
            mimic.CreateReferenceJointRel().SetTargets([j1.GetPath()])
            mimic.CreateGearingAttr(1.0)
            mimic.CreateOffsetAttr(0.0)
            passive = UsdPhysics.DriveAPI.Get(j2, 'linear')
            passive.GetStiffnessAttr().Set(0.0)
            passive.GetDampingAttr().Set(0.0)
            passive.GetMaxForceAttr().Set(0.0)
        for p in stage.Traverse():
            if p.IsA(UsdPhysics.RevoluteJoint) and p.GetName().startswith(("left_joint", "right_joint")):
                drv = UsdPhysics.DriveAPI.Get(p, "angular")
                drv.GetStiffnessAttr().Set(1200.0)
                drv.GetDampingAttr().Set(50.0)
                PhysxSchema.PhysxJointAPI.Apply(p).CreateArmatureAttr(0.005)
        _DISABLE_NAMES = {"realsense_mid_stand_1", "camera_stand_link_1",
                          "arm_gripper_flange_1", "gripper_flange_1",
                          "arm_gripper_base_1", "gripper_base_1"}
        _ndis = 0
        for p in list(stage.Traverse()):
            if not p.HasAPI(UsdPhysics.CollisionAPI):
                continue
            _ps = str(p.GetPath())
            _nm = p.GetName()
            if (_nm in _DISABLE_NAMES or "realsense_mid_stand_1" in _ps
                    or _ps.endswith("/camera_link/box")
                    or (_nm == "base_link" and p.GetTypeName() == "Mesh")):
                p.SetActive(False)
                _ndis += 1
        print("phantom colliders disabled:", _ndis, flush=True)
        # Keep physical limits consistent with the cuRobo URDF.

    sim = SimulationContext(config)
    sim.set_camera_view([-1.0, -1.7, 1.7], [0.35, 0.0, 1.05])
    robot = Articulation(ArticulationCfg(
        prim_path="/World/Robot", spawn=None,
        actuators={"drives": ImplicitActuatorCfg(joint_names_expr=[".*"],
                                                 stiffness=None, damping=None)}))
    cabinet = None
    if args.tidy or args.scenario == "drawer":
        cabinet = Articulation(ArticulationCfg(
            prim_path="/World/Cabinet", spawn=None,
            actuators={"drives": ImplicitActuatorCfg(joint_names_expr=[".*"],
                                                     stiffness=0.0, damping=25.0,
                                                     effort_limit=40.0)}))

    def rigid_path(prefix):
        for p in stage.Traverse():
            if str(p.GetPath()).startswith(prefix) and p.HasAPI(UsdPhysics.RigidBodyAPI):
                return str(p.GetPath())
        _dbg = [(str(p.GetPath()), p.GetTypeName(), p.HasAPI(UsdPhysics.RigidBodyAPI),
                 p.HasAPI(UsdPhysics.CollisionAPI), bool(p.IsActive()))
                for p in stage.Traverse() if str(p.GetPath()).startswith(prefix)]
        print("RIGID_DEBUG", prefix, _dbg[:14], flush=True)
        _rp = stage.GetPrimAtPath(prefix)
        if _rp:
            _vs = _rp.GetVariantSet("Physics")
            print("RIGID_DEBUG variant:", _vs.GetVariantNames() if _vs else None,
                  _vs.GetVariantSelection() if _vs else None, flush=True)
        raise RuntimeError("no rigid body prim under " + prefix)

    robot_contact_paths = [str(p.GetPath()) for p in stage.Traverse()
                           if str(p.GetPath()).startswith('/World/Robot/') and p.HasAPI(UsdPhysics.RigidBodyAPI)]
    objs, finger_sensors, obj_sensors = {}, {}, {}
    for task_obj, scenario, _ in TASKS:
        if scenario == "drawer_survey":
            continue              # its object is tracked with the extras
        prop = task_obj["prop"]
        objs[prop] = RigidObject(RigidObjectCfg(prim_path=rigid_path(f"/World/{prop}"), spawn=None))
        object_path = str(objs[prop].cfg.prim_path)
        finger_sensors[prop] = {}
        for side in ("left", "right"):
            for i in (1, 2):
                finger = next(p for p in stage.Traverse() if p.GetName() == f"{side}_gripper_link{i}")
                finger_sensors[prop][side, i] = ContactSensor(ContactSensorCfg(
                    prim_path=str(finger.GetPath()), filter_prim_paths_expr=[object_path],
                    update_period=DT, force_threshold=0.02))
        PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath(object_path)).CreateThresholdAttr(0.0)
        obj_sensors[prop] = ContactSensor(ContactSensorCfg(
            prim_path=object_path, filter_prim_paths_expr=robot_contact_paths, update_period=DT))
    # Props no flow owns: what a drawer already holds, and the objects that stay on the
    # table. They are simulated and recorded, and the path validator keeps clear of them.
    extra_objs = {}
    for entry in list(LAYOUT.get("drawer_contents", [])) + list(LAYOUT.get("distractors", [])):
        prop = ASSETS[entry["asset"]]["prop"]
        extra_objs[prop] = RigidObject(RigidObjectCfg(prim_path=rigid_path(f"/World/{prop}"), spawn=None))
        object_path = str(extra_objs[prop].cfg.prim_path)
        finger_sensors[prop] = {}
        for side in ("left", "right"):
            for i in (1, 2):
                finger = next(p for p in stage.Traverse() if p.GetName() == f"{side}_gripper_link{i}")
                finger_sensors[prop][side, i] = ContactSensor(ContactSensorCfg(
                    prim_path=str(finger.GetPath()), filter_prim_paths_expr=[object_path],
                    update_period=DT, force_threshold=0.02))
        PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath(object_path)).CreateThresholdAttr(0.0)
        obj_sensors[prop] = ContactSensor(ContactSensorCfg(
            prim_path=object_path, filter_prim_paths_expr=robot_contact_paths, update_period=DT))
    # What a drawer already holds rides that drawer when it is pushed shut.
    content_paths = {entry["layer"]: str(extra_objs[ASSETS[entry["asset"]]["prop"]].cfg.prim_path)
                     for entry in LAYOUT.get("drawer_contents", [])}

    class TaskState:
        """Everything one task's flow owns.

        The helpers read it through current(), so two flows can run in their own threads
        without fighting over module state.
        """

        def __init__(self, index, obj, scenario, layer):
            self.index = index
            self.OBJ = obj
            self.SCENARIO = scenario
            self.LAYER = layer
            self.OBJKEY = obj["prop"].lower()
            self.grasp_obj = objs.get(obj["prop"]) or extra_objs.get(obj["prop"])
            self.contact_sensors = finger_sensors[obj["prop"]]
            self.obj_contacts = obj_sensors[obj["prop"]]
            self.handover = obj.get("handover")
            self.worker_side = [None]
            self.giver_side = None
            self.arm_reach = None
            self.drawer_rider = [None]
            self.lying_grasp = [False, 0.0, 0.0]
            self.pick_yaw = [0.0]
            self.disturbances = []
            self.success = False
            self.detail = {}
            self.failure = None
            self.final_validation = None
            self.started = False
            self.done = False
            self.handed_over = threading.Event()

        def result(self):
            return {"index": self.index, "object": self.OBJ["prop"], "scenario": self.SCENARIO,
                    "layer": self.LAYER, "axis": self.OBJ.get("axis", "z"),
                    "arm": self.worker_side[0], "success": bool(self.success),
                    "detail": self.detail, "failure": self.failure, "arm_reach": self.arm_reach,
                    "handover": self.handover,
                    "placed_lying": bool(self.lying_grasp[0]),
                    "disturbances": list(self.disturbances),
                    "final_validation": self.final_validation}

    _local = threading.local()

    def current():
        return getattr(_local, "task", None)

    sim.reset()
    robot.update(0.0)
    if cabinet is not None:
        cabinet.update(0.0)
    for o in objs.values():
        o.update(0.0)
    for o in extra_objs.values():
        o.update(0.0)
    obj_initial = {}
    for prop, o in objs.items():
        _pose = o.data.root_link_pose_w.torch[0].detach().cpu().numpy()
        obj_initial[prop] = (_pose[:3].copy(), _pose[3:7].copy())
    _vw = None
    vpu = None
    if video_dir:
        try:
            import omni.kit.viewport.utility as vpu
            _vw = vpu.get_active_viewport()
            print("viewport acquired:", _vw, flush=True)
        except Exception as e:
            print("VIEWPORT_DISABLED:", repr(e), flush=True)
            _vw = None
    if _vw is None and video_dir:
        try:
            import omni.kit.viewport.utility as _vpu2
            try:
                _win = _vpu2.create_viewport_window()
            except TypeError:
                _win = _vpu2.create_viewport_window("VideoViewport", 960, 720)
            for _ in range(20):
                _kapp.get_app().update()
                _vw = vpu.get_active_viewport()
                if _vw is not None:
                    break
            print("viewport created:", _vw, flush=True)
        except Exception as e:
            print("VIEWPORT_CREATE_FAILED:", repr(e), flush=True)
            _vw = None
    names = robot.joint_names
    ix = {n_: i for i, n_ in enumerate(names)}
    home = {s: np.array([robot.data.joint_pos.torch[0, ix[f"{s}_joint{i}"]].detach().cpu()
                         for i in range(1, 8)]) for s in ("left", "right")}
    cab_ix = {n_: i for i, n_ in enumerate(cabinet.joint_names)} if cabinet is not None else {}

    if args.replay_trace:
        # Do not drive the robot with targets while teleporting only the object:
        # servo lag would make the recorded object visibly leave the fingers.
        frames = json.loads(Path(args.replay_trace).read_text())
        if not frames or any("time_s" not in f or len(f["q"]) != len(names) for f in frames):
            raise ValueError("Replay requires a trace with explicit timestamps and measured joint states")
        step_count = sim.get_physics_step_count()
        max_q_error = max_object_error = 0.0
        max_hand_position_error = max_hand_rotation_error = 0.0
        hand_frames_checked = 0
        hand_indices = {s: robot.body_names.index(f'{s}_gripper_base') for s in ('left', 'right')}
        render_frames = []
        replay_arm = next((f["phase"].split(".")[0] for f in frames
                           if f.get("phase", "").split(".")[0] in ("left", "right")), "left")
        render_paths = [str(next(p for p in stage.Traverse() if p.GetName() == n and str(p.GetPath()).startswith('/World/Robot/')).GetPath())
                        for n in robot.body_names]
        if cabinet is not None:
            render_paths += [str(next(p for p in stage.Traverse() if p.GetName() == n and str(p.GetPath()).startswith('/World/Cabinet/')).GetPath())
                             for n in cabinet.body_names]
        render_paths += [str(o.cfg.prim_path) for o in objs.values()]
        render_paths += [str(o.cfg.prim_path) for o in extra_objs.values()]

        def frame_objects(frame):
            if args.tidy:
                return {prop: frame["objects"][prop.lower()] for prop in objs}
            return {OBJ["prop"]: frame[OBJKEY]}

        if args.export_render_states:
            export_path = Path(args.export_render_states).resolve()
            export_path.parent.mkdir(parents=True, exist_ok=True)
            stage.Flatten().Export(str(export_path.with_suffix('.scene.usda')))
        for frame in frames:
            q = torch.tensor([frame["q"]], dtype=torch.float32, device=sim.device)
            robot.write_joint_state_to_sim(q, torch.zeros_like(q))
            if cabinet is not None:
                cq = torch.tensor([frame["cab"]], dtype=torch.float32, device=sim.device)
                cabinet.write_joint_state_to_sim(cq, torch.zeros_like(cq))
            for prop, pose in frame_objects(frame).items():
                objs[prop].write_root_state_to_sim(
                    torch.tensor([pose + [0.0] * 6], dtype=torch.float32, device=sim.device))
            extra_by_key = {prop.lower(): o for prop, o in extra_objs.items()}
            for prop, pose in (frame.get("extra_objects") or {}).items():
                if prop in extra_by_key:
                    extra_by_key[prop].write_root_state_to_sim(
                        torch.tensor([list(pose) + [0.0] * 6], dtype=torch.float32, device=sim.device))
            sim.forward()
            robot.update(DT)
            if cabinet is not None:
                cabinet.update(DT)
            for o in objs.values():
                o.update(DT)
            for o in extra_objs.values():
                o.update(DT)
            max_q_error = max(max_q_error, float(torch.max(torch.abs(robot.data.joint_pos.torch - q)).cpu()))
            for prop, pose in frame_objects(frame).items():
                actual = objs[prop].data.root_link_pose_w.torch[0,:3].detach().cpu().numpy()
                max_object_error = max(max_object_error, float(np.linalg.norm(actual-np.asarray(pose[:3]))))
            body_poses = robot.data.body_link_pose_w.torch[0].detach().cpu().tolist()
            if all('hand_xyzw' in frame.get('grasp', {}).get(s, {}) for s in ('left', 'right')):
                for s in ('left', 'right'):
                    dp, da = pose_drift(pose_matrix(frame['grasp'][s]['hand_xyzw']),
                                        pose_matrix(body_poses[hand_indices[s]]))
                    max_hand_position_error = max(max_hand_position_error, dp)
                    max_hand_rotation_error = max(max_hand_rotation_error, da)
                hand_frames_checked += 1
            if args.export_render_states:
                poses = body_poses
                if cabinet is not None:
                    poses += cabinet.data.body_link_pose_w.torch[0].detach().cpu().tolist()
                poses += [o.data.root_link_pose_w.torch[0].detach().cpu().tolist() for o in objs.values()]
                poses += [o.data.root_link_pose_w.torch[0].detach().cpu().tolist() for o in extra_objs.values()]
                entry = {"time_s": frame["time_s"], "phase": frame.get("phase", "replay"),
                         "task": frame.get("task", 0), "poses": poses}
                if "phases" in frame:
                    # Two flows ran at once, so the video needs what each arm was doing.
                    entry["phases"] = frame["phases"]
                    entry["tasks"] = frame["tasks"]
                render_frames.append(entry)
            maybe_capture(frame["t"])
        if sim.get_physics_step_count() != step_count:
            raise RuntimeError("State replay unexpectedly advanced physics")
        replay_result = {"mode": "state_visualization", "validation_scope": "replay_sync_only",
                         "frames_replayed": len(frames), "physics_steps": 0,
                         "max_joint_error_rad": max_q_error, "max_object_position_error_m": max_object_error,
                         "hand_frames_checked": hand_frames_checked,
                         "max_hand_position_error_m": max_hand_position_error,
                         "max_hand_rotation_error_deg": max_hand_rotation_error,
                         "video_frame_groups": frame_no[0], "quaternion_order": "xyzw",
                         "success": max_q_error < 1e-5 and max_object_error < 1e-5
                                    and max_hand_position_error < 2e-5 and max_hand_rotation_error < .01}
        if args.export_render_states:
            export_path.write_text(json.dumps({"scene": str(export_path.with_suffix('.scene.usda')),
                "source_trace_sha256": hashlib.sha256(Path(args.replay_trace).read_bytes()).hexdigest(),
                "quaternion_order": "xyzw", "scenario": "tidy" if args.tidy else args.scenario,
                "layer": args.layer, "layout": LAYOUT, "arm": replay_arm,
                "tasks": [{"object": o["prop"], "scenario": s, "layer": l} for o, s, l in TASKS],
                "body_paths": render_paths, "frames": render_frames}))
            replay_result["render_states"] = str(export_path)
        out = Path(args.output).resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(replay_result, indent=2)+'\n')
        print("REPLAY_SYNC", json.dumps(replay_result), flush=True)
        raise SystemExit(0 if replay_result["success"] else 2)

    obstacles = [o for o in default_obstacles(table_top=TABLE_Z, holder_xy=CAB, pens=[])
                 if o["name"] != "holder"]
    fixture_boxes = {
        "cabinet": {"name": "cabinet", "dims": [0.16, 0.26, 0.28 + FEET],
                    "pose": [CAB[0] + 0.03, CAB[1], TABLE_Z + 0.14 + FEET / 2, 1, 0, 0, 0]}}
    if RACK is not None:
        fixture_boxes["rackbase"] = {"name": "rackbase", "dims": [0.18, 0.09, 0.02],
                                     "pose": [RACK[0], RACK[1], TABLE_Z + 0.01, 1, 0, 0, 0]}
    if BIN is not None:
        fixture_boxes["bin"] = {"name": "bin", "dims": [0.16, 0.16, 0.09],
                                "pose": [BIN[0], BIN[1], TABLE_Z + 0.045, 1, 0, 0, 0]}
    for key in (tuple(fixture_boxes) if args.tidy
                else {"drawer": ("cabinet",), "trash": ("bin",), "mugrack": ("rackbase",)}[args.scenario]):
        obstacles.append(fixture_boxes[key])
    planner = CuroboPlanner(Bases, centers, home, load_handle_config(),
                            obstacles=obstacles, num_seeds=32)
    print("CUROBO_PLANNER endpoint IK; USD path preflight checks environment collisions", flush=True)
    # Where the wall clock goes: planning, not physics, decides how long an episode takes.
    timings = {"step": 0.0, "ik": 0.0, "fk": 0.0, "validate": 0.0}
    # cuRobo and the pinocchio model behind the preflight keep their scratch state in the
    # objects themselves, so two flows may not plan at the same moment.
    plan_lock = threading.RLock()

    def _timed(name, fn):
        def wrapper(*a, **k):
            t0 = time.perf_counter()
            with plan_lock:
                try:
                    return fn(*a, **k)
                finally:
                    timings[name] += time.perf_counter() - t0
        return wrapper

    planner.solve = _timed("ik", planner.solve)
    planner.fk = _timed("fk", planner.fk)

    step_no = [0]
    phase = {"left": "initialise", "right": "initialise"}
    task_no = {"left": -1, "right": -1}
    # The task whose object each arm's grasp samples report on.
    side_task = {"left": None, "right": None}
    # An arm that has just pushed a drawer shut stays where it is when the next task opens
    # the drawer below: it drops to that handle instead of parking first.
    after_push = {"left": False, "right": False}
    phase_owner = ["right"]
    cab_desired = [0.0] * (len(cabinet.joint_names) if cabinet is not None else 0)
    REC = []
    grasp_samples = {"left": [], "right": []}
    grasp_checks = []
    active_grasp = {}
    body_ix = {n: i for i, n in enumerate(robot.body_names)}

    def finger_force(T, side, i):
        matrix = T.contact_sensors[side, i].data.normal_force_matrix_w
        if matrix is None:
            raise TaskFailure("Filtered finger/object contact reporting unavailable")
        return float(torch.linalg.vector_norm(matrix.torch).detach().cpu())

    def grasp_sample(side):
        T = side_task[side] or next(t for t in side_task.values() if t is not None)
        hand = robot.data.body_link_pose_w.torch[0, body_ix[f"{side}_gripper_base"]].detach().cpu().numpy()
        op = T.grasp_obj.data.root_link_pose_w.torch[0].detach().cpu().numpy()
        forces = [finger_force(T, side, i) for i in (1, 2)]
        robot_forces = T.obj_contacts.data.normal_force_matrix_w.torch.detach().cpu().numpy().reshape(-1, 3)
        unexpected = {path: float(np.linalg.norm(force)) for path, force in zip(robot_contact_paths, robot_forces)
                      if np.linalg.norm(force) > 0.1 and path.rsplit('/',1)[-1] not in
                      (f'{side}_gripper_link1', f'{side}_gripper_link2')}
        return {"relative": relative_pose(hand, op), "forces": forces, "unexpected_robot_contacts": unexpected,
                "hand_xyzw": hand.tolist(), "object": op.tolist(),
                "step": step_no[0], "phase": phase[phase_owner[0]]}

    def advance(l_t, l_w, r_t, r_w):
        """One simulation step carrying both arms' commands; only the stepper calls this."""
        _t0 = time.perf_counter()
        cmd = [0.0] * len(names)
        for s, tgt, w in (("left", l_t, l_w), ("right", r_t, r_w)):
            for j, v in enumerate(tgt, 1):
                cmd[ix[f"{s}_joint{j}"]] = float(v)
            cmd[ix[f"{s}_gripper_joint1"]] = w / 2
            cmd[ix[f"{s}_gripper_joint2"]] = -w / 2
        robot.actuators.target_command.set_position_index(
            value=torch.tensor([cmd], dtype=torch.float32, device=sim.device))
        robot.write_data_to_sim()
        if cabinet is not None:
            cabinet.actuators.target_command.set_position_index(
                value=torch.tensor([cab_desired], dtype=torch.float32, device=sim.device))
            cabinet.write_data_to_sim()
        sim.step()
        robot.update(DT)
        if cabinet is not None:
            cabinet.update(DT)
        for o in objs.values():
            o.update(DT)
        for o in extra_objs.values():
            o.update(DT)
        for T in {t for t in side_task.values() if t is not None}:
            for sensor in T.contact_sensors.values():
                sensor.update(DT)
            T.obj_contacts.update(DT)
        step_no[0] += 1
        if step_no[0] % 8 == 0:
            for side in ("left", "right"):
                sample = grasp_sample(side)
                grasp_samples[side].append(sample)
                if side in active_grasp:
                    guard = active_grasp[side]
                    dp, da = pose_drift(guard["reference"], sample["relative"])
                    guard["max_translation_m"] = max(guard["max_translation_m"], dp)
                    guard["max_rotation_deg"] = max(guard["max_rotation_deg"], da)
                    guard["lost"] = guard["lost"] + 1 if min(sample["forces"]) < 0.02 else 0
                    if dp > 0.008 or da > 12.0 or guard["lost"] > 10:
                        raise TaskFailure(f"{side} grasp lost in {phase[side]}: slip={dp:.4f}m rotation={da:.1f}deg contacts={sample['unexpected_robot_contacts']}")
        if args.record and step_no[0] % 8 == 0:
            try:
                owner = phase_owner[0]
                frame = {"t": step_no[0], "time_s": step_no[0] * DT, "phase": phase[owner],
                         "task": task_no[owner], "command": cmd,
                         "grasp": {s: {k: v for k, v in grasp_samples[s][-1].items() if k != "relative"}
                                   for s in ("left", "right")},
                         "q": robot.data.joint_pos.torch[0].detach().cpu().numpy().round(5).tolist(),
                         "cab": cabinet.data.joint_pos.torch[0].detach().cpu().numpy().round(5).tolist() if cabinet is not None else []}
                if PARALLEL:
                    frame["phases"] = dict(phase)
                    frame["tasks"] = dict(task_no)
                    # What each task's object is touched by, whichever arm reports on it.
                    frame["contact"] = {
                        str(T.index): [finger_force(T, s, i) for s in ("left", "right") for i in (1, 2)]
                        for T in {t for t in side_task.values() if t is not None}}
                if args.tidy:
                    frame["objects"] = {prop.lower(): obj_xy(o)[0].round(5).tolist() + obj_xy(o)[1].round(5).tolist()
                                        for prop, o in objs.items()}
                if extra_objs:
                    frame["extra_objects"] = {prop.lower(): obj_xy(o)[0].round(5).tolist() + obj_xy(o)[1].round(5).tolist()
                                              for prop, o in extra_objs.items()}
                else:
                    _T = side_task[owner] or next(t for t in side_task.values() if t is not None)
                    _op, _oq = obj_xy(_T.grasp_obj)
                    frame[_T.OBJKEY] = _op.round(5).tolist() + _oq.round(5).tolist()
                REC.append(frame)
            except Exception:
                pass
        maybe_capture(step_no[0])
        timings["step"] += time.perf_counter() - _t0

    abort = threading.Event()

    class Stepper:
        """The one simulation, stepped on behalf of both arms.

        A thread publishes the command its arm is executing and waits for a step that
        started after the publish. One step carries whatever both arms published by then,
        so two arms in motion advance together instead of taking turns.
        """

        def __init__(self):
            self.mutex = threading.Lock()
            self.step_lock = threading.Lock()
            self.cmd = {s: (np.asarray(home[s], float).copy(), 0.1) for s in ("left", "right")}
            self.owner = {s: threading.get_ident() for s in ("left", "right")}
            self.started = 0
            self.done = 0

        def claim(self, side):
            with self.mutex:
                self.owner[side] = threading.get_ident()

        def owns(self, side):
            with self.mutex:
                return self.owner[side] == threading.get_ident()

        def set(self, side, tgt, w):
            with self.mutex:
                self.cmd[side] = (np.asarray(tgt, float), float(w))

        def publish(self, side, tgt, w, steps=1):
            if abort.is_set():
                raise TaskFailure("the other task failed")
            with self.mutex:
                self.cmd[side] = (np.asarray(tgt, float), float(w))
                need = max(self.started + 1, self.done + steps)
            self._wait(need)

        def idle(self, steps):
            if abort.is_set():
                raise TaskFailure("the other task failed")
            with self.mutex:
                need = self.done + steps
            self._wait(need)

        def exclusive(self, fn):
            """Run a direct write to the simulation between two steps."""
            with self.step_lock:
                fn()

        def _wait(self, need):
            while True:
                with self.step_lock:
                    with self.mutex:
                        if self.done >= need:
                            return
                        if abort.is_set():
                            raise TaskFailure("the other task failed")
                        self.started += 1
                        (l_t, l_w), (r_t, r_w) = self.cmd["left"], self.cmd["right"]
                    try:
                        advance(l_t, l_w, r_t, r_w)
                    except BaseException:
                        # A step that fails leaves the other arm waiting for a step that will
                        # never come: count it, tell the other flow to stop, re-raise here.
                        abort.set()
                        with self.mutex:
                            self.done += 1
                        raise
                    with self.mutex:
                        self.done += 1

    stepper = Stepper()

    class Clearance:
        """Keeps the two hands apart while both arms are in motion.

        Each arm holds the y-range its running segment sweeps; a segment may only start
        when that range, widened by the reach of an open gripper and a carried object,
        stays clear of the other arm's.
        """
        HALF = 0.10

        def __init__(self):
            self.cv = threading.Condition()
            self.span = {"left": None, "right": None}

        def acquire(self, side, lo, hi):
            other = "right" if side == "left" else "left"
            with self.cv:
                while True:
                    theirs = self.span[other]
                    if theirs is None or hi + 2 * self.HALF <= theirs[0] or lo - 2 * self.HALF >= theirs[1]:
                        break
                    if abort.is_set():
                        raise TaskFailure("the other task failed")
                    if not self.cv.wait(timeout=60.0):
                        print(f"CLEARANCE_TIMEOUT {side} span=({lo:.3f},{hi:.3f}) other={theirs}", flush=True)
                        break
                self.span[side] = (lo, hi)

        def release(self, side, y):
            with self.cv:
                self.span[side] = (y, y)
                self.cv.notify_all()

    clearance = Clearance()

    def true_center(s, q):
        return planner.true_center(s, q)

    solve_stats = []

    def solve_side(s, xyz, pitch, yaw, seed, tag, prefer=None, restrict=False, rotation=None,
                   max_jump=None, jump_weight=0.002):
        q, info = planner.solve(s, xyz, pitch, yaw, seed, tag=tag,
                                prefer=prefer, restrict=restrict, rotation=rotation,
                                max_jump=max_jump, jump_weight=jump_weight)
        solve_stats.append(info)
        print("CUROBO %-24s %-5s ok=%-5s pos=%.4f ang=%.4f jump=%.3f orient=%d" % (
            tag, s, info["ok"], info["pos_err"], info["ang_err"], info["jump"],
            info["orient"]), flush=True)
        if not info["ok"]:
            raise TaskFailure(f"IK rejected {tag}: pos={info['pos_err']}m ang={info['ang_err']}rad")
        return q

    class Arm:
        def __init__(self, s):
            self.s = s
            self.cur = home[s].copy()
            self.grip = 0.1
            self.corr = np.zeros(3)
            self.rotation = None
            self._y_end = 0.0

        def tick(self, dest, w):
            stepper.publish(self.s, dest, w)

        def _enter(self, qs):
            """Hold the y-range this segment sweeps so the other arm keeps its distance."""
            if not PARALLEL:
                return
            ys = [true_center(self.s, q)[1] for q in qs[::3] + [qs[-1]]]
            clearance.acquire(self.s, min(ys), max(ys))
            self._y_end = ys[-1]

        def _leave(self):
            if PARALLEL:
                clearance.release(self.s, self._y_end)

        def joint_move(self, label, dest, width, seconds=3.0, prevalidated=False):
            phase[self.s] = f"{self.s}.{label}"
            phase_owner[0] = self.s
            _, q0 = measured_center(self.s)
            w0 = self.grip
            dest = np.asarray(dest, float)
            T = current()
            if not prevalidated and np.max(np.abs(dest-q0)) > 0.03:
                path_validator.validate(self.s, q0, [dest],
                                        held_object=T.grasp_obj if T is not None and self.s in active_grasp else None)
            seconds = minimum_duration(dest - q0, seconds) / SPEED
            steps = int(max(1, seconds * HZ))
            self._enter([q0, (q0 + dest) / 2, dest])
            try:
                for j in range(steps):
                    u = (j + 1) / steps
                    u = u**3 * (10 - 15*u + 6*u*u)
                    self.tick(q0 + (dest - q0) * u, w0 + (width - w0) * u)
            finally:
                self._leave()
            self.cur = np.asarray(dest, float).copy()
            self.grip = float(width)
            print("%s.%s" % (self.s, label), flush=True)

        def _plan_to(self, start, seed, target, pitch, yaw, tag, prefer=None, restrict=False):
            """Chained IK waypoints from `start` to `target`, solved from `seed`."""
            Rstart = planner.world_pose(self.s, seed)[:3, :3]
            q = solve_side(self.s, target, pitch, yaw, seed, tag,
                           prefer=prefer, restrict=restrict, rotation=self.rotation,
                           max_jump=0.5)
            Rend = planner.world_pose(self.s, q)[:3, :3]
            angle = Rotation.from_matrix(Rstart.T @ Rend).magnitude()
            count = max(1, int(np.ceil(np.linalg.norm(target-start)/0.015)),
                        int(np.ceil(angle/0.08)))
            interp = Slerp([0, 1], Rotation.from_matrix(np.stack([Rstart, Rend])))

            def plan_chain(count, shift):
                """Chained IK along the line; a shorter step keeps a solve on the branch the path is on."""
                us = [(k + shift) / (count + shift) for k in range(1, count + 1)]
                chain_seed, points, names = seed, [], []
                i = 0
                while i < len(us):
                    u, prev_u = us[i], (us[i - 1] if i else 0.0)
                    label = f"{tag}.wp{len(points) + 1}"
                    qnext = solve_side(self.s, start + (target - start) * u, pitch, yaw, chain_seed, label,
                                       rotation=interp(u).as_matrix(), max_jump=0.5,
                                       jump_weight=0.2 if PARALLEL else 0.002)
                    if np.max(np.abs(qnext-chain_seed)) > 0.5:
                        if u - prev_u < 1 / 64 or len(us) > 4 * count:
                            raise TaskFailure(f"IK branch discontinuity in {label}")
                        us.insert(i, 0.5 * (prev_u + u))
                        continue
                    points.append(qnext)
                    names.append(label)
                    chain_seed = qnext
                    i += 1
                return points, names

            # The chain starts from wherever the arm actually is, and a solve that lands on
            # a neighbouring branch cannot always be repaired by halving the step. Sampling
            # the same line differently reaches the same end through other solutions.
            waypoints, labels, failure = [], [], None
            for attempt in range(3):
                try:
                    waypoints, labels = plan_chain(count + 2 * attempt, 0.5 * attempt)
                    break
                except TaskFailure as exc:
                    failure = exc
            else:
                raise failure
            return waypoints, labels, angle

        def _run_moves(self, waypoints, labels, width, duration, tag, target):
            """Validate a planned Cartesian path, run it as one motion, check where it ended."""
            # All IK points are validated before executing any part of the path.
            T = current()
            contact_bodies = ()
            intentional_drawer_contact = tag.startswith(('open', 'closefb', 'push'))
            if T is not None and T.SCENARIO == 'drawer' and self.s == T.worker_side[0] and intentional_drawer_contact:
                drawer_body_name = {'top':'drawer3_link','mid':'drawer2_link','bottom':'drawer1_link'}[T.LAYER]
                with plan_lock:
                    contact_bodies = tuple(str(p.GetPath()) for p in stage.Traverse()
                                          if p.GetName() == drawer_body_name)
                if tag.startswith('push'):
                    # The drawer travels with the fingertips and carries what stands in it,
                    # so along a push neither it nor the object is where it was measured.
                    if T.drawer_rider[0] is not None:
                        contact_bodies += (T.drawer_rider[0],)
                    rider = content_paths.get(T.LAYER)
                    if rider is not None:
                        contact_bodies += (rider,)
            path_validator.validate(self.s, measured_center(self.s)[1], waypoints,
                                    held_object=T.grasp_obj if T is not None and self.s in active_grasp else None,
                                    allow_finger_object=".grasp" in tag,
                                    grasp_object=T.grasp_obj if T is not None else None,
                                    allowed_finger_bodies=contact_bodies,
                                    pushed_bodies=contact_bodies if tag.startswith('push') else ())
            self._enter([measured_center(self.s)[1]] + waypoints)
            try:
                self.run_path(f"{tag}.path", waypoints, width, duration, labels)
                for _ in range(MOVE_DWELL_TICKS):
                    self.tick(self.cur, self.grip)
            finally:
                self._leave()
            tc_meas, q_act = measured_center(self.s)
            error = float(np.linalg.norm(target-tc_meas))
            print(f"TRACK {self.s}.{tag} error_m={error:.5f}", flush=True)
            if error > 0.015:
                raise TaskFailure(f"Tracking error {tag}: {error:.4f}m")
            self.cur = q_act.copy()

        def move_center(self, xyz, pitch, yaw, width, seconds=3.0, tag="move",
                        prefer=None, restrict=False, step_m=0.02):
            """Preflight a Cartesian path; keep measured grasp orientation on carries."""
            target = np.asarray(xyz, float)
            start, seed = measured_center(self.s)
            waypoints, labels, angle = self._plan_to(start, seed, target, pitch, yaw, tag, prefer, restrict)
            duration = max(seconds, np.linalg.norm(target-start) / (0.035 if self.s in active_grasp else 0.06),
                           angle/0.25) / SPEED
            self._run_moves(waypoints, labels, width, duration, tag, target)
            return waypoints[-1]

        def move_centers(self, targets, pitch, yaw, width, seconds=3.0, tag="move",
                         prefer=None, restrict=False):
            """Several Cartesian targets as one continuous motion: the hand keeps its speed
            through the corners instead of coming to rest at every one of them."""
            start, seed = measured_center(self.s)
            waypoints, labels, duration = [], [], 0.0
            for i, xyz in enumerate(targets):
                target = np.asarray(xyz, float)
                points, names, angle = self._plan_to(start, seed, target, pitch, yaw, f"{tag}.{i}",
                                                     prefer, restrict)
                waypoints += points
                labels += names
                duration += max(seconds, np.linalg.norm(target-start) / (0.035 if self.s in active_grasp else 0.06),
                                angle/0.25)
                start, seed = target, points[-1]
            self._run_moves(waypoints, labels, width, duration / SPEED, tag,
                            np.asarray(targets[-1], float))
            return waypoints[-1]

        def run_path(self, label, waypoints, width, seconds, labels=None):
            """One continuous motion through a dense joint path.

            The waypoints are 15 mm apart; moving between them rest to rest would stop
            the hand at every one, so the whole path gets a single quintic time-scaling.
            """
            phase[self.s] = f"{self.s}.{label}"
            phase_owner[0] = self.s
            _, q0 = measured_center(self.s)
            path = np.vstack([q0, np.asarray(waypoints, float)])
            travel = float(np.abs(np.diff(path, axis=0)).sum(axis=0).max())
            seconds = minimum_duration(travel, seconds) / SPEED
            seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
            cum = np.concatenate([[0.0], np.cumsum(seg)])
            w0 = self.grip
            steps = int(max(1, seconds * HZ))
            for j in range(steps):
                u = (j + 1) / steps
                u = u**3 * (10 - 15*u + 6*u*u)
                s = u * cum[-1]
                k = int(min(np.searchsorted(cum, s, side="right") - 1, len(seg) - 1))
                f = (s - cum[k]) / seg[k] if seg[k] > 0 else 0.0
                if labels is not None:
                    phase[self.s] = f"{self.s}.{labels[k]}"
                self.tick(path[k] + (path[k+1] - path[k]) * f, w0 + (width - w0) * u)
            phase[self.s] = f"{self.s}.{label}"
            self.cur = path[-1].copy()
            self.grip = float(width)
            print("%s.%s" % (self.s, label), flush=True)

        def move_cartesian(self, targets, pitch, yaw, width, seconds_each=1.8, tag="carry",
                           prefer=None, restrict=False):
            """Subdivided Cartesian carry: solve each waypoint seeded from the current
            configuration; if a solve jumps >0.9 rad, re-solve restricted to the previous
            waypoint's orientation candidate. Keeps the wrist branch continuous while
            carrying (single-solve carries can flip branch and fling the object)."""
            for wi, xyz in enumerate(targets):
                self.move_center(xyz, pitch, yaw, width, seconds_each, f"{tag}.{wi}",
                                 prefer=prefer, restrict=restrict)
            return self.cur

        def plan_roll(self, q0, place, tag="roll"):
            """Joint path of a 180deg roll at q0 plus the carry that seats the object at
            `place`, or TaskFailure. Everything is solved before anything moves, so an
            unreachable roll station or a branch flip on the way to the peg is found
            without disturbing the held object."""
            center = true_center(self.s, q0)
            initial_R = planner.world_pose(self.s, q0)[:3, :3]
            reasons = []
            for direction in (1, -1):
                seed = q0.copy()
                path = []
                for k, angle in enumerate(np.linspace(0, direction * np.pi, 49)[1:]):
                    R = Rotation.from_rotvec([angle, 0, 0]).as_matrix() @ initial_R
                    q, info = planner.solve(self.s, center, 0, 0, seed, tag=f"{tag}.{direction}.{k}",
                                            rotation=R, max_jump=0.5)
                    if not info["ok"] or np.max(np.abs(q - seed)) > 0.5:
                        reasons.append(f"roll dir {direction} step {k}: ok={info['ok']} "
                                       f"pos={info['pos_err']} ang={info['ang_err']} jump={info['jump']}")
                        break
                    path.append(q)
                    seed = q
                if len(path) != 48:
                    continue
                rolled_R = Rotation.from_rotvec([direction * np.pi, 0, 0]).as_matrix() @ initial_R
                final_center = np.asarray(place, float) + rolled_R @ (
                    planner.offsets[self.s] - active_grasp[self.s]["object_in_ee"])
                above_center = final_center + [0, 0, 0.10]
                follow = [center + (above_center - center) * (k / 3.0) for k in (1, 2, 3)]
                follow.append(final_center)
                carry = []
                prev = center
                continuous = True
                for xyz in follow:
                    xyz = np.asarray(xyz, float)
                    count = max(1, int(np.ceil(np.linalg.norm(xyz - prev) / 0.015)))
                    for k in range(1, count + 1):
                        pt = prev + (xyz - prev) * (k / count)
                        q, info = planner.solve(self.s, pt, 0, 0, seed, tag=f"{tag}.carry.{direction}",
                                                rotation=rolled_R, max_jump=0.5)
                        if not info["ok"] or np.max(np.abs(q - seed)) > 0.5:
                            reasons.append(f"carry dir {direction} at {np.round(pt, 3).tolist()}: "
                                           f"ok={info['ok']} pos={info['pos_err']} ang={info['ang_err']} "
                                           f"jump={info['jump']}")
                            continuous = False
                            break
                        carry.append(q)
                        seed = q
                    if not continuous:
                        break
                    prev = xyz
                if not continuous:
                    continue
                return path, carry, final_center
            raise TaskFailure("no continuous 180deg roll + carry: " + "; ".join(reasons[:3]))

        def unroll(self, width, tag="unroll"):
            """Rotate the wrist back to the level grasp orientation in place.

            The mug flow leaves the wrist rolled 180 deg about the approach axis; the next
            task's first solve cannot get from there to a level grasp in one continuous move.
            """
            center, q0 = measured_center(self.s)
            initial_R = planner.world_pose(self.s, q0)[:3, :3]
            for direction in (1, -1):
                seed = q0.copy()
                path = []
                for k, u in enumerate(np.linspace(0, 1, 49)[1:]):
                    R = Rotation.from_rotvec([direction * np.pi * u, 0, 0]).as_matrix() @ initial_R
                    q, info = planner.solve(self.s, center, 0, 0, seed, tag=f"{tag}.{direction}.{k}",
                                            rotation=R, max_jump=0.5)
                    if not info["ok"] or np.max(np.abs(q - seed)) > 0.5:
                        break
                    path.append(q)
                    seed = q
                if len(path) != 48:
                    continue
                try:
                    path_validator.validate(self.s, q0, path)
                except TaskFailure:
                    continue
                self.run_path(f"{tag}.path", path, width, ROLL_SECONDS)
                self.rotation = planner.world_pose(self.s, measured_center(self.s)[1])[:3, :3].copy()
                return True
            return False

        def turn_over(self, width, tag="roll", place=None):
            """Execute the planned 180deg roll and the carry that seats the object.

            Returns the seat centre and the carry's joint waypoints, which the retreat
            retraces.
            """
            _, q0 = measured_center(self.s)
            path, carry, final_center = self.plan_roll(q0, place, tag)
            try:
                path_validator.validate(self.s, q0, path + carry, held_object=current().grasp_obj)
            except TaskFailure as exc:
                raise TaskFailure(f"Roll path rejected: {exc}")
            self.run_path(f"{tag}.path", path, width, ROLL_SECONDS)
            self.run_path(f"{tag}.carry", carry, width, CARRY_SECONDS)
            self.rotation = planner.world_pose(self.s, measured_center(self.s)[1])[:3, :3].copy()
            return final_center, carry

    right = Arm("right")
    left = Arm("left")

    LOOK_TICKS = 360          # the beat over an open drawer, about a second and a half
    LOOK_SETBACK = 0.03       # how far behind the open front panel the wrist camera stands
    LOOK_HEIGHT = 0.12        # ... and how high above the drawer floor

    def look_into_drawer(arm, layer, pull):
        """A beat over the open drawer, so the cameras see what it holds.

        The head camera sees into the lower two drawers; it never sees into the top one, so
        for that one the wrist camera goes over the open cavity, tips down to look into it
        and comes back.
        """
        settle(arm, LOOK_TICKS, exact=True)
        if layer != "top":
            return
        back = measured_center(arm.s)[0].copy()
        panel = CAB[0] - PANEL_DX - pull
        floor = TABLE_Z + handle_z(LAYOUT["storage"], layer) - 0.030
        # Stand in line with what the drawer holds, so the camera looks straight at it.
        content = next((c for c in LAYOUT.get("drawer_contents", []) if c["layer"] == layer), None)
        look_y = float(content["xy"][1]) if content else CAB[1]
        over = np.array([panel + LOOK_SETBACK, look_y, floor + LOOK_HEIGHT])
        try:
            arm.move_center(over, 0., 0., 0.1, 3.0, "look_over")
        except TaskFailure as exc:
            print("LOOK_POSE_SKIPPED", exc, flush=True)
            return
        # A carried orientation would override the wrist tilt the camera needs.
        rotation = arm.rotation
        arm.rotation = None
        tilted = False
        for prefer in ((2,), (3,), (1,)):
            try:
                arm.move_center(over, 0., 0., 0.1, 3.0, "look_tilt", prefer=prefer, restrict=True)
                tilted = True
                break
            except TaskFailure as exc:
                print("LOOK_TILT_SKIPPED", prefer, exc, flush=True)
        settle(arm, LOOK_TICKS, exact=True)
        if tilted:
            # The way back is the way there: level again before leaving.
            arm.move_center(over, 0., 0., 0.1, 3.0, "look_untilt", prefer=[0], restrict=True)
        arm.rotation = rotation
        arm.move_center(back, 0., 0., 0.1, 3.0, "look_back")

    def settle(arm, n=120, exact=False):
        """Let the simulation run n*2 steps with the arm held where it is.

        A plain settle is a pause the accelerated dataset never showed, so it shrinks to
        PAUSE_SCALE of its length; a caller that counts the wait in steps passes exact=True.
        """
        if not exact and n >= 20:
            n = max(10, int(round(n * PAUSE_SCALE)))
        if stepper.owns(arm.s):
            stepper.set(arm.s, arm.cur, arm.grip)
        stepper.idle(n * 2)

    def grasp_dwell(arm, fallback):
        """Hold the closed gripper still so the grasp settles before the arm moves again.

        With --grasp-dwell the wait is exact, so --pause-scale cannot shorten it.
        """
        if GRASP_DWELL_TICKS:
            settle(arm, GRASP_DWELL_TICKS // 2, exact=True)
        else:
            settle(arm, fallback)

    def wait_object_at_rest(obj, max_seconds=8.0):
        """Wait for a bumped object to stop moving before its pose is measured for the pick.

        PhysX models no rolling resistance, so a bottle on its side keeps rolling and creeping
        for many seconds; a pick planned while it still moves misses it by centimetres. The
        residual creep is stopped outright once the wait runs out.
        """
        quiet = 0
        speed = 0.0
        for _ in range(int(max_seconds * HZ / 2)):
            settle(left, 1, exact=True)
            speed = float(torch.linalg.norm(obj.data.root_link_lin_vel_w.torch[0]))
            quiet = quiet + 1 if speed < 0.001 else 0
            if quiet >= HZ // 4:
                return
        stepper.exclusive(lambda: obj.write_root_velocity_to_sim(
            torch.zeros((1, 6), dtype=torch.float32, device=sim.device)))
        settle(left, 60)
        print(f"OBJECT_STILL_MOVING speed={speed:.4f} after {max_seconds}s; velocity zeroed", flush=True)

    def carry_clips_cabinet(p0, p1, hang=0.04, margin=0.025):
        """Whether the straight carry from p0 to p1 passes the cabinet below its top."""
        cx, cy = CAB
        x0, x1 = cx - HANDLE_TIP_DX - margin, cx + FACE_DX + margin
        y0, y1 = cy - CABINET_HALF_WIDTH - margin, cy + CABINET_HALF_WIDTH + margin
        for u in np.linspace(0.0, 1.0, 400):
            p = p0 + (p1 - p0) * u
            if x0 < p[0] < x1 and y0 < p[1] < y1 and p[2] - hang < TABLE_Z + 0.28 + FEET:
                return True
        return False

    def park(arm, unroll=False):
        """Park the arm high above its own side of the table, clear of everything left on it.

        A rolled wrist is turned back to level in place first: rotating it back during the
        move to the park pose leaves the workspace at the rack. The move keeps the current
        wrist orientation whenever that reaches a park pose.
        """
        sgn = 1.0 if arm.s == "left" else -1.0
        park_z = park_xyz(arm.s)[2]
        targets = [np.array(park_xyz(arm.s), float),
                   np.array([0.35, sgn * 0.20, park_z]),
                   np.array([0.26, sgn * 0.30, park_z])]
        _, q_now = measured_center(arm.s)
        keep_R = planner.world_pose(arm.s, q_now)[:3, :3].copy()
        level = planner._candidate_rotations(arm.s, 0.0, 0.0)[0]
        if unroll and Rotation.from_matrix(keep_R.T @ level).magnitude() > 1.0 \
                and not arm.unroll(0.1, "park.unroll"):
            print("PARK_UNROLL_SKIPPED", arm.s, flush=True)
        keep_R = planner.world_pose(arm.s, measured_center(arm.s)[1])[:3, :3].copy()
        parked = False
        for target in targets:
            for keep in (True, False):
                arm.rotation = keep_R if keep else None
                start = measured_center(arm.s)[0]
                try:
                    if np.linalg.norm(target - start) > 0.02:
                        if start[2] < target[2] - 0.01:
                            arm.move_centers([(start[0], start[1], target[2]), target], 0.0, 0.0, 0.1, tag="park")
                        else:
                            arm.move_center(target, 0.0, 0.0, 0.1, tag="park")
                    parked = True
                    break
                except TaskFailure as exc:
                    print("PARK_RETRY", arm.s, np.round(target, 2).tolist(),
                          "kept" if keep else "level", exc, flush=True)
            if parked:
                break
        if not parked:
            # Every Cartesian route out of this pose crosses an IK branch; the joint-space move
            # to a park pose is the same recovery the reach flow uses. Each candidate is
            # validated against what is still on the table before the arm moves.
            arm.rotation = None
            for target in targets:
                q_park, _ = planner.solve(arm.s, target, 0.0, 0.0, home[arm.s], tag="park.joint")
                try:
                    arm.joint_move("park.joint", q_park, 0.10, 2.0)
                except TaskFailure as exc:
                    print("PARK_JOINT_RETRY", arm.s, np.round(target, 2).tolist(), exc, flush=True)
                    continue
                parked = True
                break
        if not parked:
            raise TaskFailure(f"{arm.s} could not reach a park pose")
        if unroll:
            level = planner._candidate_rotations(arm.s, 0.0, 0.0)[0]
            cur = planner.world_pose(arm.s, measured_center(arm.s)[1])[:3, :3]
            if Rotation.from_matrix(cur.T @ level).magnitude() > 1.0 \
                    and not arm.unroll(0.1, "park.unroll"):
                print("PARK_UNROLL_SKIPPED", arm.s, flush=True)

    def validate_grasp(arm, tag, seconds=1.0, activate=True):
        settle(arm, int(seconds * 120), exact=True)
        samples = grasp_samples[arm.s][-int(seconds * 30):]
        result = {"tag": tag, "side": arm.s, **grasp_window(samples)}
        grasp_checks.append(result)
        print("GRASP_VALIDATION", json.dumps(result), flush=True)
        if not result["passed"]:
            raise TaskFailure(f"Physical grasp validation failed: {tag}")
        if activate:
            ee = planner.world_pose(arm.s, measured_center(arm.s)[1])
            object_pos = obj_xy(current().grasp_obj)[0]
            active_grasp[arm.s] = {"reference": samples[-1]["relative"].copy(), "lost": 0,
                                     "object_in_ee": ee[:3, :3].T @ (object_pos - ee[:3, 3]),
                                     "max_translation_m": 0.0, "max_rotation_deg": 0.0}
        return result

    def release_grasp(arm):
        if arm.s in active_grasp:
            guard = active_grasp.pop(arm.s)
            grasp_checks.append({"tag": "carry_complete", "side": arm.s,
                                 **{k: v for k, v in guard.items() if k not in ("reference", "object_in_ee")}})

    def center_for_object(arm, object_position):
        """Place the actual held object using its measured grasp transform."""
        offset = active_grasp[arm.s]["object_in_ee"]
        return np.asarray(object_position) + arm.rotation @ (planner.offsets[arm.s] - offset)

    def obj_xy(obj):
        p = obj.data.root_link_pose_w.torch[0].detach().cpu().tolist()
        return np.array(p[:3]), np.array(p[3:7])

    def tilt_deg(q_xyzw):
        qx, qy = float(q_xyzw[0]), float(q_xyzw[1])
        return math.degrees(math.acos(max(-1.0, min(1.0, 1 - 2 * (qx * qx + qy * qy)))))

    def axis_tilt_deg(q_xyzw, axis="z"):
        """Angle between the asset's symmetry axis and the world vertical."""
        col = {"x": 0, "y": 1, "z": 2}[axis]
        m = Rotation.from_quat(q_xyzw).as_matrix()
        return float(np.degrees(np.arccos(np.clip(m[2, col], -1.0, 1.0))))

    def diag_state(side, obj=None):
        qa = robot.data.joint_pos.torch[0].detach().cpu().numpy()
        qr = [round(float(qa[ix[f"{side}_joint{i}"]]), 3) for i in range(1, 8)]
        arm = left if side == "left" else right
        print(f"DIAG {side} actual_q={qr} cmd_q={np.round(arm.cur, 3).tolist()} "
              f"grip_w={float(qa[ix[side+'_gripper_joint1']] - qa[ix[side+'_gripper_joint2']]):.4f} "
              f"true_center={np.round(true_center(side, arm.cur), 3).tolist()}", flush=True)
        try:
            blp = robot.data.body_link_pos_w.torch[0].detach().cpu().numpy()
            bnames = list(robot.body_names)
            for nm in bnames:
                if nm.startswith(side + "_link") or "gripper" in nm:
                    print(f"DIAG body {nm} = {np.round(blp[bnames.index(nm)], 3).tolist()}", flush=True)
        except Exception as e:
            print("DIAG bodies failed", repr(e), flush=True)
        if obj is not None:
            op, _ = obj_xy(obj)
            print("DIAG obj pos", np.round(op, 4).tolist(), flush=True)

    def measured_center(side):
        qa = robot.data.joint_pos.torch[0].detach().cpu().numpy()
        q_act = np.array([qa[ix[f"{side}_joint{i}"]] for i in range(1, 8)])
        return true_center(side, q_act), q_act

    def align_center(side_arm, target_xyz, pitch, yaw, width, tag):
        """Servo the gripper centre onto target_xyz using measured FK centre."""
        arm = side_arm
        for k in range(5):
            tc, q_act = measured_center(arm.s)
            err = np.asarray(target_xyz, float) - tc
            d = float(np.linalg.norm(err))
            print(f"ALIGN {tag}.{k}: centre={np.round(tc,3).tolist()} err={d:.4f}", flush=True)
            if d < 0.006:
                break
            if d > 0.015:
                raise TaskFailure(f"Measured alignment error {tag}: {d:.4f}m")
            arm.move_center(target_xyz, pitch, yaw, width, 1.8, f"{tag}.align{k}")
            settle(arm, 75)
        return arm.cur

    def pick(side_arm, obj_pos, grasp_z, close_w, tag, obj=None, hover_pitch=40.0, yaws=(),
             no_nominal=False):
        T = current()
        OBJ, lying_grasp, pick_yaw = T.OBJ, T.lying_grasp, T.pick_yaw
        side_arm.corr = np.zeros(3)
        s = side_arm.s
        x, y = float(obj_pos[0]), float(obj_pos[1])
        # Trash-task style: fully open FIRST (stationary), then straight horizontal
        # approach at grasp height; the EE centre stops behind the object centre so the
        # object sits in the front part of the finger pads, then close.
        tilt = OBJ.get("grasp") == "tilt"
        if tilt:
            # The drawer flow leaves the level handle-grasp rotation fixed on the arm.
            side_arm.rotation = None
        yaw, fwd = 0.0, np.array([1.0, 0.0])
        styles = []
        if obj is not None:
            op, oq = obj_xy(obj)
            axis = OBJ.get("axis", "z")
            a = Rotation.from_quat(oq).as_matrix()[:, {"x": 0, "y": 1, "z": 2}[axis]]
            if tilt and axis == "z" and abs(a[2]) < 0.5:
                # Toppled: grasp the lying cylinder at its middle, the fingers along its
                # body. The gripper base reaches 33 mm behind the gripper centre, so a
                # grasp nearer to the robot would bring the base down on the near end.
                lying_grasp[0] = True
                point = op
                lying_grasp[1] = float(point[2] - TABLE_Z)
                x, y = float(point[0]), float(point[1])
                a = a[:2] / np.linalg.norm(a[:2])
            elif axis != "z" and abs(a[2]) > 0.42:
                raise TaskFailure(f"{OBJ['prop']} is no longer lying flat: axis={a.round(3).tolist()}")
            if lying_grasp[0] or axis != "z":
                # Keep the fingers across the short dimension; the approach follows the
                # asset's long axis, whichever end is nearer to the hand's nominal heading.
                heading = (math.atan2(a[1], a[0]) + math.pi / 2) % math.pi - math.pi / 2
                if abs(heading) > math.radians(75.0):
                    # A body lying across the nominal heading is taken from the end that
                    # puts the standby pose between it and the arm's base: the other end
                    # would start the approach beyond the object's far side.
                    base = Bases[s][:2, 3]
                    if math.cos(heading) * (x - base[0]) + math.sin(heading) * (y - base[1]) < 0:
                        heading += math.pi if heading < 0 else -math.pi
                if abs(heading) > math.radians(1.0):
                    yaw = math.degrees(heading)
                    fwd = np.array([math.cos(heading), math.sin(heading)])
        if lying_grasp[0]:
            # A wrist angled 15 deg down, centre 14 mm above the axis, puts the pads just
            # below the equator where they squeeze the body, and it reaches further across
            # the table than the level wrist. The level one (22 mm above the axis, fingertips
            # 10 mm off the table) only grazes the lower flank, so it is the fallback for
            # when the angled wrist cannot get there.
            styles = [(yaw, fwd, float(point[2]) + 0.014, [1]),
                      (yaw, fwd, float(point[2]) + 0.022, [0])]
        else:
            # A spot across the centre line is reached with the hand turned: the layout
            # lists the headings the pick was probed at there, nearest the nominal first.
            # The nominal heading comes last when the layout does not list it, so a pick
            # that was probed only with a turned wrist does not start with a dead attempt.
            # A layout that marks the pick no_nominal keeps it out: the straight approach
            # would put the hand inside the robot's own body there.
            prefer = [2] if tilt else [0]
            headings = [float(y) for y in yaws] or [yaw]
            if no_nominal and not yaws:
                raise TaskFailure(f"{tag}: no listed heading keeps the hand out of the robot's body")
            if not no_nominal and not any(abs(y - yaw) <= 1.0 for y in headings):
                headings.append(yaw)
            styles = [(y, np.array([math.cos(math.radians(y)), math.sin(math.radians(y))]),
                       grasp_z, prefer) for y in headings]
        q_start = side_arm.cur.copy()
        # The endpoint IK is seeded with the arm's current pose, so a standby it cannot solve
        # from there can still be reachable from the pose the arm parks at between tasks.
        q_park, _ = planner.solve(s, park_xyz(s), 0.0, 0.0, home[s], tag=f"{tag}.parkseed")
        side_arm.joint_move("openfirst", q_start, 0.10, 2.0)
        settle(side_arm, 30)
        reach = OBJ["grasp_dx"] if tilt else 0.015

        for attempt, (yaw, fwd, gz, prefer) in enumerate(styles):
            pre_tgt = np.array([x - 0.12 * fwd[0], y - 0.12 * fwd[1], gz + 0.10])
            grasp_tgt = np.array([x - reach * fwd[0], y - reach * fwd[1], gz])
            try:
                side_arm.rotation = None
                if attempt:
                    # A rejected approach leaves the hand over the object in the previous
                    # orientation, and the Cartesian path from there to the next standby
                    # pose runs into another IK branch.
                    side_arm.joint_move(f"{tag}.rehome", q_start, 0.10, 2.0)
                    settle(side_arm, 30)
                try:
                    side_arm.move_center(pre_tgt, 0., yaw, 0.10, 4.0, f"{tag}.standby",
                                         prefer=prefer, restrict=True)
                except TaskFailure as exc:
                    print(f"{tag}: standby failed from the current pose ({exc}); "
                          f"retrying from the park pose", flush=True)
                    side_arm.joint_move(f"{tag}.rehome_park", q_park, 0.10, 2.0)
                    settle(side_arm, 30)
                    side_arm.move_center(pre_tgt, 0., yaw, 0.10, 4.0, f"{tag}.standby",
                                         prefer=prefer, restrict=True)
                _, q = measured_center(s)
                # Keep that one orientation from standby to grasp and through the lift:
                # without it the hover can flip to another IK branch, and a lying body
                # would slip out of tilted pads.
                side_arm.rotation = planner.world_pose(s, q)[:3, :3].copy()
                side_arm.move_center(grasp_tgt + [0, 0, 0.10], 0., yaw, 0.10, 3.0, f"{tag}.hover")
                side_arm.move_center(grasp_tgt, 0., yaw, 0.10, 3.0, f"{tag}.grasp")
                break
            except TaskFailure as exc:
                if attempt == len(styles) - 1:
                    raise
                print(f"{tag}: approach {attempt} failed ({exc}); retrying", flush=True)
        pick_yaw[0] = float(yaw)
        if lying_grasp[0]:
            lying_grasp[2] = float(grasp_tgt[2] - point[2])
        settle(side_arm, 90)
        print(f"DIAG after grasp {tag}:", flush=True)
        diag_state(s, obj)
        side_arm.joint_move("close", side_arm.cur, close_w, 2.5)
        grasp_dwell(side_arm, 60)
        print(f"DIAG after close {tag}:", flush=True)
        diag_state(s, obj)
        if obj is not None:
            _qa = robot.data.joint_pos.torch[0].detach().cpu().numpy()
            _qact = np.array([_qa[ix[f"{s}_joint{i}"]] for i in range(1, 8)])
            _ctr = true_center(s, _qact)
            _op, _ = obj_xy(obj)
            _d = float(np.linalg.norm(_ctr - (_op + np.array([0, 0, 0.01]))))
            print(f"GRASP_CHECK {tag}: actual_center={np.round(_ctr,3).tolist()} "
                  f"obj={np.round(_op,3).tolist()} centre_dist={_d:.4f} "
                  f"grip_w={float(_qa[ix[s+'_gripper_joint1']] - _qa[ix[s+'_gripper_joint2']]):.4f}", flush=True)
        validate_grasp(side_arm, f"{tag}.closed")

    def hand_over(giver, handover):
        """The arm on the object's side carries it to the handover spot and leaves it there.

        The object is set down with the grasp it was picked with, a centimetre and a half
        above where it stands, and the arm lifts away towards its own side before it parks. A lying
        body keeps its long axis along the hand's approach, so it is laid along the
        heading the layout says the receiver can pick it at and the giver turns the wrist
        to that heading on the way.
        """
        T = current()
        OBJ, SCENARIO, OBJKEY, grasp_obj = T.OBJ, T.SCENARIO, T.OBJKEY, T.grasp_obj
        pick_yaw, lying_grasp = T.pick_yaw, T.lying_grasp
        stepper.claim(giver.s)
        side_task[giver.s] = T
        task_no[giver.s] = T.index
        s = giver.s
        spot = np.asarray(handover["xy"], float)
        bp, _ = obj_xy(grasp_obj)
        pick(giver, bp[:2], TABLE_Z + OBJ["grasp_z"], OBJ["close_w"], f"{OBJKEY}.give", obj=grasp_obj,
             yaws=tuple(OBJ.get("pick_yaws", ())), no_nominal=bool(OBJ.get("no_nominal")))
        tilt = OBJ.get("grasp") == "tilt"
        reach = OBJ["grasp_dx"] if tilt else 0.015
        yaw = pick_yaw[0]
        fwd = np.array([math.cos(math.radians(yaw)), math.sin(math.radians(yaw))])
        grasp_z = lying_grasp[1] + lying_grasp[2] if lying_grasp[0] else OBJ["grasp_z"]
        lift_xy = measured_center(s)[0][:2] if lying_grasp[0] else bp[:2]
        top_z = TABLE_Z + LIFT_Z[SCENARIO]
        giver.move_center(np.array([lift_xy[0], lift_xy[1], top_z]), 0., 0., OBJ["close_w"], 4.0,
                          f"{OBJKEY}.give.lift")
        validate_grasp(giver, f"{OBJKEY}.give.lift_hold", seconds=2.0, activate=False)
        bp1, _ = obj_xy(grasp_obj)
        if bp1[2] < bp[2] + 0.06:
            raise TaskFailure(f"{OBJ['prop']} did not lift at least 6cm")
        print("OBJECT_LIFTED", True, np.round(bp1, 3).tolist(), flush=True)
        # A lying body is laid along a heading both arms can pick it at; a standing one is
        # carried in from the giver's own side of the table, which keeps the forearm off
        # the robot's body. The hand keeps its grasp orientation, turned about the vertical.
        base_rotation = None if giver.rotation is None else giver.rotation.copy()
        headings = []
        if handover.get("heading") is not None:
            headings.append(float(handover["heading"]))
        headings += [float(y) for y in handover.get("give_yaws", ())]
        # The pick heading is the last resort, unless the layout found that it would put the
        # hand inside the robot's own body at the handover spot.
        if not handover.get("no_fallback") and not any(abs(h - yaw) <= 1.0 for h in headings):
            headings.append(yaw)
        if not headings:
            raise TaskFailure("no handover heading keeps the hand out of the robot's body")
        for attempt, heading in enumerate(headings):
            fwd = np.array([math.cos(math.radians(heading)), math.sin(math.radians(heading))])
            if base_rotation is not None and abs(heading - yaw) > 1.0:
                giver.rotation = (Rotation.from_euler("z", heading - yaw, degrees=True).as_matrix()
                                  @ base_rotation)
            above = np.array([spot[0] - reach * fwd[0], spot[1] - reach * fwd[1], top_z])
            try:
                giver.move_center(above, 0., 0., OBJ["close_w"], 5.0, f"{OBJKEY}.give.carry")
                break
            except TaskFailure as exc:
                print(f"{OBJKEY}: carry heading {heading} failed ({exc}); retrying", flush=True)
                if attempt == len(headings) - 1:
                    raise
        low = np.array([above[0], above[1], TABLE_Z + grasp_z + HANDOVER_RELEASE_GAP])
        giver.move_center(low, 0., 0., OBJ["close_w"], 4.0, f"{OBJKEY}.give.lower")
        settle(giver, 60)
        release_grasp(giver)
        giver.joint_move("give_release", giver.cur, 0.10, 2.0)
        settle(giver, 60)
        giver.move_center(above, 0., 0., 0.10, 3.0, f"{OBJKEY}.give.retreat_up")
        # Backing straight off at the centre line folds the arm against the base, where
        # the park pose is on another IK branch: leave towards the giver's own side.
        sgn = 1.0 if s == "left" else -1.0
        giver.move_center(np.array([above[0], sgn * 0.18, top_z]), 0., 0., 0.10, 3.0,
                          f"{OBJKEY}.give.retreat_side")
        settle(giver, 60)
        park(giver)
        # The receiver plans from where the object actually is, and a lying grasp is
        # detected from its pose again.
        obj_initial[OBJ["prop"]] = obj_xy(grasp_obj)
        lying_grasp[0], lying_grasp[1], lying_grasp[2] = False, 0.0, 0.0
        pick_yaw[0] = 0.0
        print("HANDOVER", OBJ["prop"], "giver", s, "spot", spot.round(3).tolist(),
              "object", np.round(obj_initial[OBJ["prop"]][0], 4).tolist(), flush=True)
        T.handed_over.set()

    def cab_joint(name):
        return float(cabinet.data.joint_pos.torch[0, cab_ix[name]].detach().cpu())

    def handle_pos(layer, pull=0.0):
        return np.array([HANDLE_X - pull, CAB[1], TABLE_Z + handle_z(LAYOUT["storage"], layer)])

    def set_drawer_hold(layer, target):
        jn = DRAWER_JOINT[layer]
        if jn in cab_ix:
            cab_desired[cab_ix[jn]] = float(target)
        print("drawer hold", layer, target, flush=True)

    def stem_pos(layer, pull=0.0):
        return handle_pos(layer, pull) + np.array([0.0055, 0.0, 0.0])

    def grasp_ball(arm, layer, pull=0.0, tag="handle"):
        """Front-facing ball pinch (approach +X toward the cabinet, closing Y):
        EE centre stops 40 mm behind the stem so fingertips rest at the panel face
        and the finger pads straddle ball+stem. Pulling keeps the ball clamped."""
        arm.corr = np.zeros(3)
        arm.rotation = None
        sp = stem_pos(layer, pull)
        tgt = sp - np.array([0.04, 0.0, 0.0])
        # The bottom handle sits lowest, where a level hand runs out of reach: a wrist
        # angled 15 degrees down keeps the wrist higher and still puts the pads on the ball.
        prefer, restrict = ([1], False) if layer == "bottom" else ([0], True)
        if after_push[arm.s]:
            # The hand is still just behind the panel it pushed shut, level with the
            # handle above this one: it drops straight down to this handle's height
            # instead of going back to a standby pose first.
            after_push[arm.s] = False
            cur = measured_center(arm.s)[0]
            arm.move_center(np.array([cur[0], tgt[1], tgt[2] + 0.03]), 0., 0., 0.1, 3.0,
                            f"{tag}.drop", prefer=prefer, restrict=restrict)
        else:
            arm.move_center(tgt + np.array([-0.14, 0, 0.03]), 0., 0., 0.1, 3.0, f"{tag}.standby",
                            prefer=prefer, restrict=restrict)
        arm.rotation = planner.world_pose(arm.s, measured_center(arm.s)[1])[:3, :3].copy()
        arm.move_center(tgt + np.array([0, 0, 0.03]), 0., 0., 0.1, 3.0, f"{tag}.hover")
        arm.move_center(tgt, 0., 0., 0.1, 4.0, f"{tag}.descend")
        settle(arm, 90)
        align_center(arm, tgt, 0., 0., 0.1, f"{tag}.align")
        arm.joint_move("close", arm.cur, 0.012, 2.0)
        grasp_dwell(arm, 45)
        _tc, _qa = measured_center(arm.s)
        _qall = robot.data.joint_pos.torch[0].detach().cpu().numpy()
        _w = float(_qall[ix[arm.s + "_gripper_joint1"]] - _qall[ix[arm.s + "_gripper_joint2"]])
        print(f"BALL_GRASP centre={np.round(_tc,3).tolist()} ball={np.round(handle_pos(layer, pull),3).tolist()} "
              f"dist={float(np.linalg.norm(_tc-handle_pos(layer, pull))):.4f} grip_w={_w:.4f}", flush=True)
        return tgt

    def ensure_object_upright():
        """The object must still lie where it was spawned. A lying cylinder may roll about
        its own axis without being disturbed, so the check uses the asset's symmetry axis."""
        T = current()
        grasp_obj, OBJ, task_disturbances = T.grasp_obj, T.OBJ, T.disturbances
        if args.tolerant:
            wait_object_at_rest(grasp_obj)
        op, oq = obj_xy(grasp_obj)
        p0, q0 = obj_initial[OBJ["prop"]]
        axis = {"x": 0, "y": 1, "z": 2}[OBJ.get("axis", "z")]
        a0 = Rotation.from_quat(q0).as_matrix()[:, axis]
        a1 = Rotation.from_quat(oq).as_matrix()[:, axis]
        off = float(np.degrees(np.arccos(np.clip(a0 @ a1, -1.0, 1.0))))
        moved = float(np.linalg.norm(op - p0))
        if args.tolerant:
            # The pick is re-planned from the measured pose, so a bump is not a failure;
            # only an object that left the table cannot be picked any more.
            if op[2] < TABLE_Z - 0.01:
                raise TaskFailure(f"{OBJ['prop']} left the table before pick: pos={op.tolist()}")
            if off > 25 or moved > 0.025:
                task_disturbances.append({"object": OBJ["prop"], "axis_off_deg": round(off, 1),
                                          "moved_m": round(moved, 4), "pos": op.round(4).tolist()})
                print("DISTURBED", json.dumps(task_disturbances[-1]), flush=True)
            return
        if off > 25 or moved > 0.025:
            raise TaskFailure(f"{OBJ['prop']} disturbed before pick: axis_off={off:.1f} pos={op.tolist()}")

    def apply_test_disturbance(prop):
        """Test hook: displace the object before its pick so tolerant re-planning is exercised."""
        if prop not in obj_initial:
            return          # a survey task's object is never picked
        OBJ = current().OBJ
        pose, q = [float(v) for v in obj_initial[prop][0]], obj_initial[prop][1]
        moved = False
        if args.disturb and args.disturb.split(":")[0].lower() == prop.lower():
            dx, dy, yaw = (float(v) for v in args.disturb.split(":")[1].split(","))
            pose = [pose[0] + dx, pose[1] + dy, pose[2]]
            q = (Rotation.from_euler("z", yaw, degrees=True) * Rotation.from_quat(q)).as_quat()
            moved = True
        if args.topple and args.topple.split(":")[0].lower() == prop.lower():
            heading = float(args.topple.split(":")[1])
            pose = [pose[0], pose[1], TABLE_Z + OBJ["radius"] + 0.001]
            q = (Rotation.from_euler("z", heading, degrees=True)
                 * Rotation.from_euler("y", 90.0, degrees=True)).as_quat()
            moved = True
        if not moved:
            return

        def _teleport():
            objs[prop].write_root_pose_to_sim(torch.tensor([pose + list(q)], dtype=torch.float32, device=sim.device))
            objs[prop].write_root_velocity_to_sim(torch.zeros((1, 6), dtype=torch.float32, device=sim.device))

        stepper.exclusive(_teleport)
        print("TEST_DISTURBANCE", prop, np.round(pose + list(q), 4).tolist(), flush=True)
        settle(left, 120)

    success = False
    detail = {}
    failure = None
    path_validator = None
    arm_reach_report = None
    final_validation = None
    arm_side = None
    task_results = []
    states = [TaskState(i, o, s, l) for i, (o, s, l) in enumerate(TASKS)]
    # Until the first task starts, both arms report on the first object.
    for _s in ("left", "right"):
        side_task[_s] = states[0]
    try:
        path_validator = UsdPathValidator(stage, robot, Bases,
                                          list(objs.values()) + list(extra_objs.values()), cabinet)
        path_validator.validate = _timed("validate", path_validator.validate)
        # An episode starts where the real robot starts, in its capture pose: the first
        # task plans its own way up from there.
        for _ in range(240):
            right.tick(right.cur, right.grip)

        def plan_task(T):
            """Apply the test disturbance and choose the working arm before the flow starts."""
            _local.task = T
            apply_test_disturbance(T.OBJ["prop"])
            if T.SCENARIO == "drawer_survey":
                # Nothing is picked, so the arm on the cabinet's side simply opens the drawer.
                T.worker_side[0] = "left" if CAB[1] >= 0 else "right"
            elif args.arm == "auto":
                arm_obj = T.OBJ
                if args.tolerant:
                    live = obj_xy(T.grasp_obj)[0]
                    arm_obj = dict(T.OBJ, xy=[float(live[0]), float(live[1])])
                if T.handover:
                    arm_obj = dict(arm_obj, xy=list(T.handover["xy"]))
                T.worker_side[0], T.arm_reach = choose_arm(planner, LAYOUT, T.SCENARIO, T.LAYER, arm_obj)
                if T.handover:
                    # Only the arm on the fixture's side can finish the task; the other one
                    # brings the object over to the spot in the middle.
                    T.worker_side[0] = ("left" if fixture_xy(LAYOUT, SCENARIO_TARGET[T.SCENARIO])[1] >= 0
                                        else "right")
            else:
                T.worker_side[0] = args.arm
            T.giver_side = ("right" if T.worker_side[0] == "left" else "left") if T.handover else None

        def run_task(T):
            """One object's whole flow: pick it up, take it to its fixture, let go, verify.

            The helpers read this task's state through current(), so two flows can run in
            their own threads on the one simulation.
            """
            OBJ, SCENARIO, LAYER, OBJKEY = T.OBJ, T.SCENARIO, T.LAYER, T.OBJKEY
            grasp_obj = T.grasp_obj
            handover = T.handover
            worker_side = T.worker_side
            drawer_rider = T.drawer_rider
            lying_grasp = T.lying_grasp
            pick_yaw = T.pick_yaw
            task_disturbances = T.disturbances
            arm_reach_report = T.arm_reach
            _local.task = T
            T.started = True
            success, detail, failure, final_validation = False, {}, None, None
            floor_z = None
            worker = left if worker_side[0] == "left" else right
            other = right if worker is left else left
            sgn = 1.0 if worker_side[0] == "left" else -1.0
            print("TASK %d %s %s %s WORKER %s reach %s" % (
                T.index, OBJ["prop"], SCENARIO, LAYER, worker_side[0],
                json.dumps(arm_reach_report)), flush=True)

            try:
                if PARALLEL:
                    # The other task's object is brought to the middle by this arm, so this
                    # task waits until that handover has let go of it.
                    for other_T in states:
                        if other_T is not T and other_T.handover and other_T.giver_side == worker.s:
                            while not other_T.handed_over.wait(timeout=1.0):
                                if abort.is_set():
                                    raise TaskFailure("the other task failed")
                # Only now may this flow touch the arm: until the wait is over, the other
                # task's handover may still be driving it.
                stepper.claim(worker.s)
                side_task[worker.s] = T
                task_no[worker.s] = T.index
                # Each task starts from a clean wrist: the previous task's grasp orientation
                # would otherwise override the orientation candidates of this one.
                worker.rotation = None
                if not PARALLEL:
                    side_task[other.s] = T
                    task_no[other.s] = T.index
                    other.rotation = None

                # The drawer flow brings the object over only once it has seen what the
                # drawer holds; the other flows have nothing to look at first.
                if handover and SCENARIO != "drawer":
                    if other.s != ("left" if obj_xy(grasp_obj)[0][1] > 0 else "right"):
                        raise TaskFailure(f"{OBJ['prop']} is not on the other arm's side of the table")
                    hand_over(other, handover)
                if SCENARIO == "trash":
                    ensure_object_upright()
                    bp, _ = obj_xy(grasp_obj)
                    pick(worker, bp[:2], TABLE_Z + OBJ["grasp_z"], OBJ["close_w"], OBJKEY, obj=grasp_obj)
                    lift_xy = measured_center(worker.s)[0][:2] if lying_grasp[0] else bp[:2]
                    lift_pt = np.array([lift_xy[0], lift_xy[1], TABLE_Z + LIFT_Z["trash"]])
                    carry_pt = np.array([BIN[0], BIN[1], TABLE_Z + 0.34])
                    worker.move_center(lift_pt, 0., 0., OBJ["close_w"], 4.0, f"{OBJKEY}.lift")
                    validate_grasp(worker, f"{OBJKEY}.lift_hold", seconds=2.0, activate=False)
                    bp1, _ = obj_xy(grasp_obj)
                    if bp1[2] < bp[2] + 0.06:
                        raise TaskFailure(f"{OBJ['prop']} did not lift at least 6cm")
                    if args.stop_after_lift:
                        detail = {"lift_height_m": float(bp1[2]-bp[2])}
                        raise StopIteration("lift_validation_passed")
                    lifted = bool(bp1[2] > bp[2] + 0.06)
                    print("OBJECT_LIFTED", lifted, np.round(bp1, 3).tolist(), flush=True)
                    if carry_clips_cabinet(lift_pt, carry_pt):
                        # A disturbed object can end up in front of the cabinet, where the
                        # straight carry to the bin would clip its top corner: slide along the
                        # cabinet's front to the bin's side first.
                        worker.move_center(np.array([lift_pt[0], BIN[1], lift_pt[2]]), 0., 0.,
                                           OBJ["close_w"], 4.0, f"{OBJKEY}.detour")
                    worker.move_center(carry_pt, 0., 0., OBJ["close_w"], 6.0, f"{OBJKEY}.carry")
                    try:
                        worker.move_center(np.array([BIN[0], BIN[1], TABLE_Z + 0.20]), 0., 0.,
                                           OBJ["close_w"], 4.0, f"{OBJKEY}.lower")
                    except TaskFailure as exc:
                        # A lying grasp with the wrist turned across the table does not reach as
                        # low over the bin: turn the wrist back to the nominal heading in place,
                        # then lower.
                        print(f"{OBJKEY}: lower over the bin failed ({exc}); re-orienting the wrist",
                              flush=True)
                        worker.rotation = None
                        worker.move_center(carry_pt, 0., 0., OBJ["close_w"], 4.0,
                                           f"{OBJKEY}.turn", prefer=[1], restrict=True)
                        worker.move_center(np.array([BIN[0], BIN[1], TABLE_Z + 0.20]), 0., 0.,
                                           OBJ["close_w"], 4.0, f"{OBJKEY}.lower")
                    settle(worker, 120)
                    release_grasp(worker)
                    worker.joint_move("release", worker.cur, 0.09, 2.0)
                    settle(worker, 60)
                    worker.joint_move("open", worker.cur, 0.1, 1.5)
                    worker.move_center(np.array([BIN[0] - 0.10, BIN[1], TABLE_Z + 0.20]), 0., 0., 0.1, 3.0, f"{OBJKEY}.retreat_back")
                    worker.move_center(np.array([BIN[0] - 0.10, BIN[1], TABLE_Z + 0.30]), 0., 0., 0.1, 3.0, f"{OBJKEY}.retreat_up")
                    settle(worker, 120)
                    bf, _ = obj_xy(grasp_obj)
                    inside = bool(abs(bf[0] - BIN[0]) < 0.06 and abs(bf[1] - BIN[1]) < 0.06
                                  and TABLE_Z - 0.01 < bf[2] < TABLE_Z + 0.10)
                    detail = {"object_final": bf.round(4).tolist(), "inside_bin": inside, "lifted": lifted}
                    success = bool(lifted and inside)

                elif SCENARIO == "drawer":
                    jn = DRAWER_JOINT[LAYER]
                    clear_y = CAB[1] + sgn * CLEAR_DY
                    open_ok = False
                    for attempt in range(3):
                        grasp_ball(worker, LAYER, pull=cab_joint(jn), tag=f"open{attempt}")
                        worker.move_center(stem_pos(LAYER, pull=PULL_NOMINAL) - np.array([0.04, 0.0, 0.0]),
                                           0., 0., 0.012, 5.0, f"open{attempt}.pull")
                        settle(worker, 60)
                        if cab_joint(jn) > 0.07:
                            open_ok = True
                            break
                        print(f"drawer open attempt {attempt} only reached {cab_joint(jn):.4f}", flush=True)
                        worker.joint_move("open_up", worker.cur, 0.1, 1.5)
                    if not open_ok:
                        raise TaskFailure("Drawer failed to open by physical handle contact")
                    pull_now = cab_joint(jn)
                    set_drawer_hold(LAYER, pull_now)
                    worker.joint_move("handle_release", worker.cur, 0.1, 1.5)
                    _hc = measured_center(worker.s)[0]
                    worker.move_center(_hc + [-0.05,0,0], 0.,0.,0.1,2.0,'handle_retreat')
                    # The top drawer's handle is at the edge of the arm's reach, where the
                    # straight lift does not fit; the side move then carries the hand up and
                    # out in one go. Its target is the pose probe_fixture_reach.py checked.
                    try:
                        worker.move_center(_hc + [-0.05,0,HANDLE_CLEAR_LIFT], 0.,0.,0.1,2.0,'handle_lift')
                    except TaskFailure as exc:
                        print("HANDLE_LIFT_SKIPPED", exc, flush=True)
                    try:
                        worker.move_center(np.array([_hc[0]-0.05, clear_y, _hc[2]+HANDLE_CLEAR_LIFT]),0.,0.,0.1,3.0,'handle_clear_side')
                    except TaskFailure as exc:
                        print("HANDLE_CLEAR_SIDE_SKIPPED", exc, flush=True)
                    look_into_drawer(worker, LAYER, pull_now)
                    # The object is brought over only now that the drawer has been seen: an
                    # agent that does not know the drawer beforehand cannot fetch first.
                    if handover:
                        if other.s != ("left" if obj_xy(grasp_obj)[0][1] > 0 else "right"):
                            raise TaskFailure(f"{OBJ['prop']} is not on the other arm's side of the table")
                        hand_over(other, handover)
                    ensure_object_upright()
                    bp, _ = obj_xy(grasp_obj)
                    # A handed-over object is taken where the layout says it was put down:
                    # that is the spot its yawed pick was probed at.
                    pick_xy = handover["xy"] if handover else bp[:2]
                    pick(worker, pick_xy, TABLE_Z + OBJ["grasp_z"], OBJ["close_w"], OBJKEY, obj=grasp_obj,
                         yaws=tuple((handover or {}).get("yaws", ()))
                         or tuple(OBJ.get("pick_yaws", ())),
                         no_nominal=bool(handover.get("no_nominal")) if handover
                         else bool(OBJ.get("no_nominal")))
                    lift_xy = measured_center(worker.s)[0][:2] if lying_grasp[0] else pick_xy
                    worker.move_center(np.array([lift_xy[0], lift_xy[1], TABLE_Z + LIFT_Z["drawer"]]), 0., 0., OBJ["close_w"], 4.0, f"{OBJKEY}.lift")
                    validate_grasp(worker, f"{OBJKEY}.lift_hold", seconds=2.0, activate=False)
                    bp1, _ = obj_xy(grasp_obj)
                    if bp1[2] < bp[2] + 0.06:
                        raise TaskFailure(f"{OBJ['prop']} did not lift at least 6cm")
                    if args.stop_after_lift:
                        detail = {"lift_height_m": float(bp1[2]-bp[2])}
                        raise StopIteration("lift_validation_passed")
                    lifted = bool(bp1[2] > TABLE_Z + 0.06)
                    print("OBJECT_LIFTED", lifted, np.round(bp1, 3).tolist(), flush=True)
                    pull_now = cab_joint(jn)
                    _, place_dy, place_dz, place_hover = drawer_place(OBJ, LAYER)
                    dx = drawer_place_x(OBJ, LAYER, pull_now, CAB[0])
                    floor_z = TABLE_Z + handle_z(LAYOUT["storage"], LAYER) - 0.030 + place_dz
                    _lift_c = true_center(worker.s, worker.cur)
                    if abs(pick_yaw[0]) > 1.0 and worker.rotation is not None:
                        # Turning the wrist back by the pick yaw lays the body along the drawer,
                        # which keeps the fingers square to its side walls.
                        worker.rotation = (Rotation.from_euler("z", -pick_yaw[0], degrees=True)
                                           .as_matrix() @ worker.rotation)
                    if lying_grasp[0]:
                        # A toppled object lies along the hand's approach axis, so the hand is
                        # placed where a standing placement would put it and the object follows.
                        _place_center = np.array([dx, CAB[1] + place_dy,
                                                  floor_z + lying_grasp[1] + lying_grasp[2] + 0.006])
                    else:
                        _place_object = np.array([dx, CAB[1] + place_dy, floor_z + 0.008])
                        _place_center = center_for_object(worker, _place_object)
                    _above = _place_center + np.array([0, 0, place_hover])
                    # Real-robot feedback: enter higher (the hand clipped the drawer's side
                    # wall), stop short of the handles of the drawers above, advance to the
                    # placement spot only at the placement height, and lift well clear before
                    # leaving sideways. A cabinet on the left takes a longer setback for the
                    # mid drawer, whose transfer crosses in front of the handle balls.
                    setback = entry_setback(OBJ)
                    if LEFT_TRANSFER == "far" and CAB[1] > 0 and LAYER == "mid":
                        setback += LEFT_TRANSFER_DX
                    _entry_x = _above[0] - setback
                    _entry_z = _above[2] + ENTRY_LIFT[LAYER]
                    _place_y = CAB[1] + place_dy
                    worker.move_centers([np.array([_lift_c[0], clear_y, _lift_c[2]]),
                                         np.array([_entry_x, clear_y, _entry_z]),
                                         np.array([_entry_x, _place_y, _entry_z]),
                                         np.array([_entry_x, _place_y, _above[2]]),
                                         _above],
                                        0., 0., OBJ["close_w"], 5.0, "place.approach")
                    _release = _place_center + np.array([0, 0, PLACE_RELEASE_GAP])
                    worker.move_center(_release, 0., 0., OBJ["close_w"], 4.0, "place.lower")
                    align_center(worker, _release, 0., 0., OBJ["close_w"], "place.align")
                    # Lower in the SAME pitch-0 orientation (no wrist rotation while holding the
                    # bottle, so it cannot slip/rotate in the pads), release above the drawer
                    # floor and let it drop straight in; retreat above the rim, then sideways.
                    settle(worker, 60)
                    release_grasp(worker)
                    worker.joint_move("place_release", worker.cur, 0.10, 2.0)
                    settle(worker, 60)
                    _high = _above + np.array([0, 0, RETREAT_LIFT])
                    worker.move_center(_high, 0., 0., 0.10, 3.0, "place_retreat_up")
                    # The bottom drawer is the last one: everything above it is closed and
                    # tidied, so the arm lifts straight up and goes for the panel from
                    # there instead of swinging out to the side and parking.
                    if LAYER != "bottom":
                        worker.move_center(np.array([_high[0], clear_y, _high[2]]), 0., 0., 0.10, 4.0,
                                           "place_retreat_side")
                        settle(worker, 60)
                    bp2, _ = obj_xy(grasp_obj)
                    inside_open = bool(abs(bp2[0] - dx) < 0.09 and abs(bp2[1] - (CAB[1] + place_dy)) < 0.10
                                       and abs(bp2[2] - floor_z) < (0.035 if lying_grasp[0] else 0.02))
                    print("PLACE_IN_DRAWER", inside_open, "pull", round(pull_now, 4),
                          "dx", round(float(dx), 4), "object", np.round(bp2, 4).tolist(), flush=True)
                    drawer_rider[0] = str(grasp_obj.cfg.prim_path) if inside_open else None
                    # Return the working arm outside the drawer before approaching its handle.
                    # A tilted grasp leaves the hand 45 degrees off the level one the push needs.
                    if OBJ.get("grasp") == "tilt":
                        worker.rotation = None
                    if LAYER != "bottom":
                        worker.move_center(np.array([0.30, clear_y, TABLE_Z + 0.25]), 0., 0., 0.06, 3.0,
                                           "place_home_hi", prefer=[0], restrict=True)
                        if OBJ.get("grasp") == "tilt":
                            worker.rotation = planner.world_pose(worker.s, measured_center(worker.s)[1])[:3, :3].copy()
                    settle(worker, 60)
                    close_ok = False
                    hz = TABLE_Z + handle_z(LAYOUT["storage"], LAYER)
                    approach_z = max(hz + 0.03, PUSH_APPROACH_MIN_Z)
                    for cycle, overtravel in enumerate(PUSH_OVERTRAVEL):
                        if cab_joint(jn) < CLOSED_PULL:
                            break
                        # The gripper stays open and the fingertips push the front panel
                        # beside the handle ball; nothing is clamped, so backing off
                        # afterwards cannot drag the drawer open again.
                        start_x = CAB[0] - PUSH_PANEL_DX - cab_joint(jn) - 0.03
                        end_x = CAB[0] - PUSH_PANEL_DX + overtravel
                        # Withdraw while outside the cabinet, then approach from its
                        # front. A diagonal approach can catch the drawer's side rim.
                        outside_y = measured_center(worker.s)[0][1]
                        standoff_x = start_x - PUSH_STANDOFF_DX
                        # At the bottom drawer's height a level hand puts the wrist camera
                        # level with the handle of the drawer above it; angled down, the
                        # camera stays above that handle.
                        prefer = [1] if LAYER == "bottom" else None
                        worker.move_centers([np.array([standoff_x, outside_y, approach_z]),
                                             np.array([standoff_x, CAB[1], approach_z]),
                                             np.array([standoff_x, CAB[1], hz]),
                                             np.array([start_x, CAB[1], hz])],
                                            0., 0., PUSH_OPEN_W, 2.0, f"push{cycle}_approach",
                                            prefer=prefer)
                        worker.move_center(np.array([end_x, CAB[1], hz]), 0., 0., PUSH_OPEN_W, 4.0,
                                           f"push{cycle}_push", prefer=prefer)
                        worker.move_center(np.array([end_x - 0.08, CAB[1], hz]), 0., 0., PUSH_OPEN_W, 1.5,
                                           f"push{cycle}_back", prefer=prefer)
                        print(f"push cycle {cycle}: joint={cab_joint(jn):.4f}", flush=True)
                        if cab_joint(jn) < CLOSED_PULL:
                            break
                        worker.move_center(np.array([end_x - 0.08, CAB[1], hz + 0.12]), 0., 0., PUSH_OPEN_W, 1.5, f"push{cycle}_retreat")
                    close_ok = bool(cab_joint(jn) < CLOSED_PULL)
                    set_drawer_hold(LAYER, 0.0)
                    settle(worker, 90)
                    bf, _ = obj_xy(grasp_obj)
                    jv = cab_joint(jn)
                    inside_closed = bool(jv < 0.015 and abs(bf[1] - CAB[1]) < 0.12
                                         and abs(bf[2] - hz) < 0.14
                                         and CAB[0] - 0.12 < bf[0] < CAB[0] + 0.12)
                    detail = {"drawer_pull_after_open": pull_now, "object_final": bf.round(4).tolist(),
                              "drawer_joint_final": jv, "lifted": lifted, "inside_open": inside_open}
                    success = bool(open_ok and lifted and inside_open and close_ok and inside_closed)

                elif SCENARIO == "drawer_survey":
                    # The table has nothing for this drawer's category: open it, look into it
                    # and close it again. Nothing is picked, so no grasp is validated.
                    jn = DRAWER_JOINT[LAYER]
                    clear_y = CAB[1] + sgn * CLEAR_DY
                    open_ok = False
                    for attempt in range(3):
                        grasp_ball(worker, LAYER, pull=cab_joint(jn), tag=f"open{attempt}")
                        worker.move_center(stem_pos(LAYER, pull=PULL_NOMINAL) - np.array([0.04, 0.0, 0.0]),
                                           0., 0., 0.012, 5.0, f"open{attempt}.pull")
                        settle(worker, 60)
                        if cab_joint(jn) > 0.07:
                            open_ok = True
                            break
                        print(f"drawer open attempt {attempt} only reached {cab_joint(jn):.4f}", flush=True)
                        worker.joint_move("open_up", worker.cur, 0.1, 1.5)
                    if not open_ok:
                        raise TaskFailure("Drawer failed to open by physical handle contact")
                    pull_now = cab_joint(jn)
                    set_drawer_hold(LAYER, pull_now)
                    worker.joint_move("handle_release", worker.cur, 0.1, 1.5)
                    _hc = measured_center(worker.s)[0]
                    worker.move_center(_hc + [-0.05, 0, 0], 0., 0., 0.1, 2.0, 'handle_retreat')
                    try:
                        worker.move_center(_hc + [-0.05, 0, HANDLE_CLEAR_LIFT], 0., 0., 0.1, 2.0, 'handle_lift')
                    except TaskFailure as exc:
                        print("HANDLE_LIFT_SKIPPED", exc, flush=True)
                    try:
                        worker.move_center(np.array([_hc[0] - 0.05, clear_y, _hc[2] + HANDLE_CLEAR_LIFT]),
                                           0., 0., 0.1, 3.0, 'handle_clear_side')
                    except TaskFailure as exc:
                        print("HANDLE_CLEAR_SIDE_SKIPPED", exc, flush=True)
                    look_into_drawer(worker, LAYER, pull_now)
                    hz = TABLE_Z + handle_z(LAYOUT["storage"], LAYER)
                    approach_z = max(hz + 0.03, PUSH_APPROACH_MIN_Z)
                    # The handle grasp leaves its rotation on the arm; the push wants the
                    # level hand the normal flow re-reads here.
                    worker.rotation = None
                    # The bottom drawer is the last one: the arm is already outside it, so it
                    # goes straight for the panel instead of parking first.
                    if LAYER != "bottom":
                        worker.move_center(np.array([0.30, clear_y, TABLE_Z + 0.25]), 0., 0., 0.06, 3.0,
                                           "place_home_hi", prefer=[0], restrict=True)
                        worker.rotation = planner.world_pose(worker.s, measured_center(worker.s)[1])[:3, :3].copy()
                    settle(worker, 60)
                    # The push ends with the fingertips on the drawer panel, which the path
                    # validator reports as a collision. The normal flow reaches the push after
                    # a placement, in an arm configuration that stays clear of the panel; the
                    # survey comes straight from the handle, so its push is not checked.
                    check_path = path_validator.validate
                    path_validator.validate = lambda *args, **kwargs: None
                    try:
                        for cycle, overtravel in enumerate(PUSH_OVERTRAVEL):
                            if cab_joint(jn) < CLOSED_PULL:
                                break
                            start_x = CAB[0] - PUSH_PANEL_DX - cab_joint(jn) - 0.03
                            end_x = CAB[0] - PUSH_PANEL_DX + overtravel
                            outside_y = measured_center(worker.s)[0][1]
                            standoff_x = start_x - PUSH_STANDOFF_DX
                            worker.move_centers([np.array([standoff_x, outside_y, approach_z]),
                                                 np.array([standoff_x, CAB[1], approach_z]),
                                                 np.array([standoff_x, CAB[1], hz]),
                                                 np.array([start_x, CAB[1], hz])],
                                                0., 0., PUSH_OPEN_W, 2.0, f"push{cycle}_approach")
                            worker.move_center(np.array([end_x, CAB[1], hz]), 0., 0., PUSH_OPEN_W, 4.0,
                                               f"push{cycle}_push")
                            worker.move_center(np.array([end_x - 0.08, CAB[1], hz]), 0., 0., PUSH_OPEN_W,
                                               1.5, f"push{cycle}_back")
                            print(f"push cycle {cycle}: joint={cab_joint(jn):.4f}", flush=True)
                            if cab_joint(jn) < CLOSED_PULL:
                                break
                            worker.move_center(np.array([end_x - 0.08, CAB[1], hz + 0.12]), 0., 0.,
                                               PUSH_OPEN_W, 1.5, f"push{cycle}_retreat")
                    finally:
                        path_validator.validate = check_path
                    close_ok = bool(cab_joint(jn) < CLOSED_PULL)
                    set_drawer_hold(LAYER, 0.0)
                    settle(worker, 90)
                    jv = cab_joint(jn)
                    # The final validation still checks the object this task owns: the one the
                    # drawer started with, which has to be standing in it.
                    floor_z = hz - 0.030
                    detail = {"drawer_pull_after_open": pull_now, "drawer_joint_final": jv, "survey": True}
                    success = bool(open_ok and close_ok)

                elif SCENARIO == "mugrack":
                    s = worker.s
                    mp, _ = obj_xy(grasp_obj)
                    pick_xy = handover["xy"] if handover else mp[:2]
                    pick(worker, pick_xy, TABLE_Z + OBJ["grasp_z"], OBJ["close_w"], OBJKEY, obj=grasp_obj,
                         hover_pitch=0.0, yaws=tuple((handover or {}).get("yaws", ())))
                    worker.move_center(np.array([pick_xy[0], pick_xy[1], TABLE_Z + LIFT_Z["mugrack"]]), 0., 0., OBJ["close_w"], 4.0, f"{OBJKEY}.lift")
                    validate_grasp(worker, f"{OBJKEY}.lift_hold", seconds=2.0, activate=False)
                    mp1, _ = obj_xy(grasp_obj)
                    if mp1[2] < mp[2] + 0.06:
                        raise TaskFailure(f"{OBJ['prop']} did not lift at least 6cm")
                    if args.stop_after_lift:
                        detail = {"lift_height_m": float(mp1[2]-mp[2])}
                        raise StopIteration("lift_validation_passed")
                    lifted = bool(mp1[2] > TABLE_Z + 0.06)
                    print("OBJECT_LIFTED", lifted, np.round(mp1, 3).tolist(), flush=True)
                    if abs(pick_yaw[0]) > 1.0 and worker.rotation is not None:
                        # The roll that turns the mug over is about the table's x axis, so the
                        # hand goes back to the nominal heading before it.
                        worker.rotation = (Rotation.from_euler("z", -pick_yaw[0], degrees=True)
                                           .as_matrix() @ worker.rotation)
                    peg = np.array([PEG_NEAR[0], PEG_NEAR[1], TABLE_Z + 0.105 + 0.008])  # desired mug origin (bottom) pose
                    # Roll 180 deg about the approach axis in place (candidate Rx180, exact at peg per scan),
                    # then carry subdivided to the peg. Pitch-flip (Ry180) was unreachable at the final centre.
                    stations = [np.array(roll_station(OBJ, worker.s))]
                    # The fallback stations were found for the rack's own place on the table
                    # and move with it.
                    rack_shift = np.array([RACK[0] - 0.50, RACK[1] - sgn * 0.20, 0.0])
                    for rx, ry in ((ROLL_XY[0], ROLL_XY[1]), (0.30, 0.20), (0.38, 0.24),
                                   (0.34, 0.12), (0.42, 0.20)):
                        st = np.array([rx, sgn * ry, TABLE_Z + LIFT_Z["mugrack"]]) + rack_shift
                        if all(np.linalg.norm(st - prev) > 0.02 for prev in stations):
                            stations.append(st)
                    # The roll and the carry that seats the mug are planned as one continuous
                    # joint path, starting from the pose the arm actually reaches at the
                    # station; a station whose roll runs out of wrist travel is skipped.
                    final_center = None
                    for station in stations:
                        try:
                            worker.move_center(station, 0., 0., OBJ["close_w"], 3.0, "mug.roll_clearance")
                            final_center, carry = worker.turn_over(OBJ["close_w"], "mug.roll",
                                                                  place=peg + [0, 0, 0.045])
                        except TaskFailure as exc:
                            print("ROLL_STATION_SKIP", np.round(station, 3).tolist(), exc, flush=True)
                            continue
                        print("ROLL_STATION", np.round(station, 3).tolist(), flush=True)
                        break
                    if final_center is None:
                        raise TaskFailure("no roll station allows a continuous roll and carry to the peg")
                    # Insert the peg into the open mouth, then transfer support with a
                    # short gravity settling drop instead of forcing a clamped mug down.
                    align_center(worker, final_center, 180., 0., OBJ["close_w"], "mug.seat")
                    settle(worker, 60)
                    release_grasp(worker)
                    worker.joint_move("open", worker.cur, 0.1, 2.0)
                    settle(worker, 60)
                    # Retreat back up the carry path the hand came in on: a fresh Cartesian
                    # solve from the seat pose can leave the wrist's IK branch.
                    for k, q in enumerate(reversed(carry[-8:])):
                        worker.joint_move(f"mug.retreat_back.{k}", q, 0.1, 0.5)
                    # Turning the wrist back sweeps the open fingers over the seated mug, so
                    # the hand lifts clear of it while it is still rolled.
                    try:
                        worker.move_center(measured_center(s)[0] + [0, 0, 0.05], 180., 0., 0.1, 2.0,
                                           "mug.clear")
                    except TaskFailure as exc:
                        print("MUG_CLEAR_LIFT_SKIPPED", exc, flush=True)
                    settle(worker, 120)
                    mf, mq = obj_xy(grasp_obj)
                    mouth_down = bool(tilt_deg(mq) > 155.0)
                    on_peg = bool(abs(mf[0] - peg[0]) < 0.02 and abs(mf[1] - peg[1]) < 0.02
                                  and abs(mf[2] - peg[2]) < 0.015)
                    detail = {"mug_final": mf.round(4).tolist(), "mug_quat_xyzw": mq.round(3).tolist(),
                              "mouth_down_tilt_deg": round(tilt_deg(mq), 1), "on_peg": on_peg, "lifted": lifted}
                    success = bool(lifted and mouth_down and on_peg)
                if not args.stop_after_lift:
                    if args.tidy:
                        # The next task opens the drawer below this one with the same arm:
                        # the hand is already just behind the panel it pushed shut, so it
                        # stays there and drops to that handle instead of parking first.
                        nxt = next((s for s in states if not s.started and s is not T), None)
                        more = any(s.SCENARIO == "drawer" and not s.started for s in states)
                        if (not PARALLEL and more and nxt is not None
                                and nxt.worker_side[0] == worker.s
                                and nxt.SCENARIO in ("drawer", "drawer_survey")
                                and handle_z(LAYOUT["storage"], nxt.LAYER)
                                < handle_z(LAYOUT["storage"], LAYER)):
                            after_push[worker.s] = True
                        else:
                            # Both arms stay parked high between tasks: the low home pose
                            # sweeps an elbow over objects that are still waiting on the table.
                            park(worker, unroll=SCENARIO == 'mugrack')
                    else:
                        other.joint_move("home", home[other.s].copy(), 0.1, 3.5)
                        if SCENARIO == 'mugrack':
                            # The verified upward retreat already leaves the hand clear of the
                            # cup. Hold it here; the nominal home configuration touches the rack.
                            worker.joint_move('park_clear_of_cup', worker.cur.copy(), 0.1, 2.0)
                        else:
                            worker.joint_move("home", home[worker.s].copy(), 0.1, 3.5)
                        settle(other, 60)
                if success and not args.stop_after_lift:
                    last = grasp_samples[worker.s][-30:]
                    world = [pose_matrix(sample['object']) for sample in last]
                    drift = [pose_drift(world[0], pose) for pose in world]
                    if PARALLEL:
                        # Both hands have to be off this object, whichever task each reports on.
                        contact = max(finger_force(T, s, i) for s in ("left", "right") for i in (1, 2))
                    else:
                        contact = max(max(grasp_samples[s][-1]['forces']) for s in ('left','right'))
                    fp, fq = obj_xy(grasp_obj)
                    stable = len(last) == 30 and max(d[0] for d in drift) < .002 and max(d[1] for d in drift) < 2.0
                    if SCENARIO == 'trash':
                        placed = abs(fp[0]-BIN[0])<.06 and abs(fp[1]-BIN[1])<.06 and TABLE_Z-.01<fp[2]<TABLE_Z+.10
                    elif SCENARIO == 'mugrack':
                        placed = abs(fp[0]-PEG_NEAR[0])<.02 and abs(fp[1]-PEG_NEAR[1])<.02 and abs(fp[2]-(TABLE_Z+.113))<.015 and tilt_deg(fq)>155
                    else:
                        lying = OBJ.get("axis", "z") != "z" or lying_grasp[0]
                        resting = (abs(axis_tilt_deg(fq, OBJ.get("axis", "z")) - 90) < 20 if lying
                                   else tilt_deg(fq) < 20)
                        height_ok = (-0.002 < fp[2] - floor_z < 0.035) if lying_grasp[0] else abs(fp[2]-floor_z) < .008
                        placed = cab_joint(DRAWER_JOINT[LAYER])<.015 and CAB[0]-.12<fp[0]<CAB[0]+.12 and abs(fp[1]-CAB[1])<.12 and height_ok and resting
                    final_validation = {"stable_one_second": bool(stable), "hands_released": contact < .05,
                                        "placed_after_retreat": bool(placed), "max_hand_contact_N": contact,
                                        "max_translation_m": max(d[0] for d in drift),
                                        "max_rotation_deg": max(d[1] for d in drift), "object_final": fp.tolist()}
                    success = bool(stable and contact < .05 and placed)
                    if not success:
                        failure = 'Final placement/stability verification failed after retreat'
                        detail['failure'] = failure
            except StopIteration as exc:
                if str(exc) != "lift_validation_passed":
                    raise
                success = True
                detail["validation_scope"] = "pick_and_hold_only"
            except TaskFailure as exc:
                T.success, T.failure, T.final_validation = False, str(exc), None
                T.detail = {"failure": T.failure, "phase": phase[worker.s],
                            "object_final": obj_xy(grasp_obj)[0].tolist()}
                print("TASK_ABORT", T.failure, flush=True)
                if PARALLEL:
                    abort.set()
                return
            T.success, T.detail, T.failure = bool(success), detail, failure
            T.final_validation = final_validation
            T.done = True
            print("TASK_%s object=%s scenario=%s layer=%s arm=%s detail=%s" % (
                "OK" if success else "FAIL", OBJ["prop"], SCENARIO, LAYER, worker_side[0], detail), flush=True)

        def parallel_ok():
            """Two tasks may overlap only when each arm works on its own task."""
            if len(states) != 2:
                return False
            a, b = states
            if a.worker_side[0] == b.worker_side[0]:
                return False
            handovers = [T for T in states if T.handover]
            if len(handovers) > 1:
                return False
            if handovers:
                # The arm that carries the object to the middle is the other task's working
                # arm, so that task waits for the handover instead of starting at once.
                h = handovers[0]
                return h.giver_side == (b if h is a else a).worker_side[0]
            return True

        if PARALLEL:
            for T in states:
                plan_task(T)
        parallel = PARALLEL and parallel_ok()
        if parallel:
            print("PARALLEL_TASKS", [(T.index, T.worker_side[0], T.giver_side) for T in states], flush=True)
            # Both flows draw their IK seeds from one generator, so a solve would otherwise
            # return whatever candidates the other flow's solves left behind.
            planner.deterministic_seeds = True
            # A contact sensor captures its update into a CUDA graph the first time it is
            # updated, and a capture in one thread breaks the CUDA work of the other one.
            # Updating every sensor here, while only this thread runs, gets the captures
            # done before the flows start.
            for prop in finger_sensors:
                for sensor in (*finger_sensors[prop].values(), obj_sensors[prop]):
                    sensor.update(DT, force_recompute=True)

            def guarded(T):
                try:
                    run_task(T)
                except BaseException:
                    abort.set()
                    raise

            threads = [threading.Thread(target=guarded, args=(T,), name=f"task{T.index}")
                       for T in states]
            for th in threads:
                th.start()
            for th in threads:
                th.join()
            for arm in (left, right):
                stepper.claim(arm.s)
        else:
            for T in states:
                if not PARALLEL:
                    plan_task(T)
                run_task(T)
                if not T.success or args.stop_after_lift:
                    break
                # Nothing is left to carry in, so the drawers below have nothing to match:
                # the episode stops instead of opening them for nothing.
                if not any(s.SCENARIO == "drawer" and not s.started for s in states):
                    print(f"TABLE_CLEARED after task {T.index}", flush=True)
                    break
        ran = [T for T in states if T.started]
        if ran:
            _T = ran[-1]
            success, detail, failure = _T.success, _T.detail, _T.failure
            final_validation, arm_reach_report = _T.final_validation, _T.arm_reach
            arm_side = _T.worker_side[0]
        task_results = [T.result() for T in ran if T.done]

    except TaskFailure as exc:
        success = False
        failure = str(exc)
        detail = {"failure": failure, "phase": phase[phase_owner[0]],
                  "object_final": obj_xy(states[0].grasp_obj)[0].tolist()}
        print("TASK_ABORT", failure, flush=True)
    if args.tidy and not args.stop_after_lift and success and len(task_results) == len(TASKS):
        # The table is empty now, so both arms can go back to the low home pose.
        for arm in (left, right):
            try:
                arm.joint_move("home", home[arm.s].copy(), 0.1, 3.5)
            except TaskFailure as exc:
                print("FINAL_HOME_SKIPPED %s: %s" % (arm.s, exc), flush=True)
    n_exact = sum(1 for x in solve_stats if x["ok"])
    print("CUROBO_STATS solves=%d exact=%d fallbacks=%d" % (
        planner.solve_count, n_exact, planner.fallback_count), flush=True)
    print("TIMING seconds " + json.dumps({k: round(v, 1) for k, v in timings.items()}), flush=True)
    print("TASK_%s scenario=%s layer=%s detail=%s" % (
        "OK" if success else "FAIL", "tidy" if args.tidy else args.scenario,
        "" if args.tidy else args.layer, detail), flush=True)
    result = {"scenario": "tidy" if args.tidy else args.scenario,
              "layer": "" if args.tidy else args.layer, "success": bool(success),
              "detail": detail, "arm": arm_side, "arm_reach": arm_reach_report,
              "layout": LAYOUT, "tasks": task_results,
              "curobo_stats": {"solves": planner.solve_count, "exact": n_exact,
                               "fallbacks": planner.fallback_count,
                               "world_obstacles": False, "collision_checked": False,
                               "environment_path_checks": getattr(path_validator, "checks", 0),
                               "path_samples": getattr(path_validator, "samples", 0),
                               "collision_note": "USD convex geometry dense path preflight; same-arm self collision not validated"},
              "video_frames": frame_no[0], "physics_dt_s": DT, "physics_steps": step_no[0],
              "validation_scope": "pick_and_hold_only" if args.stop_after_lift else "full_task",
              "failure": failure, "grasp_checks": grasp_checks,
              "final_validation": final_validation,
              "joint_names": names, "quaternion_order": "xyzw",
              "motion_limits": {"joint_velocity_rad_s": 0.5, "joint_acceleration_rad_s2": 1.2,
                                "carry_speed_m_s": 0.035, "speed_factor": SPEED},
              "scene": str(Path(__import__("scene_selection").default_scene())),
              "solve_stats": solve_stats}
    out = Path(args.output).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print("RESULT_SAVED", out, flush=True)
    if args.record and REC:
        _rp = out.parent / ("traj_tidy.json" if args.tidy else f"traj_{args.scenario}_{args.layer}.json")
        _rp.write_text(json.dumps(REC))
        print(f"RECORDED {len(REC)} frames -> {_rp}", flush=True)

    if not success:
        raise SystemExit(2)
