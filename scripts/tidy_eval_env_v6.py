"""Closed-loop evaluation environment for the tidy task.

One process runs one layout. A policy sees what the dataset carries - the three robot
camera images and the 16-dim joint/gripper state - and returns the next 16-dim target.
The scene, the actuators and the physics settings are the ones curobo_tasks2.py collects
data with, so a policy rollout is judged by the same physics as the expert that produced
the dataset. Nothing here reads the expert's phase labels or its per-task bookkeeping:
the episode is scored from its own recorded states by score_tidy_run.py.

Timing. Observations land on the dataset's sample ticks: reset() advances 8 physics ticks
holding the initial command, so the first observation is the state the dataset's frame 0
carries. step(action) then advances 240/rate ticks and ramps the joint targets from the
previous action to `action`, so the target in force on the last tick of the interval is
exactly `action` - the command the dataset records next to the state at that tick. The
policy therefore returns, for the state it sees, the target the robot reaches one control
step later.

v2 adds two things to that environment and nothing else: the instruction text names the
second batch of table props, and a layout may carry a `visual` block that seeds the look of
the episode (light intensities, the key light's pose and colour, the table surface
material). The visual block is applied before the first render and reaches the renderer
only: no UsdPhysics/PhysxSchema attribute, no camera and no kit argument is touched by it,
so a rollout is physically the one v1 runs. A layout without a `visual` block behaves
exactly like v1.
"""
import argparse
import importlib
import json
import os
import sys
import time
from pathlib import Path

from layout_cfg import (TABLE_Z, CAB_BODY_BOTTOM, ASSETS, fixture_xy, handle_z, load_layout,
                        tidy_tasks, deactivate_drawer_tray)
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.sim import SimulationCfg, SimulationContext
from isaaclab_physx.physics import PhysxCfg

parser = argparse.ArgumentParser()
add_launcher_args(parser)
parser.add_argument("--layout", required=True, help="layouts/<name>.json or a path to one")
parser.add_argument("--output", required=True, help="directory for the trace, the score and the images")
parser.add_argument("--policy", default="hold",
                    help="'replay:<trace.json>' drives the recorded commands of an episode; "
                         "'<module>:<callable>' builds a policy inside this process; "
                         "'hold' keeps both arms where they are")
parser.add_argument("--policy-dir", default="", help="directory prepended to sys.path for a policy module")
parser.add_argument("--rate", type=float, default=15.0, help="policy steps per simulated second")
parser.add_argument("--hold", default="ramp", choices=["ramp", "zero"],
                    help="how a step reaches its target: ramp interpolates across the step, zero holds it")
parser.add_argument("--max-steps", type=int, default=0, help="0 = run until the policy stops")
parser.add_argument("--final-hold-seconds", type=float, default=1.5,
                    help="the last action is held this long so the final second can be scored")
parser.add_argument("--render", action="store_true", help="render the three robot cameras every step")
parser.add_argument("--app-cameras", default="auto", choices=["auto", "on", "off"],
                    help="launch the camera-rendering app; auto turns it on with --render")
parser.add_argument("--render-mode", default="live", choices=["live", "paused"],
                    help="live renders with the timeline playing, paused stops it around every render")
parser.add_argument("--save-images", action="store_true", help="keep the rendered frames as JPEG")
parser.add_argument("--camera-scene", default="")
parser.add_argument("--capture-profile", default="")
parser.add_argument("--compare-trace", default="", help="recorded episode to compare this rollout against")
args = parser.parse_args()

HZ = 240
DT = 1 / HZ
TICKS = int(round(HZ / args.rate))
if TICKS < 8 or TICKS % 8 or abs(TICKS * args.rate - HZ) > 1e-9:
    raise SystemExit("--rate must divide 240 Hz into a whole number of 8-tick trace records")
RECORDS_PER_STEP = TICKS // 8
config = SimulationCfg(dt=DT, device=args.device, physics=PhysxCfg(
    min_position_iteration_count=16, min_velocity_iteration_count=4,
    solve_articulation_contact_last=True,
    friction_offset_threshold=0.005, friction_correlation_distance=0.001))
launch_args = vars(args).copy()
launch_args["require_kit"] = True
# The headless app loads no renderer, so the synthetic-data graph cannot be built in it;
# the camera-rendering app can. It costs a few minutes of stage loading.
launch_args["enable_cameras"] = (args.app_cameras == "on"
                                 or (args.app_cameras == "auto" and args.render))
if launch_args["enable_cameras"]:
    # The camera-rendering app's defaults render brighter and softer than the app the dataset
    # was captured with. These settings reproduce the capture's look. Multi-tick rendering is
    # deliberately left alone: enabling it leaves the render products empty here.
    launch_args["kit_args"] = " ".join(filter(None, [
        launch_args.get("kit_args", ""),
        "--/rtx/sceneDb/ambientLightIntensity=0",
        "--/rtx/post/dlss/execMode=0",
        "--/rtx/raytracing/subpixel/mode=0",
        "--/rtx/directLighting/sampledLighting/samplesPerPixel=2",
        "--/rtx/viewTile/limit=0",
        "--/rtx/pathtracing/maxSamplesPerLaunch=2073600",
        "--/rtx/rtpt/cached/enabled=true",
        "--/rtx/rtpt/lightcache/cached/enabled=true",
        "--/rtx/rtpt/translucency/virtualMotion/enabled=true",
        "--/rtx/rtpt/adaptiveSampling/disocclusion/enabled=false",
    ]))
root = Path(__file__).resolve().parents[1]
PROPS = root / "assets" / "props_usd"
CAMERA_SCENE = Path(args.camera_scene or root / "scenes" / "opennero_capture_measured_20261217_candidate.usda")
CAPTURE_PROFILE = Path(args.capture_profile or root / "config" / "camera_capture_profiles_measured_20261217.json")
OUT = Path(args.output).expanduser().resolve()

LAYOUT = load_layout(args.layout)
TASKS = tidy_tasks(LAYOUT)
FEET = float(LAYOUT["storage"]["cabinet"]["feet_m"])
CAB = fixture_xy(LAYOUT, "cabinet")
BIN = fixture_xy(LAYOUT, "bin") if "bin" in LAYOUT["storage"] else None
RACK = fixture_xy(LAYOUT, "rack") if "rack" in LAYOUT["storage"] else None
OBJECTS = {"CapRed": "the red bottle cap", "CapGreen": "the green bottle cap", "Eraser": "the eraser",
           "Mug": "the blue mug", "Case": "the earbuds case", "Lipstick": "the lipstick",
           "Bottle": "the medicine bottle",
           "Mouse": "the computer mouse", "Stapler": "the stapler", "TapeRoll": "the tape roll",
           "BatteryBox": "the battery box"}
MUGS = {"mug_blue": "the blue mug", "mug_cream": "the cream mug", "mug_pink": "the pink mug"}
LAYERS = {"top": "top", "mid": "middle", "bottom": "bottom"}
# A layout may seed the look of the episode; None means the v1 look, untouched.
VISUAL = LAYOUT.get("visual")


def instruction():
    """The task string: open the drawers from the top down and sort by what is already in them."""
    return ("Tidy the table: open the drawers from the top down, see what is already in each, "
            "put in the objects of the same kind and close it again; stop once nothing is "
            "left on the table.")


with launch_simulation(config, launch_args):
    import omni.usd
    import numpy as np
    import torch
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, PhysxSchema
    from isaaclab.sensors import ContactSensor, ContactSensorCfg
    from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
    from isaaclab.actuators import ImplicitActuatorCfg
    from score_tidy_run import CABINET_HALF, DRAWER_INDEX, FLOOR_BELOW_HANDLE, TABLE_XY, score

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

    def apply_visual():
        """Seed the look of the episode from the layout's `visual` block.

        Only attributes the renderer reads are written: the two dome lights' intensities, the
        key light's intensity, rotation and colour, and a UsdPreviewSurface bound to the table
        top for the allPurpose binding. The table's collider, its PhysX attributes and every
        other prim are left alone, so nothing here reaches the solver.
        """
        if not VISUAL:
            return
        lighting = VISUAL.get("lighting", {})
        materials = VISUAL.get("materials", {})
        scene_dome = stage.GetPrimAtPath("/World/Light")
        if scene_dome and "scene_dome_intensity" in lighting:
            UsdLux.DomeLight(scene_dome).CreateIntensityAttr().Set(float(lighting["scene_dome_intensity"]))
        fill = stage.GetPrimAtPath("/DemoLighting/Fill")
        if fill and "demo_dome_intensity" in lighting:
            UsdLux.DomeLight(fill).CreateIntensityAttr().Set(float(lighting["demo_dome_intensity"]))
        key = stage.GetPrimAtPath("/DemoLighting/Key")
        if key:
            if "demo_key_intensity" in lighting:
                UsdLux.DistantLight(key).CreateIntensityAttr().Set(float(lighting["demo_key_intensity"]))
            if "demo_key_rotate_xyz_deg" in lighting:
                rotate = key.GetAttribute("xformOp:rotateXYZ")
                if rotate:
                    rotate.Set(Gf.Vec3f(*[float(v) for v in lighting["demo_key_rotate_xyz_deg"]]))
            if "demo_key_color" in lighting:
                UsdLux.DistantLight(key).CreateColorAttr().Set(
                    Gf.Vec3f(*[float(v) for v in lighting["demo_key_color"]]))
        table = stage.GetPrimAtPath("/World/TableTop")
        if table and ("table_color" in materials or "table_roughness" in materials):
            # The scene gives the table no material at all, only a displayColor; a layout that
            # overrides the roughness alone therefore keeps the scene's own colour.
            authored = table.GetAttribute("primvars:displayColor")
            color = materials.get("table_color",
                                  authored.Get()[0] if authored and authored.Get() else (0.93, 0.93, 0.91))
            surface = UsdShade.Material.Define(stage, "/World/TableSurfaceV2")
            shader = UsdShade.Shader.Define(stage, "/World/TableSurfaceV2/PreviewSurface")
            shader.CreateIdAttr("UsdPreviewSurface")
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
                Gf.Vec3f(*[float(v) for v in color]))
            shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(
                float(materials.get("table_roughness", 0.5)))
            surface.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
            UsdShade.MaterialBindingAPI.Apply(table).Bind(
                surface, UsdShade.Tokens.strongerThanDescendants, UsdShade.Tokens.allPurpose)
        texture = materials.get("table_texture")
        if texture:
            from table_textures import apply_table_texture
            apply_table_texture(stage, texture, float(materials.get("table_tile", 0.8)))
        print("EVAL_VISUAL", "seed", VISUAL.get("seed"), "lighting", lighting, "materials", materials,
              flush=True)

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
        for task_obj, _, _ in TASKS:
            add_prop(f"/World/{task_obj['prop']}", task_obj["file"], task_obj["prim"],
                     (task_obj["xy"][0], task_obj["xy"][1], TABLE_Z), task_obj["yaw_deg"])
        # Props no task owns: what a drawer already holds, and the objects that stay on the
        # table. They are simulated and recorded, but no flow picks them.
        for entry in list(LAYOUT.get("drawer_contents", [])) + list(LAYOUT.get("distractors", [])):
            asset = ASSETS[entry["asset"]]
            add_prop(f"/World/{asset['prop']}", asset["file"], asset["prim"],
                     (entry["xy"][0], entry["xy"][1], entry["z"]), entry.get("yaw_deg", 0.0))
        for p in stage.Traverse():
            if p.GetName().startswith("drawer") and p.IsA(UsdPhysics.PrismaticJoint):
                for an, v in (("drive:linear:physics:stiffness", 0.0),
                              ("drive:linear:physics:damping", 0.0),
                              ("drive:linear:physics:maxForce", 0.0)):
                    a = p.GetAttribute(an)
                    if a:
                        a.Set(v)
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
            if p.HasAPI(UsdPhysics.CollisionAPI) and ("gripper_link" in ps):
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

    sim = SimulationContext(config)
    sim.set_camera_view([-1.0, -1.7, 1.7], [0.35, 0.0, 1.05])
    robot = Articulation(ArticulationCfg(
        prim_path="/World/Robot", spawn=None,
        actuators={"drives": ImplicitActuatorCfg(joint_names_expr=[".*"],
                                                 stiffness=None, damping=None)}))
    cabinet = Articulation(ArticulationCfg(
        prim_path="/World/Cabinet", spawn=None,
        actuators={"drives": ImplicitActuatorCfg(joint_names_expr=[".*"],
                                                 stiffness=0.0, damping=25.0,
                                                 effort_limit=40.0)}))

    def rigid_path(prefix):
        for p in stage.Traverse():
            if str(p.GetPath()).startswith(prefix) and p.HasAPI(UsdPhysics.RigidBodyAPI):
                return str(p.GetPath())
        raise RuntimeError("no rigid body prim under " + prefix)

    robot_contact_paths = [str(p.GetPath()) for p in stage.Traverse()
                           if str(p.GetPath()).startswith('/World/Robot/') and p.HasAPI(UsdPhysics.RigidBodyAPI)]
    objs, finger_sensors, obj_sensors = {}, {}, {}
    for task_obj, _, _ in TASKS:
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

    extra_objs = {}
    for entry in list(LAYOUT.get("drawer_contents", [])) + list(LAYOUT.get("distractors", [])):
        prop = ASSETS[entry["asset"]]["prop"]
        extra_objs[prop] = RigidObject(RigidObjectCfg(prim_path=rigid_path(f"/World/{prop}"), spawn=None))

    sim.reset()
    robot.update(0.0)
    cabinet.update(0.0)
    for o in objs.values():
        o.update(0.0)
    for o in extra_objs.values():
        o.update(0.0)
    # A contact sensor captures its update into a CUDA graph the first time it is
    # updated, so every sensor is updated once before the episode starts.
    for prop in finger_sensors:
        for sensor in (*finger_sensors[prop].values(), obj_sensors[prop]):
            sensor.update(DT, force_recompute=True)

    names = robot.joint_names
    ix = {n_: i for i, n_ in enumerate(names)}
    body_ix = {n: i for i, n in enumerate(robot.body_names)}
    cab_desired = [0.0] * len(cabinet.joint_names)
    Q0 = robot.data.joint_pos.torch[0].detach().cpu().numpy().copy()
    CAB0 = cabinet.data.joint_pos.torch[0].detach().cpu().numpy().copy()
    OBJ0 = {prop: o.data.root_link_pose_w.torch[0].detach().cpu().numpy().copy()
            for prop, o in objs.items()}
    EXTRA0 = {prop: o.data.root_link_pose_w.torch[0].detach().cpu().numpy().copy()
              for prop, o in extra_objs.items()}
    step_no = [0]
    REC = []

    def to_state(values):
        """Interleaved left/right joint order -> the dataset's 16-dim state/action order."""
        ordered = [float(values[ix[f'{side}_joint{i}']]) for side in ('left', 'right') for i in range(1, 8)]
        ordered += [max(0.0, min(0.1, float(values[ix[f'{side}_gripper_joint1']]
                                            - values[ix[f'{side}_gripper_joint2']])))
                    for side in ('left', 'right')]
        return np.asarray(ordered, dtype=np.float32)

    def action_to_command(action):
        """The dataset's 16-dim target -> the 18 joint targets the actuators are given."""
        cmd = [0.0] * len(names)
        for side, base, width in (("left", 0, float(action[14])), ("right", 7, float(action[15]))):
            width = max(0.0, min(0.1, width))
            for j in range(1, 8):
                cmd[ix[f"{side}_joint{j}"]] = float(action[base + j - 1])
            cmd[ix[f"{side}_gripper_joint1"]] = width / 2
            cmd[ix[f"{side}_gripper_joint2"]] = -width / 2
        return cmd

    def finger_force(prop, side, i):
        matrix = finger_sensors[prop][side, i].data.normal_force_matrix_w
        if matrix is None:
            raise RuntimeError("Filtered finger/object contact reporting unavailable")
        return float(torch.linalg.vector_norm(matrix.torch).detach().cpu())

    def obj_pose(o):
        p = o.data.root_link_pose_w.torch[0].detach().cpu().numpy()
        return p[:3], p[3:7]

    def grasp_sample(side):
        hand = robot.data.body_link_pose_w.torch[0, body_ix[f"{side}_gripper_base"]].detach().cpu().numpy()
        forces, held, contacts = [0.0, 0.0], None, {}
        for prop in objs:
            f = [finger_force(prop, side, i) for i in (1, 2)]
            for i in (0, 1):
                forces[i] = max(forces[i], f[i])
            if held is None or max(f) > held[1]:
                held = (prop, max(f))
            robot_forces = obj_sensors[prop].data.normal_force_matrix_w.torch.detach().cpu().numpy().reshape(-1, 3)
            for path, force in zip(robot_contact_paths, robot_forces):
                if path.rsplit('/', 1)[-1] in (f'{side}_gripper_link1', f'{side}_gripper_link2'):
                    continue
                contacts[path] = contacts.get(path, 0.0) + float(np.linalg.norm(force))
        held_pose = obj_pose(objs[held[0]])
        return {"forces": forces, "unexpected_robot_contacts": {p: f for p, f in contacts.items() if f > 0.1},
                "hand_xyzw": hand.tolist(), "object": held_pose[0].tolist() + held_pose[1].tolist(),
                "step": step_no[0], "phase": "eval"}

    def advance(cmd):
        """One physics tick carrying the command; the trace keeps every 8th tick."""
        robot.actuators.target_command.set_position_index(
            value=torch.tensor([cmd], dtype=torch.float32, device=sim.device))
        robot.write_data_to_sim()
        cabinet.actuators.target_command.set_position_index(
            value=torch.tensor([cab_desired], dtype=torch.float32, device=sim.device))
        cabinet.write_data_to_sim()
        sim.step()
        robot.update(DT)
        cabinet.update(DT)
        for o in objs.values():
            o.update(DT)
        for o in extra_objs.values():
            o.update(DT)
        for prop in finger_sensors:
            for sensor in (*finger_sensors[prop].values(), obj_sensors[prop]):
                sensor.update(DT)
        step_no[0] += 1
        if step_no[0] % 8:
            return
        REC.append({
            "t": step_no[0], "time_s": step_no[0] * DT, "phase": "eval", "task": -1, "command": cmd,
            "grasp": {s: grasp_sample(s) for s in ("left", "right")},
            "q": robot.data.joint_pos.torch[0].detach().cpu().numpy().round(5).tolist(),
            "cab": cabinet.data.joint_pos.torch[0].detach().cpu().numpy().round(5).tolist(),
            "objects": {prop.lower(): obj_pose(o)[0].round(5).tolist() + obj_pose(o)[1].round(5).tolist()
                        for prop, o in objs.items()},
            "extra_objects": {prop.lower(): obj_pose(o)[0].round(5).tolist() + obj_pose(o)[1].round(5).tolist()
                              for prop, o in extra_objs.items()}})

    # ---- cameras: the dataset's capture framing, rendered while physics runs ----
    cameras = sizes = profile = annotators = None
    if args.render:
        if rep is None:
            raise RuntimeError("replicator is unavailable, so the cameras cannot be rendered")
        from PIL import Image
        from camera_capture_geometry import frame_rgb
        import omni.kit.app as kit_app
        import omni.timeline

        roles = ('head', 'left_wrist', 'right_wrist')
        camera_names = {f'preview_{role}_UNVERIFIED': role for role in roles}
        cameras = {}
        for prim in stage.Traverse():
            if prim.IsA(UsdGeom.Camera) and prim.GetName() in camera_names:
                cameras[camera_names[prim.GetName()]] = UsdGeom.Camera(prim)
        if len(cameras) != len(roles):
            raise RuntimeError(f"Robot cameras missing from the scene: {sorted(set(roles) - set(cameras))}")
        camera_stage = Usd.Stage.Open(str(CAMERA_SCENE))
        if not camera_stage:
            raise RuntimeError(f"Unable to open camera configuration {CAMERA_SCENE}")
        for role, camera in cameras.items():
            reference = camera_stage.GetPrimAtPath(camera.GetPath())
            if not reference or not reference.IsA(UsdGeom.Camera):
                raise RuntimeError(f"Camera configuration is missing {role}")
            target = camera.GetPrim()
            for attr in reference.GetAuthoredAttributes():
                if attr.GetName().startswith('xformOp') or attr.Get() is None:
                    continue
                target.CreateAttribute(attr.GetName(), attr.GetTypeName(), custom=attr.IsCustom(),
                                       variability=attr.GetVariability()).Set(attr.Get())
            target.SetCustomData(reference.GetCustomData())
            xf = UsdGeom.Xformable(target)
            xf.ClearXformOpOrder()
            op = xf.AddTransformOp(opSuffix='capture_camera')
            op.Set(UsdGeom.Xformable(reference).GetLocalTransformation())
            xf.SetXformOpOrder([op])
        profile = json.loads(CAPTURE_PROFILE.read_text())
        if Path(profile['candidate_scene']).name != CAMERA_SCENE.name:
            raise ValueError("Capture profile must use its matching physical-raw camera candidate")
        sizes = {role: tuple(profile['cameras'][role]['raw_size']) for role in roles}
        # The capture that produced the dataset adds this lighting to the scene.
        dome = UsdLux.DomeLight.Define(stage, '/DemoLighting/Fill')
        dome.CreateIntensityAttr(150.0)
        sun = UsdLux.DistantLight.Define(stage, '/DemoLighting/Key')
        sun.CreateIntensityAttr(700.0)
        UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(-35, -25, 20))
        # The layout's look is seeded here, before the app pumps a single frame.
        apply_visual()
        rep.orchestrator.set_capture_on_play(False)
        # The Isaac Lab app turns the orchestrator off; the capture steps it by hand.
        import carb
        carb.settings.get_settings().set_bool("/exts/omni.replicator.core/Orchestrator/enabled", True)
        # The capture that produced the dataset removes the scene's own /Render prim before it renders.
        stage.RemovePrim('/Render')
        stage.ClearMetadata('renderSettingsPrimPath')
        # The annotators need a renderer that has pumped the app since the stage loaded.
        # The timeline is paused so that pumping does not advance the episode.
        sim.pause()
        for _ in range(20):
            kit_app.get_app().update()
        while omni.usd.get_context().get_stage_loading_status()[2] > 0:
            kit_app.get_app().update()
        sim.play()
        annotators = []
        for role in roles:
            product = rep.create.render_product(str(cameras[role].GetPath()), sizes[role])
            ann = rep.AnnotatorRegistry.get_annotator('rgb')
            ann.attach([product])
            annotators.append(ann)
        # The RTX delegate reads transforms from Fabric, so physics poses reach the renderer
        # only through this backend's sync.
        from isaaclab_physx.renderers.fabric import FabricBackendCfg
        fabric = sim.get_or_create_backend(FabricBackendCfg(stage=sim.stage, device=sim.device))
        if args.save_images:
            (OUT / "images").mkdir(parents=True, exist_ok=True)
        print("EVAL_CAMERAS", {role: str(cameras[role].GetPath()) for role in roles}, flush=True)
    else:
        # No renderer runs, but the look is still seeded so a layout behaves the same way
        # whether or not the cameras are on; the capture lights do not exist without them.
        apply_visual()

    render_calls = [0]

    def render_images():
        timeline = omni.timeline.get_timeline_interface()
        before = timeline.get_current_time()
        if args.render_mode == "paused":
            sim.pause()
        fabric.update_transforms(sim.get_scene_data_provider())
        # RTX/annotator buffers lag a transform edit by one update; the first frame
        # needs more flushes than the ones after it. pause_timeline defaults to True,
        # which would leave the timeline paused and stall the next physics step.
        for _ in range(4 if render_calls[0] == 0 else 2):
            rep.orchestrator.step(delta_time=0.0, rt_subframes=2, pause_timeline=False)
        data = [np.asarray(a.get_data()) for a in annotators]
        if args.render_mode == "paused":
            sim.play()
        if abs(timeline.get_current_time() - before) > 1e-9:
            raise RuntimeError("Rendering advanced the simulation timeline; use --render-mode paused")
        if [d.shape[:2] for d in data] != [(sizes[role][1], sizes[role][0]) for role in roles]:
            raise RuntimeError(f"Unexpected render buffers: {[d.shape for d in data]}")
        images = {}
        for role, pixels in zip(roles, data):
            image = frame_rgb(pixels[:, :, :3].astype(np.uint8), profile['cameras'][role])
            images[role] = image
            if args.save_images:
                Image.fromarray(image).save(OUT / "images" / f"{render_calls[0]:06d}_{role}.jpg",
                                            quality=95, subsampling=0)
        render_calls[0] += 1
        return images

    class TidyEvalEnv:
        """reset() -> observation, step(action) -> observation, over one layout."""

        def __init__(self):
            self.steps = 0
            self.action = to_state(Q0)
            self.action[14:] = 0.1
            self.info = {"layout": LAYOUT.get("name"), "instruction": instruction(),
                         "state_names": [f"{side}_joint{i}" for side in ("left", "right") for i in range(1, 8)]
                                        + ["left_gripper_width", "right_gripper_width"],
                         "action_dim": 16, "rate_hz": HZ / TICKS, "ticks_per_step": TICKS,
                         "hold": args.hold,
                         "image_sizes": {role: tuple(profile['cameras'][role]['output_size'])
                                         for role in roles} if args.render else None}

        def reset(self):
            q = torch.tensor([Q0], dtype=torch.float32, device=sim.device)
            robot.write_joint_state_to_sim(q, torch.zeros_like(q))
            cq = torch.tensor([CAB0], dtype=torch.float32, device=sim.device)
            cabinet.write_joint_state_to_sim(cq, torch.zeros_like(cq))
            for prop, o in objs.items():
                o.write_root_state_to_sim(torch.tensor([OBJ0[prop].tolist() + [0.0] * 6],
                                                       dtype=torch.float32, device=sim.device))
            for prop, o in extra_objs.items():
                o.write_root_state_to_sim(torch.tensor([EXTRA0[prop].tolist() + [0.0] * 6],
                                                       dtype=torch.float32, device=sim.device))
            sim.forward()
            robot.update(0.0)
            cabinet.update(0.0)
            for o in objs.values():
                o.update(0.0)
            for o in extra_objs.values():
                o.update(0.0)
            self.steps = 0
            self.action = to_state(Q0)
            self.action[14:] = 0.1
            step_no[0] = 0
            REC.clear()
            render_calls[0] = 0
            # The dataset's frame 0 is the state 8 ticks after the episode starts.
            for _ in range(8):
                advance(action_to_command(self.action))
            return self.observation()

        def observation(self):
            obs = {"step": self.steps, "time_s": step_no[0] * DT,
                   "state": to_state(robot.data.joint_pos.torch[0].detach().cpu().numpy())}
            if args.render:
                obs["images"] = render_images()
            return obs

        def step(self, action):
            action = np.asarray(action, dtype=np.float32)
            if action.shape != (16,):
                raise ValueError(f"an action is 16 values, got {action.shape}")
            previous = self.action
            for i in range(1, TICKS + 1):
                target = action if args.hold == "zero" else previous + (action - previous) * (i / TICKS)
                advance(action_to_command(target))
            self.action = action
            self.steps += 1
            return self.observation()

        def hold(self, seconds):
            cmd = action_to_command(self.action)
            for _ in range(int(round(seconds * HZ))):
                advance(cmd)
            return self.observation()

    class ReplayPolicy:
        """The commands an episode recorded, as a policy.

        The action for the state at observation k is the command the episode had at
        observation k+1, which is what the rollout reaches one control step later.
        """

        def __init__(self, trace):
            self.trace = trace

        def __call__(self, obs):
            index = (obs["step"] + 1) * RECORDS_PER_STEP
            if index >= len(self.trace):
                return None
            return to_state(self.trace[index]["command"])

    def load_policy(spec, info):
        if spec.startswith("replay:"):
            return ReplayPolicy(json.loads(Path(spec.split(":", 1)[1]).expanduser().read_text()))
        if spec == "hold":
            return lambda obs: None
        module_name, _, attr = spec.partition(":")
        if args.policy_dir:
            sys.path.insert(0, str(Path(args.policy_dir).expanduser().resolve()))
        module = importlib.import_module(module_name)
        return getattr(module, attr or "make_policy")(info)

    def compare(reference, rollout):
        """How far a rollout strayed from the episode it replays, tick by tick."""
        n = min(len(reference), len(rollout))
        if n == 0:
            return {"records_compared": 0}
        joint = [float(np.max(np.abs(np.subtract(reference[i]["q"], rollout[i]["q"])))) for i in range(n)]
        cab = [float(np.max(np.abs(np.subtract(reference[i]["cab"], rollout[i]["cab"])))) for i in range(n)]
        obj = 0.0
        rot = 0.0
        for i in range(n):
            for key, pose in reference[i]["objects"].items():
                other = rollout[i]["objects"].get(key)
                if other is None:
                    continue
                obj = max(obj, float(np.linalg.norm(np.subtract(pose[:3], other[:3]))))
                dot = abs(sum(float(a) * float(b) for a, b in zip(pose[3:7], other[3:7])))
                rot = max(rot, float(np.degrees(2 * np.arccos(min(1.0, dot)))))
        return {"records_compared": n, "reference_records": len(reference), "rollout_records": len(rollout),
                "max_joint_error_rad": round(max(joint), 6),
                "mean_joint_error_rad": round(float(np.mean(joint)), 6),
                "max_cabinet_error_m": round(max(cab), 6),
                "max_object_position_error_m": round(obj, 6),
                "max_object_rotation_error_deg": round(rot, 4)}

    OUT.mkdir(parents=True, exist_ok=True)
    env = TidyEvalEnv()
    policy = load_policy(args.policy, env.info)
    started = time.time()
    obs = env.reset()
    print("EVAL_START", LAYOUT.get("name"), args.policy, "rate", HZ / TICKS, "hold", args.hold, flush=True)
    while True:
        action = policy(obs)
        if action is None:
            break
        obs = env.step(action)
        if env.steps % 100 == 0:
            print(f"EVAL_STEP {env.steps} t={obs['time_s']:.1f}s wall={time.time() - started:.0f}s", flush=True)
        if args.max_steps and env.steps >= args.max_steps:
            break
    env.hold(args.final_hold_seconds)
    result = score(LAYOUT, REC)
    if extra_objs and REC:
        final = REC[-1].get("extra_objects", {})
        extra_checks = {}
        for entry in LAYOUT.get("distractors", []):
            pose = final.get(ASSETS[entry["asset"]]["prop"].lower(), [0.0, 0.0, 0.0])
            extra_checks[f"distractor_{entry['asset']}_on_table"] = bool(
                TABLE_XY[0][0] < pose[0] < TABLE_XY[0][1] and TABLE_XY[1][0] < pose[1] < TABLE_XY[1][1]
                and pose[2] > TABLE_Z - 0.02)
        for entry in LAYOUT.get("drawer_contents", []):
            pose = final.get(ASSETS[entry["asset"]]["prop"].lower(), [0.0, 0.0, 0.0])
            floor = TABLE_Z + handle_z(LAYOUT["storage"], entry["layer"]) - FLOOR_BELOW_HANDLE
            # The drawer may still stand open when the rollout is cut short.
            cab = REC[-1].get("cab") or []
            pull = float(cab[DRAWER_INDEX[entry["layer"]]]) if len(cab) > DRAWER_INDEX[entry["layer"]] else 0.0
            extra_checks[f"drawer_content_{entry['asset']}_in_drawer"] = bool(
                -CABINET_HALF - pull < pose[0] - CAB[0] < CABINET_HALF and abs(pose[1] - CAB[1]) < CABINET_HALF
                and -0.01 < pose[2] - floor < 0.08)
        extra_checks["drawers_closed"] = bool(all(j < 0.015 for j in (REC[-1].get("cab") or [])))
        result["extra_checks"] = extra_checks
        result["success"] = bool(result["success"]) and all(extra_checks.values())
    report = {"schema": "opennero.tidy_eval.v1", "layout": LAYOUT, "policy": args.policy,
              "rate_hz": HZ / TICKS, "ticks_per_step": TICKS, "hold": args.hold,
              "render": bool(args.render), "steps": env.steps, "records": len(REC),
              "sim_seconds": step_no[0] * DT, "wall_seconds": round(time.time() - started, 1),
              "score": result, "success": result["success"]}
    if args.compare_trace:
        report["comparison"] = compare(json.loads(Path(args.compare_trace).expanduser().read_text()), REC)
    (OUT / "traj_tidy.json").write_text(json.dumps(REC))
    (OUT / "score.json").write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n")
    (OUT / "result.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n")
    print("EVAL_SCORE", result["score"], "success", result["success"],
          [(t["object"], t["success"]) for t in result["tasks"]],
          "collateral", result["collateral_damage"], flush=True)
    if args.compare_trace:
        print("EVAL_COMPARE", json.dumps(report["comparison"]), flush=True)
    print("EVAL_DONE", OUT, "records", len(REC), "wall", round(time.time() - started, 1), flush=True)
