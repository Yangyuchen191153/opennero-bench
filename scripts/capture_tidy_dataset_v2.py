"""Capture a verified tidy episode as a 15 Hz multimodal simulation record (v2).

The independently verified measured-state trace is replayed kinematically, without physics:
robot, cabinet and object poses come from the exported render states, the robot's three cameras
are rendered at the live capture framing, and state/action are read from the same trace
records. Nothing is connected to hardware.

The only difference to scripts/capture_tidy_dataset.py: a layout that carries a `visual`
block has it applied to the render stage, with the same prim paths and attributes as
apply_visual() in scripts/tidy_eval_env_v2.py. It reaches the renderer only - no physics
material, no collision, no mass and no camera intrinsic or extrinsic is touched.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import charset_normalizer  # resolve the environment's encoding library before Kit
from isaacsim import SimulationApp

parser = argparse.ArgumentParser()
parser.add_argument('--states', required=True)
parser.add_argument('--result', required=True)
parser.add_argument('--trace', required=True)
parser.add_argument('--output-dir', required=True)
parser.add_argument('--camera-scene', required=True)
parser.add_argument('--capture-profile', required=True)
parser.add_argument('--fps', type=int, default=15)
parser.add_argument('--max-frames', type=int, default=0)
parser.add_argument('--speed', type=int, default=1,
                    help='trace frames advanced per captured frame while the arms move')
parser.add_argument('--roll-speed', type=int, default=1,
                    help='the same while the wrist rolls the mug')
parser.add_argument('--pause-frames', type=int, default=1,
                    help='frames kept per pause; 0 keeps every frame')
parser.add_argument('--still-tol', type=float, default=1e-4,
                    help='largest per-frame state change that counts as a pause')
args = parser.parse_args()

root = Path(__file__).resolve().parents[1]
states_path, result_path, trace_path = (Path(p).resolve() for p in (args.states, args.result, args.trace))
states = json.loads(states_path.read_text())
result = json.loads(result_path.read_text())
trace = json.loads(trace_path.read_text())
if not result['success'] or result.get('validation_scope') != 'full_task':
    raise ValueError('Dataset capture requires a complete, successful physical task run')
audit = json.loads(result_path.with_name('independent_verification.json').read_text())
if not audit['accepted'] or audit['result_sha256'] != hashlib.sha256(result_path.read_bytes()).hexdigest():
    raise ValueError('Result must pass independent trace verification before capture')
trace_sha256 = hashlib.sha256(trace_path.read_bytes()).hexdigest()
if audit['trace_sha256'] != trace_sha256 or states.get('source_trace_sha256') != trace_sha256:
    raise ValueError('Render poses and recorded states must come from the independently verified trace')
if len(states['frames']) != len(trace):
    raise ValueError('Render states and trace records do not match')
out = Path(args.output_dir).resolve()
if not out.is_relative_to((root / 'recordings').resolve()):
    raise ValueError('Capture output must stay inside the simulation recordings directory')
if out.exists():
    raise ValueError('Capture directory already exists')
sample_dt = trace[1]['time_s'] - trace[0]['time_s']
stride = round(1.0 / (args.fps * sample_dt))
if stride < 1 or abs(stride * sample_dt - 1.0 / args.fps) > 1e-9:
    raise ValueError(f'A {1 / sample_dt:.3f} Hz trace cannot be resampled to {args.fps} Hz')
grid = list(range(0, len(trace), stride))


def native_timeline():
    """The 15 Hz frames this capture keeps, on the timeline the dataset is published on.

    The episode already runs at that speed, so a moving frame advances one grid step; a
    pause is a run of frames whose state barely moves and is thinned to --pause-frames.
    """
    n = len(grid)
    delta = [max(abs(a - b) for a, b in zip(trace[grid[j]]['q'], trace[grid[j + 1]]['q']))
             if j + 1 < n else 1.0 for j in range(n)]
    keep, i = [], 0
    while i < n:
        keep.append(i)
        if args.pause_frames and delta[i] < args.still_tol:
            j = i
            while j < n and delta[j] < args.still_tol:
                j += 1
            if j - i <= args.pause_frames:
                keep.extend(range(i + 1, j))
            elif args.pause_frames > 1:
                keep.append(j - 1)
            i = j
        else:
            record = trace[grid[i]]
            text = (' '.join(str(p) for p in record['phases'].values()) if 'phases' in record
                    else str(record.get('phase', '')))
            i += args.roll_speed if ('.roll.' in text or '.unroll.' in text) else args.speed
    if keep[-1] != n - 1:
        keep.append(n - 1)
    return [grid[k] for k in keep]


selected = native_timeline()
complete = not args.max_frames
if args.max_frames:
    selected = selected[:args.max_frames]

OBJECTS = {'CapRed': 'the red bottle cap', 'CapGreen': 'the green bottle cap', 'Eraser': 'the eraser',
           'Mug': 'the blue mug', 'Case': 'the earbuds case', 'Lipstick': 'the lipstick',
           'Bottle': 'the medicine bottle'}
MUGS = {'mug_blue': 'the blue mug', 'mug_cream': 'the cream mug', 'mug_pink': 'the pink mug'}
LAYERS = {'top': 'top', 'mid': 'middle', 'bottom': 'bottom'}


def instruction(tasks, layout):
    steps = []
    mug = next((MUGS[o['asset']] for o in layout['objects'] if o['asset'] in MUGS), None)
    for task in tasks:
        name = OBJECTS.get(task['object'], task['object'])
        if task['object'] == 'Mug' and mug:
            name = mug
        if task['scenario'] == 'trash':
            steps.append(f'toss {name} into the bin')
        elif task['scenario'] == 'mugrack':
            steps.append(f'hang {name} on the mug rack')
        else:
            steps.append(f'put {name} in the {LAYERS.get(task["layer"], task["layer"])} drawer')
    return 'Tidy the table: ' + ', '.join(steps[:-1]) + (' and ' if len(steps) > 1 else '') + steps[-1] + '.'


joint_index = {name: i for i, name in enumerate(result['joint_names'])}


def to_state(values):
    """Interleaved left/right joint order -> the real dataset's 16-dim state/action order."""
    ordered = [values[joint_index[f'{side}_joint{i}']] for side in ('left', 'right') for i in range(1, 8)]
    ordered += [max(0.0, min(0.1, values[joint_index[f'{side}_gripper_joint1']]
                             - values[joint_index[f'{side}_gripper_joint2']])) for side in ('left', 'right')]
    return ordered


app = SimulationApp({'headless': True, 'physics_gpu': 0,
                     'multi_gpu': False, 'width': 1280, 'height': 720,
                     'extra_args': ['--/renderer/multiGpu/activeCudaGpus=0,']})
exit_code = 0
try:
    import omni.usd
    import omni.replicator.core as rep
    import numpy as np
    from PIL import Image
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from camera_capture_geometry import frame_rgb

    if not omni.usd.get_context().open_stage(states['scene']):
        raise RuntimeError('Unable to open the exported task scene')
    stage = omni.usd.get_context().get_stage()
    # A flattened physics-stage export includes its old viewport render products.
    # Rebuild render products for this standalone process after stage loading.
    stage.RemovePrim('/Render')
    stage.ClearMetadata('renderSettingsPrimPath')
    for _ in range(20):
        app.update()
    while omni.usd.get_context().get_stage_loading_status()[2] > 0:
        app.update()
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.Scene):
            prim.SetActive(False)
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Set(False)
    def apply_visual(stage, visual):
        """Seed the look of the episode from the layout's `visual` block.

        The same prim paths and attributes as apply_visual() in scripts/tidy_eval_env_v2.py:
        only attributes the renderer reads are written - the two dome lights' intensities, the
        key light's intensity, rotation and colour, and a UsdPreviewSurface bound to the table
        top for the allPurpose binding. The table's collider, its PhysX attributes and every
        other prim are left alone, so nothing here reaches the solver.
        """
        if not visual:
            return
        lighting = visual.get("lighting", {})
        materials = visual.get("materials", {})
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
        print("CAPTURE_VISUAL", "seed", visual.get("seed"), "lighting", lighting, "materials", materials,
              flush=True)

    dome = UsdLux.DomeLight.Define(stage, '/DemoLighting/Fill')
    dome.CreateIntensityAttr(150.0)
    sun = UsdLux.DistantLight.Define(stage, '/DemoLighting/Key')
    sun.CreateIntensityAttr(700.0)
    UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(-35, -25, 20))
    apply_visual(stage, result.get('layout', {}).get('visual'))

    roles = ('head', 'left_wrist', 'right_wrist')
    camera_names = {f'preview_{role}_UNVERIFIED': role for role in roles}
    cameras = {}
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Camera) and prim.GetName() in camera_names:
            cameras[camera_names[prim.GetName()]] = UsdGeom.Camera(prim)
    if len(cameras) != len(roles):
        raise RuntimeError(f'Robot cameras missing from the scene: {sorted(set(roles) - set(cameras))}')
    # Keep the recorded task geometry and measured body states; only camera properties change.
    camera_stage = Usd.Stage.Open(str(Path(args.camera_scene).resolve()))
    if not camera_stage:
        raise RuntimeError(f'Unable to open camera configuration {args.camera_scene}')
    for role, camera in cameras.items():
        reference = camera_stage.GetPrimAtPath(camera.GetPath())
        if not reference or not reference.IsA(UsdGeom.Camera):
            raise RuntimeError(f'Camera configuration is missing {role}')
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
    profile = json.loads(Path(args.capture_profile).resolve().read_text())
    if Path(profile['candidate_scene']).resolve() != Path(args.camera_scene).resolve():
        raise ValueError('Capture profile must use its matching physical-raw camera candidate')
    sizes = {role: tuple(profile['cameras'][role]['raw_size']) for role in roles}

    products, annotators = [], []
    rep.orchestrator.set_capture_on_play(False)
    for role in roles:
        product = rep.create.render_product(str(cameras[role].GetPath()), sizes[role])
        ann = rep.AnnotatorRegistry.get_annotator('rgb')
        ann.attach([product])
        products.append(product)
        annotators.append(ann)

    bodies = []
    for i, path in sorted(enumerate(states['body_paths']), key=lambda pair: pair[1].count('/')):
        prim = stage.GetPrimAtPath(path)
        xf = UsdGeom.Xformable(prim)
        xf.ClearXformOpOrder()
        attr = prim.GetAttribute('xformOp:transform:demo')
        op = UsdGeom.XformOp(attr) if attr else xf.AddTransformOp(opSuffix='demo')
        xf.SetXformOpOrder([op])
        bodies.append((i, prim, op))

    out.mkdir(parents=True)
    (out / 'images').mkdir()
    rows = []
    for fi, k in enumerate(selected):
        frame, record = states['frames'][k], trace[k]
        if abs(frame['time_s'] - record['time_s']) > 1e-9:
            raise RuntimeError(f'Render state and trace record disagree at index {k}')
        cache = UsdGeom.XformCache()
        for i, prim, op in bodies:
            p = frame['poses'][i]
            q = Gf.Quatd(float(p[6]), Gf.Vec3d(*map(float, p[3:6])))
            world = Gf.Matrix4d().SetRotate(q)
            world.SetTranslateOnly(Gf.Vec3d(*map(float, p[:3])))
            parent = cache.GetLocalToWorldTransform(prim.GetParent())
            op.Set(world * parent.GetInverse())
            cache.Clear()
        # Rendering only. No timeline play, physics step, object forces or grasp attachment.
        # RTX/annotator buffers lag a transform edit by one update. Flush that
        # latency before reading RGB, including sparse diagnostic snapshots.
        for _ in range(4 if fi == 0 else 2):
            rep.orchestrator.step(delta_time=0.0, rt_subframes=2)
        data = [np.asarray(a.get_data()) for a in annotators]
        if [d.shape[:2] for d in data] != [(sizes[role][1], sizes[role][0]) for role in roles]:
            raise RuntimeError(f'Unexpected render buffers: {[d.shape for d in data]}')
        images = {}
        for role, pixels in zip(roles, data):
            image = frame_rgb(pixels[:, :, :3].astype(np.uint8), profile['cameras'][role])
            name = f'{fi:06d}_{role}.jpg'
            Image.fromarray(image).save(out / 'images' / name, quality=95, subsampling=0)
            images[role] = f'images/{name}'
        row = {'frame_index': fi, 'timestamp_s': fi / args.fps, 'source_time_s': record['time_s'],
               'state': to_state(record['q']), 'action': to_state(record['command']),
               'images': images, 'task_index': record['task'], 'phase': record['phase'],
               'objects': record['objects']}
        if 'phases' in record:
            # Both arms worked at once, so one phase and one task index would name only one of them.
            row['phase'] = ' | '.join(f'{side}: {name}' for side, name in record['phases'].items())
            row['phases'] = record['phases']
            row['tasks'] = record['tasks']
        rows.append(row)
        if fi % 50 == 0:
            print(f'CAPTURE_FRAME {fi}/{len(selected)} sim_t={record["time_s"]:.2f}', flush=True)
    for ann, product in zip(annotators, products):
        ann.detach([product])
        product.destroy()
    capture = {'schema': 'opennero.sim_multimodal.v1', 'simulation_only': True, 'camera_calibrated': False,
               'camera_images_recorded': True, 'complete': complete, 'replay_success': bool(result['success']),
               'task': instruction(result['tasks'], states['layout']), 'fps': args.fps,
               'native_timeline': {'speed': args.speed, 'roll_speed': args.roll_speed,
                                    'pause_frames': args.pause_frames, 'still_tol': args.still_tol},
               'active_sides': ['left', 'right'],
               'camera_roles': list(roles), 'scene': states['scene'],
               'camera_scene': str(Path(args.camera_scene).resolve()),
               'capture_profile': str(Path(args.capture_profile).resolve()),
               'delivered_sizes': {role: profile['cameras'][role]['output_size'] for role in roles},
               'wrist_mount_status': profile['wrist_mount_model'],
               'source_result': str(result_path), 'source_trace': str(trace_path),
               'source_trace_sha256': trace_sha256, 'source_actions_sha256': trace_sha256,
               'layout': states['layout'], 'tasks': result['tasks'], 'frames': rows,
               'note': 'kinematic replay of a verified physics trace; simulated joint feedback and '
                       'simulator targets; no hardware TX/ACK; wrist cameras are a geometric approximation'}
    (out / 'capture.json').write_text(json.dumps(capture, ensure_ascii=False) + '\n')
    print('TIDY_CAPTURE_OK', out, 'frames', len(rows), 'complete', complete, flush=True)
except BaseException:
    exit_code = 1
    import shutil
    import traceback
    error = traceback.format_exc()
    print(error, flush=True)
    out.with_name(out.name + '.error.txt').write_text(error)
    if out.is_dir():
        shutil.rmtree(out)
    raise
finally:
    app.close(exit_code=exit_code)
