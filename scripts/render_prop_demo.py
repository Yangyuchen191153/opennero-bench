"""Render verified measured-state traces with native Isaac RTX, without physics.

The input is exported by curobo_tasks2.py --replay-trace --export-render-states.
Robot, cabinet and object poses are updated together at each recorded timestamp.
"""
import argparse
import json
import hashlib
from pathlib import Path
import charset_normalizer  # resolve the environment's encoding library before Kit
import subprocess
import shutil
from isaacsim import SimulationApp

parser = argparse.ArgumentParser()
parser.add_argument('--states', required=True)
parser.add_argument('--result', required=True)
parser.add_argument('--output', required=True)
parser.add_argument('--stride', type=int, default=4)
parser.add_argument('--preview', type=int, default=0)
parser.add_argument('--diagnostic-preview', action='store_true', help='Allow incomplete runs for labelled preview snapshots only')
parser.add_argument('--ffmpeg', default=shutil.which('ffmpeg') or 'ffmpeg')
args = parser.parse_args()
states = json.loads(Path(args.states).read_text())
result = json.loads(Path(args.result).read_text())
if args.diagnostic_preview:
    if not 1 <= args.preview <= 3:
        raise ValueError('Diagnostic mode is limited to 1–3 labelled preview snapshots')
else:
    if not result['success'] or result.get('validation_scope') != 'full_task':
        raise ValueError('Demo requires a complete, successful physical task run')
    audit = json.loads(Path(args.result).with_name('independent_verification.json').read_text())
    if not audit['accepted'] or audit['result_sha256'] != hashlib.sha256(Path(args.result).read_bytes()).hexdigest():
        raise ValueError('Result must pass independent trace verification before rendering')
    if states.get('source_trace_sha256') != audit['trace_sha256']:
        raise ValueError('Render poses do not match the independently verified trace')
out = Path(args.output).resolve()
out.parent.mkdir(parents=True, exist_ok=True)

app = SimulationApp({'headless': True, 'physics_gpu': 0,
                     'multi_gpu': False, 'width': 1280, 'height': 720,
                     'extra_args': ['--/renderer/multiGpu/activeCudaGpus=0,']})
exit_code = 0
try:
    import omni.usd
    import omni.replicator.core as rep
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    from pxr import Gf, UsdGeom, UsdLux, UsdPhysics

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
    dome = UsdLux.DomeLight.Define(stage, '/DemoLighting/Fill')
    dome.CreateIntensityAttr(450.0)
    sun = UsdLux.DistantLight.Define(stage, '/DemoLighting/Key')
    sun.CreateIntensityAttr(1800.0)
    UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(-35, -25, 20))

    storage = states['layout']['storage']
    bin_xy, rack_xy, cabinet_xy = (storage[k]['xy'] for k in ('bin', 'rack', 'cabinet'))
    run_tasks = result.get('tasks') or [{'object': '', 'scenario': states['scenario'],
                                         'layer': states.get('layer', ''), 'arm': states.get('arm', 'left')}]
    action = {'trash': 'toss into the bin', 'drawer': 'open drawer, place inside, close drawer',
              'mugrack': 'pick, turn over, hang on the rack'}

    def task_view(task):
        sgn = 1.0 if task.get('arm', 'left') == 'left' else -1.0
        scenario = task['scenario']
        look = {'trash': (bin_xy[0], bin_xy[1]-.08*sgn, .94),
                'mugrack': (rack_xy[0]-.04, rack_xy[1]-.05*sgn, .95),
                'drawer': (cabinet_xy[0]-.15, cabinet_xy[1], .98)}[scenario]
        eye = ((cabinet_xy[0]-.44, cabinet_xy[1]+.29*sgn, 1.65) if scenario == 'drawer'
               else (.68, .65*sgn, 1.55))
        title = f"{task.get('object', '')}: {action[scenario]}"
        if scenario == 'drawer':
            title += f" ({task.get('layer', '')} drawer)"
        if len(run_tasks) > 1:
            title = f"Task {task.get('index', 0)+1}/{len(run_tasks)}  " + title
        return eye, look, title

    def camera(path, eye, look, focal):
        cam = UsdGeom.Camera.Define(stage, path)
        view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*look), Gf.Vec3d(0,0,1))
        xform = UsdGeom.Xformable(cam).AddTransformOp()
        xform.Set(view.GetInverse())
        cam.CreateFocalLengthAttr(focal)
        cam.CreateHorizontalApertureAttr(36.0)
        cam.CreateClippingRangeAttr(Gf.Vec2f(.01, 100))
        return path, xform

    detail_eye, detail_look, title = task_view(run_tasks[0])
    cams = [camera('/DemoCameras/Overview', (.72,-1.05,1.55), (.28,0,1.10), 32),
            camera('/DemoCameras/TaskDetail', detail_eye, detail_look, 45)]
    detail_xform = cams[1][1]
    products, annotators = [], []
    rep.orchestrator.set_capture_on_play(False)
    for (path, _), size in zip(cams, ((960,720), (480,480))):
        product = rep.create.render_product(path, size)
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
    try:
        font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 22)
        small = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 15)
    except OSError:
        font = small = ImageFont.load_default()
    selected = states['frames'][::args.stride]
    if args.preview:
        selected = [selected[0], selected[len(selected)//2], selected[-1]][:args.preview]
    sample_dt = states['frames'][1]['time_s']-states['frames'][0]['time_s']
    fps = 2.0/(sample_dt*args.stride)
    encoder_log = out.with_suffix('.encoder.log').open('w')
    current_task = [0]
    encoder = subprocess.Popen([args.ffmpeg, '-y', '-loglevel', 'warning',
        '-f','rawvideo','-pix_fmt','rgb24','-s','1440x720','-r',str(fps),'-i','pipe:0',
        '-an','-c:v','libx264','-pix_fmt','yuv420p','-crf','20','-preset','fast',
        '-movflags','+faststart',str(out)], stdin=subprocess.PIPE, stderr=encoder_log)
    for fi, frame in enumerate(selected):
        task_index = min(frame.get('task', 0), len(run_tasks)-1)
        if task_index != current_task[0]:
            current_task[0] = task_index
            eye, look, title = task_view(run_tasks[task_index])
            detail_xform.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*look),
                                                     Gf.Vec3d(0,0,1)).GetInverse())
        cache = UsdGeom.XformCache()
        for i, prim, op in bodies:
            p = frame['poses'][i]
            q = Gf.Quatd(float(p[6]), Gf.Vec3d(*map(float,p[3:6])))
            world = Gf.Matrix4d().SetRotate(q)
            world.SetTranslateOnly(Gf.Vec3d(*map(float,p[:3])))
            parent = cache.GetLocalToWorldTransform(prim.GetParent())
            op.Set(world * parent.GetInverse())
            cache.Clear()
        # Rendering only. No timeline play, physics step, object forces or grasp attachment.
        # RTX/annotator buffers lag a transform edit by one update. Flush that
        # latency before reading RGB, including sparse diagnostic snapshots.
        for _ in range(4 if fi == 0 else 2):
            rep.orchestrator.step(delta_time=0.0, rt_subframes=2)
        data = [np.asarray(a.get_data()) for a in annotators]
        if data[0].shape[:2] != (720,960) or data[1].shape[:2] != (480,480):
            raise RuntimeError(f'Unexpected render buffers: {[a.shape for a in data]}')
        canvas = Image.new('RGB',(1440,720),'#15202c')
        canvas.paste(Image.fromarray(data[0][:,:,:3].astype(np.uint8)),(0,0))
        canvas.paste(Image.fromarray(data[1][:,:,:3].astype(np.uint8)),(960,55))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle((0,0,1440,46),fill='#15202c')
        draw.text((18,10),'DEBUG / INCOMPLETE RUN | ' + title if args.diagnostic_preview else title,
                  font=font,fill='white')
        draw.text((975,14),'Task detail',font=small,fill='#a9c1d5')
        draw.text((980,565),f'Simulation time: {frame["time_s"]:.1f} s',font=font,fill='white')
        draw.text((980,605),'Diagnostic snapshot: run incomplete' if args.diagnostic_preview else 'Verified physical task run',font=small,fill='#ffc27a' if args.diagnostic_preview else '#8ee5bd')
        draw.text((980,633),'Synchronized measured-state replay',font=small,fill='#a9c1d5')
        draw.text((980,661),'Not a completed task demo' if args.diagnostic_preview else 'Playback: 2x | Isaac Sim',font=small,fill='#a9c1d5')
        encoder.stdin.write(np.ascontiguousarray(canvas).tobytes())
        if fi in {0,len(selected)//2,len(selected)-1}:
            canvas.save(out.with_name(out.stem+f'_preview_{fi:04d}.png'))
        if fi%50==0:
            print(f'RENDER {fi}/{len(selected)} sim_t={frame["time_s"]:.2f}',flush=True)
    encoder.stdin.close()
    if encoder.wait() != 0:
        raise RuntimeError(f'Video encoder failed: {out.with_suffix(".encoder.log")}')
    encoder_log.close()
    for ann, product in zip(annotators,products):
        ann.detach([product])
        product.destroy()
    out.with_suffix('.json').write_text(json.dumps({'frames':len(selected),'fps':fps,
        'playback_speed':2,'source_result':str(Path(args.result).resolve()),
        'source_states':str(Path(args.states).resolve()),
        'mode':'diagnostic_preview' if args.diagnostic_preview else 'synchronized_measured_state_replay'},indent=2))
    print('VIDEO_SAVED',out,flush=True)
except BaseException:
    exit_code = 1
    import traceback
    error = traceback.format_exc()
    print(error, flush=True)
    out.with_suffix('.error.txt').write_text(error)
    raise
finally:
    app.close(exit_code=exit_code)
