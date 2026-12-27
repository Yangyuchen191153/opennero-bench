"""Export isolated multimodal simulation captures in the real-data LeRobot schema.
No hardware access. This does not mark simulation actions as CAN transmissions.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

# One thread per process: the read-back runs in several processes at once.
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import numpy as np
from PIL import Image

PLATFORM_ROOT = os.environ.get('OPENNERO_PLATFORM_ROOT')
if PLATFORM_ROOT:
    sys.path.append(PLATFORM_ROOT)
from dataset_alignment import STATE_NAMES, ROLES
from lerobot.datasets.lerobot_dataset import LeRobotDataset

p = argparse.ArgumentParser()
p.add_argument('--capture', required=True, nargs='+')
p.add_argument('--output', required=True)
p.add_argument('--verify-existing', action='store_true')
p.add_argument('--speed', type=int, default=2, help='frames advanced per exported frame while the arms move')
p.add_argument('--roll-speed', type=int, default=4, help='the same, while the wrist rolls the mug')
p.add_argument('--pause-frames', type=int, default=2, help='frames kept per pause; 0 keeps every frame')
p.add_argument('--still-tol', type=float, default=1e-4, help='largest per-frame state change that counts as a pause')
p.add_argument('--image-writer-threads', type=int, default=2)
p.add_argument('--verify-workers', type=int, default=1, help='processes used to read the dataset back')
a = p.parse_args()
root = Path(__file__).resolve().parents[1]
destination = Path(a.output).resolve()
if not destination.is_relative_to((root / 'datasets').resolve()) or (destination.exists() and not a.verify_existing) \
        or (a.verify_existing and not destination.is_dir()):
    raise ValueError('仿真输入或输出路径无效')
captures = []
for name in a.capture:
    source = Path(name).resolve()
    if not source.is_relative_to((root / 'recordings').resolve()):
        raise ValueError('仿真输入或输出路径无效')
    data = json.loads((source / 'capture.json').read_text())
    if data.get('simulation_only') is not True or not data.get('complete') or not data.get('replay_success') \
            or data.get('fps') != 15:
        raise ValueError('只导出完整且抓放成功的仿真记录')
    captures.append((source, data))
# Preserve each camera's actual geometry. Old captures may use a 640px head view; the live
# capture framing uses 768px. Mixing geometries requires a deliberate conversion.
shapes = {}
for source, data in captures:
    for role in ROLES:
        with Image.open(source / data['frames'][0]['images'][role]) as image:
            width, height = image.size
        shape = (height, width, 3)
        allowed = {(480, 640, 3), (480, 768, 3)} if role == 'head' else {(480, 640, 3)}
        if shape not in allowed:
            raise ValueError(f'{role} 相机图像尺寸不支持：{width}×{height}')
        if shapes.setdefault(role, shape) != shape:
            raise ValueError(f'{role} 相机图像尺寸不一致，请分别导出')
features = {'observation.state': {'dtype': 'float32', 'shape': (16,), 'names': STATE_NAMES},
            'action': {'dtype': 'float32', 'shape': (16,), 'names': STATE_NAMES},
            'metadata.source_time_ns': {'dtype': 'int64', 'shape': (1,), 'names': ['simulation_time_ns']},
            'metadata.alignment_offset_ms': {'dtype': 'float32', 'shape': (4,), 'names': ['state', *ROLES]},
            'metadata.action_age_ms': {'dtype': 'float32', 'shape': (4,),
                                       'names': ['left_joints', 'left_gripper', 'right_joints', 'right_gripper']},
            'metadata.action_recorded_mask': {'dtype': 'float32', 'shape': (16,), 'names': STATE_NAMES}}
for role in ROLES:
    height, width, _ = shapes[role]
    features['observation.images.' + role] = {'dtype': 'image', 'shape': (3, height, width),
                                              'names': ['channel', 'height', 'width']}


def load_frame(source, frame, index, task):
    if frame['frame_index'] != index or abs(frame['timestamp_s'] - index / 15) > 1e-8:
        raise ValueError('仿真帧序号或时间不连续')
    state = np.asarray(frame['state'], dtype=np.float32)
    action = np.asarray(frame['action'], dtype=np.float32)
    if state.shape != (16,) or action.shape != (16,) or not np.isfinite(state).all() or not np.isfinite(action).all():
        raise ValueError('仿真状态或动作无效')
    row = {'task': task, 'observation.state': state, 'action': action,
           'metadata.source_time_ns': np.asarray([round(frame.get('source_time_s', index / 15) * 1e9)], dtype=np.int64),
           'metadata.alignment_offset_ms': np.zeros(4, dtype=np.float32),
           'metadata.action_age_ms': np.full(4, -1., dtype=np.float32),
           'metadata.action_recorded_mask': np.zeros(16, dtype=np.float32)}
    pixels = {}
    for role in ROLES:
        image = (source / frame['images'][role]).resolve()
        if not image.is_relative_to(source):
            raise ValueError('图像路径无效')
        with Image.open(image) as im:
            arr = np.asarray(im.convert('RGB'))
        if arr.shape != shapes[role]:
            raise ValueError('仿真图像分辨率无效')
        row['observation.images.' + role] = arr
        pixels[role] = arr
    return row, state, action, pixels


def rolling(frame):
    """True while the wrist turns the mug onto the rack, and while it turns back afterwards."""
    if 'phases' in frame:
        text = ' '.join(str(p) for p in frame['phases'].values())
    else:
        text = str(frame.get('phase', ''))
    return '.roll.' in text or '.unroll.' in text


def retime(frames):
    """The source frames to export, in order, so the episode plays back `--speed` times faster.

    A pause is a run of frames whose state barely moves; it is thinned to the first and the last
    frame of the run. The wrist roll of the mug advances at `--roll-speed`.
    """
    state = np.asarray([frame['state'] for frame in frames], dtype=np.float64)
    delta = np.abs(np.diff(state, axis=0)).max(axis=1)
    delta = np.append(delta, 1.0)
    keep, i, n = [], 0, len(frames)
    while i < n:
        keep.append(i)
        if a.pause_frames and delta[i] < a.still_tol:
            j = i
            while j < n and delta[j] < a.still_tol:
                j += 1
            if j - i <= a.pause_frames:
                keep.extend(range(i + 1, j))
            elif a.pause_frames > 1:
                keep.append(j - 1)
            i = j
        else:
            i += a.roll_speed if rolling(frames[i]) else a.speed
    if keep[-1] != n - 1:
        keep.append(n - 1)
    return keep


expected = [(source, data, frame) for source, data in captures
            for frame in (data['frames'][i] for i in retime(data['frames']))]
out = destination
if not a.verify_existing:
    out = destination.with_name(destination.name + '.partial')
    if out.exists():
        raise ValueError('已有未完成的导出目录，拒绝覆盖')
    out.parent.mkdir(parents=True, exist_ok=True)
    ds = LeRobotDataset.create(repo_id='local/' + out.name, fps=15, features=features, root=out,
                               robot_type='opennero_dual7_absolute_position', use_videos=False,
                               image_writer_threads=a.image_writer_threads, video_backend='pyav')
    done = 0
    for source, data in captures:
        for i in retime(data['frames']):
            frame = data['frames'][i]
            ds.add_frame(load_frame(source, frame, i, data['task'])[0])
            done += 1
            if done % 500 == 0:
                print('EXPORT_FRAME', done, '/', len(expected), flush=True)
        ds.save_episode()
    ds.finalize()
    del ds
reader = LeRobotDataset(repo_id='local/' + out.name, root=out, return_uint8=True, video_backend='pyav')
if len(reader) != len(expected):
    raise ValueError('导出帧数不一致')
del reader


def verify(bounds):
    start, stop = bounds
    import torch
    torch.set_num_threads(1)
    reader = LeRobotDataset(repo_id='local/' + out.name, root=out, return_uint8=True, video_backend='pyav')
    for i in range(start, stop):
        source, data, frame = expected[i]
        item = reader[i]
        _, state, action, pixels = load_frame(source, frame, frame['frame_index'], data['task'])
        if not np.allclose(item['observation.state'].numpy(), state, atol=1e-6, rtol=0) \
                or not np.allclose(item['action'].numpy(), action, atol=1e-6, rtol=0):
            raise ValueError('状态或动作回读不一致')
        for role in ROLES:
            returned = item['observation.images.' + role].numpy().transpose(1, 2, 0)
            if np.issubdtype(returned.dtype, np.floating):
                returned = np.rint(returned * 255).astype(np.uint8)
            if returned.dtype != np.uint8 or not np.array_equal(pixels[role], returned):
                raise ValueError('相机图像回读不一致')
    return stop - start


if a.verify_workers > 1:
    import multiprocessing
    step = max(1, -(-len(expected) // a.verify_workers))
    ranges = [(s, min(len(expected), s + step)) for s in range(0, len(expected), step)]
    with multiprocessing.get_context('fork').Pool(len(ranges)) as pool:
        for count in pool.imap_unordered(verify, ranges):
            print('VERIFYED', count, flush=True)
else:
    verify((0, len(expected)))
chunked = LeRobotDataset(repo_id='local/' + out.name, root=out,
                         delta_timestamps={'action': [i / 15 for i in range(50)]}, video_backend='pyav')
if tuple(chunked[0]['action'].shape) != (50, 16):
    raise ValueError('动作块形状不一致')
metadata = {'schema': 'opennero.sim_lerobot_source.v1', 'simulation_only': True, 'not_real_hardware_data': True,
            'calibrated': False, 'fps': 15, 'image_roles': list(ROLES),
            'image_shapes': {role: list(shapes[role]) for role in ROLES},
            'retiming': {'speed': a.speed, 'roll_speed': a.roll_speed, 'pause_frames': a.pause_frames,
                         'still_tol': a.still_tol},
            'episodes': [{'source_capture': str(source),
                          'source_capture_sha256': hashlib.sha256((source / 'capture.json').read_bytes()).hexdigest(),
                          'source_actions_sha256': data['source_actions_sha256'], 'task': data['task'],
                          'source_frames': len(data['frames']), 'frames': len(retime(data['frames'])),
                          'active_sides': data['active_sides']}
                         for source, data in captures],
            'source_time': 'original simulation timeline in nanoseconds, not host receipt time; the dataset '
                           'timeline is retimed, so a frame index no longer maps to a source frame index',
            'state': 'simulated joint feedback in radians and gripper widths in metres',
            'action': 'simulator joint/gripper position targets, not SocketCAN TX or ACK',
            'action_recorded_mask': 'all zero because there were no real hardware transmissions; not a loss mask',
            'action_age_ms': 'all -1 because no hardware command age exists',
            'alignment_offset_ms': 'zero at simulation sampling point, not real sensor synchronization',
            'verification': 'all states, actions and pixels roundtrip; 50x16 action chunk'}
(out / 'opennero').mkdir(exist_ok=True)
(out / 'opennero' / 'simulation_source.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + '\n')
if not a.verify_existing:
    out.rename(destination)
print('SIM_LEROBOT_VERIFIED', destination, 'episodes', len(captures), 'frames', len(expected), flush=True)
