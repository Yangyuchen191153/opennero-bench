"""Independently verify a physical task trace before publishing its demo."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from grasp_validation import relative_pose, pose_drift, pose_matrix

parser = argparse.ArgumentParser()
parser.add_argument('result')
args = parser.parse_args()
path = Path(args.result).resolve()
result = json.loads(path.read_text())
assert result['success'] and result['validation_scope'] == 'full_task'
scenario, layer = result['scenario'], result['layer']
trace_path = path.parent / ('traj_tidy.json' if scenario == 'tidy' else f'traj_{scenario}_{layer}.json')
trace = json.loads(trace_path.read_text())
times = np.array([f['time_s'] for f in trace])
assert len(trace) > 30 and np.all(np.isfinite(times))
np.testing.assert_allclose(np.diff(times), 8*result['physics_dt_s'], atol=1e-8)
assert all(np.isfinite(f['q']).all() for f in trace)
tasks = result['tasks']
audits = []
# A parallel episode labels every frame per arm, because two arms run two tasks at once.
parallel = 'phases' in trace[0]


def arm_frames(task, side):
    """The frames in which `side` worked on `task`, each tagged with that arm's phase."""
    if parallel:
        return [dict(f, phase=f['phases'][side]) for f in trace if f['tasks'][side] == task['index']]
    return [dict(f, phase=f['phase']) for f in trace if f['task'] == task['index']]


def carry(frames, marker, ends):
    """(side, slip, rotation, contact fraction, last frame) of one carry of the object."""
    start = next(i for i, f in enumerate(frames) if marker in f['phase'])
    end = next(i for i, f in enumerate(frames[start:], start) if f['phase'].endswith(ends))
    side = frames[start]['phase'].split('.')[0]
    samples = [f['grasp'][side] for f in frames[start:end]]
    reference = relative_pose(samples[0]['hand_xyzw'], samples[0]['object'])
    drifts = [pose_drift(reference, relative_pose(s['hand_xyzw'], s['object'])) for s in samples]
    return (side, max(d[0] for d in drifts), max(d[1] for d in drifts),
            float(np.mean([min(s['forces']) > .02 for s in samples])), end)


def carry_of(task, marker, ends):
    """That carry, whichever arm performed it."""
    for side in ('left', 'right'):
        try:
            return carry(arm_frames(task, side), marker, ends)
        except StopIteration:
            continue
    raise AssertionError(f"task {task['index']} has no carry of {marker}")


for task in tasks:
    objkey = task['object'].lower()
    if task['scenario'] == 'drawer_survey':
        # The drawer was opened, looked into and closed; nothing was carried.
        jn = {'bottom': 0, 'mid': 1, 'top': 2}[task['layer']]
        opened = max(f['cab'][jn] for f in trace)
        closed = trace[-1]['cab'][jn]
        assert opened > 0.07 and closed < 0.015, (opened, closed)
        audits.append({'object': task['object'], 'scenario': task['scenario'], 'layer': task['layer'],
                       'drawer_opened_m': opened, 'drawer_final_m': closed})
        continue
    side, max_slip, max_rotation, contact_fraction, _ = carry_of(
        task, f'.{objkey}.lift.wp', ('.release', '.place_release', '.open'))
    assert max_slip < .008 and max_rotation < 12 and contact_fraction > .95
    if parallel:
        # Two arms keep moving after this task's own frames end, so the resting check runs
        # on the object's own pose over the last second of the episode.
        last = trace[-1]
        world = [pose_matrix(f['objects'][objkey]) for f in trace[-30:]]
        final_hand_contact = max(last['contact'][str(task['index'])])
    else:
        last = arm_frames(task, 'left')[-1]
        world = [pose_matrix(f['grasp'][side]['object']) for f in arm_frames(task, 'left')[-30:]]
        final_hand_contact = max(max(last['grasp'][s]['forces']) for s in ('left', 'right'))
    stability = [pose_drift(world[0], p) for p in world]
    assert max(x[0] for x in stability) < .002 and max(x[1] for x in stability) < 2
    assert final_hand_contact < .05
    final = np.array(last['objects'][objkey][:3] if scenario == 'tidy' else last[objkey][:3])
    quat = last['objects'][objkey][3:7] if scenario == 'tidy' else last[objkey][3:7]
    # A lying cylinder may rest at any roll angle about its own axis, so the resting
    # check uses the asset's symmetry axis.
    axis = {'x': 0, 'y': 1, 'z': 2}[task.get('axis', 'z')]
    tilt = float(np.degrees(np.arccos(np.clip(Rotation.from_quat(quat).as_matrix()[2, axis], -1, 1))))
    if task['scenario'] == 'trash':
        bin_x, bin_y = result['layout']['storage']['bin']['xy']
        assert abs(final[0]-bin_x) < .06 and abs(final[1]-bin_y) < .06 and .79 < final[2] < .90
    elif task['scenario'] == 'mugrack':
        rack_x, rack_y = result['layout']['storage']['rack']['xy']
        assert abs(final[0]-(rack_x-.055)) < .02 and abs(final[1]-rack_y) < .02 and abs(final[2]-.913) < .015
        assert tilt > 155
    else:
        cabinet_x, cabinet_y = result['layout']['storage']['cabinet']['xy']
        assert max(last['cab']) < .015
        assert cabinet_x-.12 < final[0] < cabinet_x+.12 and abs(final[1]-cabinet_y) < .12
        # resting surface of each drawer above the table: its floor. The cabinet stands on
        # feet, which the layout records; runs from before the feet were modelled record none.
        feet = result['layout']['storage']['cabinet'].get('feet_m', 0.0)
        floor_z = .80+feet+{'bottom': .0547-.030, 'mid': .1400-.030, 'top': .2273-.030}[task['layer']]
        toppled = task.get('placed_lying', False)
        lying = task.get('axis', 'z') != 'z' or toppled
        # A toppled object was picked lying and rests on its side, so its origin sits
        # one body radius above the drawer floor.
        height = (-.002 < final[2]-floor_z < .035) if toppled else abs(final[2]-floor_z) < .008
        assert height and (abs(tilt-90) < 20 if lying else tilt < 20)
    entry = {'object': task['object'], 'scenario': task['scenario'], 'layer': task['layer'],
             'carried_by': side, 'max_relative_slip_m': max_slip,
             'max_relative_rotation_deg': max_rotation,
             'bilateral_contact_fraction': contact_fraction,
             'final_object_position': final.tolist(), 'final_tilt_deg': tilt,
             'final_one_second_translation_m': max(x[0] for x in stability),
             'final_one_second_rotation_deg': max(x[1] for x in stability),
             'final_hand_contact_N': final_hand_contact}
    if task.get('handover'):
        # The other arm brought the object to the spot first: its carry is held to the same
        # standard, and the object has to be where the layout says the receiver picks it.
        giver, g_slip, g_rotation, g_contact, g_end = carry_of(
            task, f'.{objkey}.give.lift.wp', ('give_release',))
        assert g_slip < .008 and g_rotation < 12 and g_contact > .95
        set_down = np.array(arm_frames(task, giver)[g_end]['objects'][objkey][:3])
        assert np.linalg.norm(set_down[:2] - np.array(task['handover']['xy'])) < .02
        entry.update({'handed_over_by': giver, 'handover_max_relative_slip_m': g_slip,
                      'handover_max_relative_rotation_deg': g_rotation,
                      'handover_bilateral_contact_fraction': g_contact,
                      'handover_set_down_position': set_down.tolist()})
    audits.append(entry)
audit = {'accepted': True, 'scenario': scenario, 'layer': layer, 'frames': len(trace),
         'tasks': audits,
         'result_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
         'trace_sha256': hashlib.sha256(trace_path.read_bytes()).hexdigest()}
(path.parent/'independent_verification.json').write_text(json.dumps(audit, indent=2)+'\n')
print(json.dumps(audit, indent=2))
