"""Device-free alignment and provenance checks, shared by export and tests."""
import bisect
import hashlib
import json
import math
from pathlib import Path
import re
import struct

SIDES = ('left', 'right')
ROLES = ('head', 'left_wrist', 'right_wrist')
STATE_NAMES = [f'{side}_joint{i}' for side in SIDES for i in range(1, 8)] + ['left_gripper_width', 'right_gripper_width']
LEGACY_SNAPSHOT_READ_SKEW_S = .010
COMPLETED_SNAPSHOT_READ_SKEW_S = .001
JOINT_IDS = (0x155, 0x156, 0x157, 0x170)
FAULTS = ('voltage_too_low','motor_overheating','driver_overcurrent','driver_overheating',
          'collision_status','driver_error_status','stall_status','sensor_status')


def read_jsonl(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def safe_child(parent, name, pattern=r'[a-zA-Z0-9_-]+'):
    parent = Path(parent).resolve()
    if not isinstance(name, str) or not re.fullmatch(pattern, name):
        raise ValueError('记录编号无效')
    child = (parent / name).resolve()
    if child.parent != parent or not child.is_dir():
        raise ValueError('记录不存在或路径越界')
    return child


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def vector(value, count):
    if not isinstance(value, list) or len(value) != count or any(type(v) not in (float, int) or not math.isfinite(v) for v in value):
        raise ValueError('关节或夹爪数值缺失/非有限值')
    return value


def indexed(rows):
    if not rows:
        raise ValueError('记录缺少必要数据流')
    times = [r['host_monotonic_ns'] for r in rows]
    if any(type(t) is not int for t in times) or any(b <= a for a,b in zip(times,times[1:])):
        raise ValueError('原始时间戳不严格递增')
    return times


def nearest(times, t, tolerance_ns, causal=False, stream="数据"):

    i = bisect.bisect_right(times, t)
    choices = [k for k in ((i-1,) if causal else (i-1,i)) if 0 <= k < len(times)]
    if not choices:
        raise ValueError('共同时间区间缺少数据')
    j = min(choices, key=lambda k: abs(times[k]-t))
    if abs(times[j]-t) > tolerance_ns:
        raise ValueError(f'存在掉帧或动作/状态过期；拒绝填零、跨缺口拼接（{stream}，偏差 {abs(times[j]-t)/1e6:.1f}ms，上限 {tolerance_ns/1e6:g}ms）')
    return j


def feedback_timestamp_valid(row, stamp):
    # Legacy recorder timestamps preceded monitor.snapshot(). CAN receive
    # threads can update during that read; this is not stale feedback.
    # New records timestamp snapshot completion and retain the tighter bound.
    skew = (COMPLETED_SNAPSHOT_READ_SKEW_S if row.get('snapshot_timestamp_position') == 'completion'
            else LEGACY_SNAPSHOT_READ_SKEW_S)
    return (type(stamp) in (float, int) and math.isfinite(stamp)
            and -skew <= row['host_time_ns']/1e9 - stamp <= .1)


def state_vector(row, training=False, controlled_sides=SIDES):
    q, widths = [], []
    for side in SIDES:
        a = row.get('arms', {}).get(side, {})
        if not a.get('online') or a.get('joint_groups_coherent') is False:
            raise ValueError(side+' 关节观测离线或不一致')
        q += vector(a.get('angles'),7)
        # Freshness is checked against each sample's own timestamp, never now.
        stamp = a.get('timestamp')
        if not feedback_timestamp_valid(row, stamp):
            raise ValueError(side+' 关节反馈时间过期')
        item = a.get('jointA') or {}
        g = item.get('value') or {}
        width = g.get('value')
        if not item.get('fresh') or g.get('mode') != 'width' or type(width) not in (float,int) or not math.isfinite(width) or not 0 <= width <= .105:
            raise ValueError(side+' 夹爪宽度缺失或无效')
        if not feedback_timestamp_valid(row, item.get('timestamp')):
            raise ValueError(side+' 夹爪反馈时间过期')
        if item.get('measurement_valid') is False or item.get('measurement_issue') or g.get('measurement_issue'):
            raise ValueError(side+' 夹爪测量标记异常')
        widths.append(width)
        if training:
            status = a.get('status') or {}
            if not status.get('fresh') or status['value'].get('err_code') or status['value'].get('arm_status') not in (0,6):
                raise ValueError(side+' 存在控制器异常或急停，不能导出训练示范')
            drivers = a.get('drivers',[])
            if len(drivers) != 7 or any(not x.get('fresh') or (side in controlled_sides and x['value'].get('flags',{}).get('driver_enable_status') is not True) for x in drivers):
                raise ValueError(side+' 七关节未全部使能，不能导出双臂动作示范')
            for flags in [g.get('flags',{}),*[x['value'].get('flags',{}) for x in drivers]]:
                if any(flags.get(f) for f in FAULTS):
                    raise ValueError(side+' 电机存在故障标志')
            if side in controlled_sides and g.get('flags',{}).get('driver_enable_status') is not True:
                raise ValueError(side+' 夹爪未使能')
    return q + widths


def command_streams(folder):
    streams = {s:{'joints':[], 'gripper':[]} for s in SIDES}
    rows = []
    for path in sorted(folder.glob('tx_*.jsonl')):
        rows += read_jsonl(path)
    if not rows:
        raise ValueError('这份旧记录没有逐条实际发送动作；可选择“仅观测”转换并回放，新采集才记录动作')
    rows.sort(key=lambda r:r['host_monotonic_ns'])
    pending = {s:{} for s in SIDES}
    for row in rows:
        side = row.get('side')
        if side not in SIDES or row.get('schema') != 'opennero.tx.v1':
            raise ValueError('动作日志格式无效')
        if row.get('accepted') is not True:
            raise ValueError('记录中存在 CAN 发送失败，不能标为训练数据')
        cid, t = row['can_id'], row['host_monotonic_ns']
        data = bytes.fromhex(row['data_hex'])
        if row.get('is_extended_id') or row.get('dlc') != 8 or len(data) != 8:
            raise ValueError('动作帧长度或协议异常')
        if cid in JOINT_IDS:
            # Require one complete consecutive 4-frame seven-joint command.
            p = pending[side]
            if cid == JOINT_IDS[0]:
                p.clear()
            if len(p) >= 4 or cid != JOINT_IDS[len(p)]:
                raise ValueError('七关节发送帧不完整或顺序异常')
            p[cid] = row
            if len(p) == 4:
                if t-p[JOINT_IDS[0]]['host_monotonic_ns'] > 20_000_000:
                    raise ValueError('七关节动作帧时间跨度超过20ms')
                angles = []
                for key in JOINT_IDS[:3]:
                    angles += list(struct.unpack('>ii',bytes.fromhex(p[key]['data_hex'])))
                angles.append(struct.unpack('>i',data[:4])[0])
                streams[side]['joints'].append({'host_monotonic_ns':t,'value':[v*math.pi/180000 for v in angles]})
                p.clear()
        elif cid == 0x159:
            if data[6] != 1 or data[7] != 0:
                raise ValueError('记录含失能、清错、角度模式或零点设置；不能当宽度动作示范')
            if int.from_bytes(data[4:6],'big')!=1000:
                raise ValueError('当前16维动作规范要求固定1N夹爪指令；可变力指令需扩展动作规范')
            width = struct.unpack('>i',data[:4])[0]*1e-6
            if not 0 <= width <= .1:
                raise ValueError('夹爪目标超出0–100mm')
            streams[side]['gripper'].append({'host_monotonic_ns':t,'value':[width]})
        elif cid not in (0x151,):
            raise ValueError(f'采集中出现非示范控制指令 0x{cid:x}，不能导出训练数据')
    if any(pending.values()):
        raise ValueError('末尾七关节动作帧未完整发送')
    for side in SIDES:
        for component, values in streams[side].items():
            if values:indexed(values)
        if bool(streams[side]['joints']) != bool(streams[side]['gripper']):
            raise ValueError(side+' 动作流不完整，需要该侧七关节和夹爪实际发送动作')
    if not any(parts['joints'] for parts in streams.values()):
        raise ValueError('没有完整的关节与夹爪实际发送动作')
    return streams


def passive_observation(row, side):
    """Validate a genuinely stationary arm, never substitute missing feedback."""
    a=row.get('arms',{}).get(side,{})
    if not a.get('online') or a.get('joint_groups_coherent') is False:
        raise ValueError(side+' 未参与侧的反馈缺失，不能生成保持参考')
    q=vector(a.get('angles'),7)
    item=a.get('jointA') or {};g=item.get('value') or {};width=g.get('value')
    for stamp in (a.get('timestamp'),item.get('timestamp')):
        if not feedback_timestamp_valid(row, stamp):
            raise ValueError(side+' 未参与侧反馈过期，不能生成保持参考')
    if not item.get('fresh') or g.get('mode')!='width' or type(width) not in (int,float) or not math.isfinite(width) or not 0<=width<=.105:
        raise ValueError(side+' 未参与侧夹爪反馈无效')
    return q+[width]


def plan_episode(folder, fps=15, training=False, trim_idle=False, *, hash_sources=True):
    folder = Path(folder).resolve()
    meta = json.loads((folder/'metadata.json').read_text())
    if meta.get('status') != 'complete' or meta.get('error'):
        raise ValueError('仅转换正常结束、无记录错误的数据')
    if training and (folder/'action_logging_error.txt').exists():
        raise ValueError('动作日志写入失败，不能导出训练数据')
    states = read_jsonl(folder/'states.jsonl')
    state_times = indexed(states)
    images = {role:[] for role in ROLES}
    for row in read_jsonl(folder/'frames.jsonl'):
        role = row.get('role')
        if role in images:
            file = (folder/row['file']).resolve()
            if not file.is_relative_to(folder/'images') or not file.is_file():
                raise ValueError('图像文件缺失或路径越界')
            images[role].append({**row,'path':str(file)})
    image_times = {role:indexed(rows) for role,rows in images.items()}
    commands = command_streams(folder) if training else None
    active_sides=tuple(s for s in SIDES if commands[s]['joints']) if training else SIDES
    held_sides=tuple(s for s in SIDES if s not in active_sides) if training else ()
    passive_ranges={}
    for side in held_sides:
        if any((r.get('masters',{}).get(side,{}).get('control') or {}).get('active') for r in states):
            raise ValueError(side+' 随动开启却缺少动作日志，不能当作静止保持侧')
        observed=[passive_observation(row,side) for row in states]
        ranges=[max(v[i] for v in observed)-min(v[i] for v in observed) for i in range(8)]
        if max(ranges[:7])>.02 or ranges[7]>.003:
            raise ValueError(side+' 没有动作日志但实测移动超过1.15°或3mm，不能生成固定保持动作')
        passive_ranges[side]={'max_joint_range_rad':max(ranges[:7]),'gripper_range_m':ranges[7]}
    if training:commands={s:commands[s] for s in active_sides}
    action_times = {s:{k:indexed(v) for k,v in parts.items()} for s,parts in commands.items()} if training else {}
    starts = [state_times[0],*[v[0] for v in image_times.values()]]
    ends = [state_times[-1],*[v[-1] for v in image_times.values()]]
    for parts in action_times.values():
        starts += [v[0] for v in parts.values()]
        ends += [v[-1] for v in parts.values()]
    start, end = max(starts), min(ends)
    if training and (start-state_times[0]>500_000_000 or state_times[-1]-end>500_000_000):
        if not trim_idle:
            raise ValueError('示范开头或结尾缺少超过0.5秒的图像/动作；若是等待段，请明确选择去掉首尾等待段')
        # Use actual send times, not the slower diagnostic active flag. Permit
        # only margins without commanded motion. Camera loss cannot cut off
        # a task while command streams continue. The allowance is bounded by
        # the gripper's declared maximum action age, not an arbitrary gap fill.
        if any(v[0]<start-200_000_000 or v[-1]>end+200_000_000 for parts in action_times.values() for v in parts.values()):
            raise ValueError('待裁剪区间仍有实际动作，不能当作首尾等待段删除')
    count = math.floor((end-start)*fps/1e9)+1
    if count < 2:
        raise ValueError('共同有效数据不足两帧')
    frames = []
    hold_references={}
    for i in range(count):
        t = start+round(i*1e9/fps)
        j = nearest(state_times,t,40_000_000,causal=True,stream='关节状态')
        row = states[j]
        values = state_vector(row,training,active_sides)
        if i==0:
            for side in held_sides:
                observed=passive_observation(row,side)
                hold_references[side]={'joints':observed[:7],'gripper_width_m':min(.1,observed[7]),
                    'source':'first_aligned_observation','source_time_ns':row['host_monotonic_ns']}
        selected = {role:images[role][nearest(image_times[role],t,50_000_000,stream=role+' 相机')] for role in ROLES}
        action, action_stamps = None, []
        if training:
            joints, grips = [], []
            for side in SIDES:
                if side in held_sides:
                    joints.extend(hold_references[side]['joints']);grips.append(hold_references[side]['gripper_width_m'])
                    action_stamps.extend([None,None])
                    continue
                for component in ('joints','gripper'):
                    times = action_times[side][component]
                    c = commands[side][component][nearest(times,t,100_000_000 if component=='joints' else 200_000_000,causal=True,stream=side+' '+component)]
                    (joints if component=='joints' else grips).extend(c['value'])
                    action_stamps.append(c['host_monotonic_ns'])
            action = vector(joints+grips,16)
        stamps = [state_times[j],*[selected[r]['host_monotonic_ns'] for r in ROLES]]
        frames.append({'source_time_ns':t,'state':values,'action':action,
                       'images':{r:selected[r]['path'] for r in ROLES},
                       'alignment_ms':[(v-t)/1e6 for v in stamps],
                       'action_age_ms':[(t-v)/1e6 if v is not None else -1. for v in action_stamps],
                       'action_recorded_mask':[float(s in active_sides) for s in SIDES for _ in range(7)]+[float(s in active_sides) for s in SIDES] if training else None})
    feedback_leads = [max(0., (stamp-row['host_time_ns']/1e9)*1000)
                      for row in states for arm in row.get('arms',{}).values()
                      for stamp in (arm.get('timestamp'), (arm.get('jointA') or {}).get('timestamp'))
                      if type(stamp) in (int,float) and math.isfinite(stamp)]
    snapshot_timing = {'completion_timestamp_rows':sum(row.get('snapshot_timestamp_position') == 'completion' for row in states),
                       'legacy_timestamp_rows':sum(row.get('snapshot_timestamp_position') != 'completion' for row in states),
                       'max_feedback_lead_ms':max(feedback_leads,default=0.)}
    selected_images=sorted({Path(p) for f in frames for p in f['images'].values()})
    sources = [folder/'metadata.json',folder/'states.jsonl',folder/'frames.jsonl',*sorted(folder.glob('tx_*.jsonl')),*selected_images]
    excluded_warnings=sorted({s+': '+str(row.get('masters',{}).get(s,{}).get('control',{}).get('reason'))
                              for t,row in zip(state_times,states) if t<start or t>end for s in SIDES
                              if row.get('masters',{}).get(s,{}).get('control',{}).get('reason')})
    return {'id':folder.name,'config':meta['config'],'frames':frames,
            'active_sides':list(active_sides),'held_sides':list(held_sides),
            'hold_references':hold_references,'passive_ranges':passive_ranges,'snapshot_timing':snapshot_timing,
            'excluded_control_warnings':excluded_warnings,
            'synthetic_test_only':bool(meta.get('synthetic_test_only')),
            'idle_trim_authorized':bool(trim_idle and training),
            'source_hashes':{str(p.relative_to(folder)):digest(p) for p in sources} if hash_sources else {},
            'trimmed_start_s':(start-state_times[0])/1e9,'trimmed_end_s':(state_times[-1]-end)/1e9,
            'zero_reference':meta.get('joint_zero_reference','historical reference unspecified')}
