# OpenNero Bench

A real-to-sim bimanual manipulation benchmark adapted for the **AgileX Open Nero** dual-arm robot (松灵 Open Nero 双臂平台).

<p align="center">
  <img src="docs/media/opennero_front.png" width="460" alt="Open Nero dual-arm robot, front view"/>
</p>
<p align="center"><sub>AgileX Open Nero workstation — front view (dual 7-DoF arms, head and wrist cameras)</sub></p>

The benchmark runs in Isaac Sim 6.2 / Isaac Lab 3.0 with measured hand-eye camera calibration and 240 Hz contact physics. Policies receive only camera images and joint states and are scored from final physical states; reference expert trajectories pass an independent trace auditor before being used.

## Tasks

| Task | Goal | Subgoals | Randomization |
| --- | --- | --- | --- |
| **Drawer Pick-and-Place** | Pick tabletop objects into their target cabinet drawers and close them | 2–3 drawer placements | Object pose & yaw, target layer, cabinet position, lighting and tabletop material, optional handover |
| **Drawer + Mug Hanging** | Drawer placements plus hanging a mug mouth-down on a rack peg | 2–4 (1 mug hang + 1–3 drawer placements) | Cabinet and rack positions (left/right swaps), mug colour, drawer objects, lighting/material, handover layouts |

Official layouts are listed in [`splits/benchmark_v0.json`](splits/benchmark_v0.json): **40 train / 10 val / 10 test** layouts per task (disjoint seeds), plus 3 showcase layouts per task. Layout files are in [`layouts/`](layouts).

## Simulation showcase

All clips below are recorded from verified Isaac Sim physical rollouts and rendered by synchronized state replay (rendering does not advance physics). Each frame shows the robot's three cameras: head view on top, left and right wrist views below.

<table>
  <tr>
    <td width="50%" align="center"><img src="docs/media/task1_s6019.gif" width="100%" alt="Task 1 Drawer Pick-and-Place"/></td>
    <td width="50%" align="center"><img src="docs/media/task2_s2090.gif" width="100%" alt="Task 2 Drawer and Mug Hanging"/></td>
  </tr>
  <tr valign="top">
    <td><b>Drawer Pick-and-Place</b> · oak veneer, soft light, 3 drawer placements (<a href="layouts/drawer_pick_place/showcase/tidy6x_s6019.json">layout</a>)</td>
    <td><b>Drawer + Mug Hanging</b> · bright light, cream mug on rack + bottle to drawer (<a href="layouts/drawer_mug_rack/showcase/tidy2x_s2090_d1.json">layout</a>)</td>
  </tr>
</table>

<details>
<summary>More rollouts with different lighting, layouts, and bimanual handover</summary>

| Drawer Pick-and-Place (sharp shadows, handover) | Drawer Pick-and-Place (dark wood grain, handover) |
| --- | --- |
| ![s6030](docs/media/task1_s6030.gif) | ![s6337](docs/media/task1_s6337.gif) |
| Layout: [`tidy6x_s6030.json`](layouts/drawer_pick_place/showcase/tidy6x_s6030.json) | Layout: [`tidy6x_s6337.json`](layouts/drawer_pick_place/showcase/tidy6x_s6337.json) |

| Drawer + Mug Hanging (long shadows, 4 subgoals) | Drawer + Mug Hanging (mirrored layout) |
| --- | --- |
| ![s2014](docs/media/task2_s2014.gif) | ![s2081](docs/media/task2_s2081.gif) |
| Layout: [`tidy2x_s2014_d3.json`](layouts/drawer_mug_rack/showcase/tidy2x_s2014_d3.json) | Layout: [`tidy2x_s2081_d2.json`](layouts/drawer_mug_rack/showcase/tidy2x_s2081_d2.json) |

</details>

## Real-to-Sim alignment

- **Cameras:** Measured 2026-12-17 intrinsics and extrinsics. Real 848×480 YUYV streams are cropped and mapped to head **768×480** (HFOV **64.9°**) and wrists **640×480** rotated **180°** to match the inverted wrist mounting. Small visual pitch offsets (−1° head, −5.7° left wrist) are explicitly recorded.
- **Fixtures:** Cabinet handle heights measured on the real cabinet are 60 / 145 / 230 mm. Calibrated layouts use 5 mm foot pads, placing simulated handles at 59.7 / 145.0 / 232.3 mm.
- **Contact physics:** Gripper fingers are mimic-coupled and hold objects by contact friction and force, with no object-to-hand welding.

## Evaluation

**Policy interface** (`scripts/tidy_eval_env_v2.py`, 15 Hz policy rate over 240 Hz physics):

- Observation: `obs["state"]` (16 floats: 7 left joints, 7 right joints, 2 gripper widths), and `obs["images"]` (`head`, `left_wrist`, `right_wrist` RGB arrays when `--render` is set).
- Action: 16-float next joint/gripper target. The policy returns `None` to end the episode (or stops at `--max-steps`), after which the last action is held for 1.5 s before scoring.
- The policy is a callable built by `make_policy(info)`; it never receives expert phase labels or ground-truth object poses.

```python
def make_policy(info):
    def policy(obs):
        return list(obs["state"])  # 16-dim target, or None to end the episode
    return policy
```

**State-only scoring** (`scripts/score_tidy_run.py`, run automatically at the end of every rollout and saved to `score.json`):

- A drawer subgoal passes when the object rests inside its target drawer and that drawer is closed (`< 0.015 m`).
- A mug-rack subgoal passes when the mug is on its peg mouth-down (`tilt > 155°`).
- Every subgoal requires hands released (contact `< 0.05 N`) and a stable final second (`< 2 mm` and `< 2°` drift).
- Outputs: episode `success`, mean subgoal `score`, and `collateral_damage` (any object knocked off the tabletop area).

**Expert auditing** (`scripts/audit_prop_run.py`) independently checks recorded physical traces before reference runs are published: bilateral finger contact (`> 0.95`), carry slip `< 8 mm`, post-release drift `< 2 mm` over 1 s, and final placement at the goal. Expert audit pass rate is separate from policy benchmark success rate.

## Quickstart

Dependencies (not vendored): Isaac Sim **6.2**, Isaac Lab **3.0**, cuRobo, `pinocchio` (`libpinocchio`), `coal`, `pyyaml`, `ffmpeg`. Point `OPENNERO_PYTHON` to that environment's Python.

```bash
export OPENNERO_PYTHON=/path/to/venv-isaac6/bin/python
export SIM_GPU=0 RENDER_GPU=0

# 1. Generate an expert rollout, run the independent audit, and render a video
bash scripts/run_expert.sh outputs/t1 \
    --layout layouts/drawer_pick_place/dpp_s70000.json --tidy
bash scripts/run_expert.sh outputs/t2 \
    --layout layouts/drawer_mug_rack/showcase/tidy2x_s2090_d1.json --tidy

# 2. Evaluate a policy module in closed loop (module path added via --policy-dir)
bash scripts/run_eval.sh layouts/drawer_mug_rack/showcase/tidy2x_s2090_d1.json 0 outputs/eval1 \
    --policy my_policy:make_policy --policy-dir /path/to/policies --render --max-steps 6000

# 3. Generate more layouts with a different seed
$OPENNERO_PYTHON scripts/gen_drawer_pick_place.py --start-seed 73000 --count 20
$OPENNERO_PYTHON scripts/gen_tidy_layout_v2.py --seeds 3001,3002 --drawer 2
```

For comparable benchmark numbers, report mean episode `success`, mean subgoal `score`, and collateral-damage rate over the fixed train/val/test lists in `splits/benchmark_v0.json` with the same `--rate`, `--hold`, and `--final-hold-seconds` settings.

## License

MIT (see [LICENSE](LICENSE)). Isaac Sim, Isaac Lab, cuRobo, pinocchio, coal, and LeRobot remain under their respective upstream licenses.
