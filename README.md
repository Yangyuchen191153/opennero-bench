# OpenNero Bench

A real-to-sim bimanual manipulation benchmark adapted for the **AgileX Open Nero** dual-arm robot (松灵 Open Nero 双臂平台).

<p align="center">
  <img src="docs/media/opennero_front.png" width="460" alt="Open Nero dual-arm robot, front view"/>
</p>
<p align="center"><sub>AgileX Open Nero workstation — front view (dual 7-DoF arms, head and wrist cameras)</sub></p>

The benchmark runs in Isaac Sim 6.2 / Isaac Lab 3.0 with measured hand-eye camera calibration and 240 Hz contact physics. Policies receive only camera images and joint states and are scored from final physical states; reference expert trajectories pass an independent trace auditor before being used.

## Tasks

The two tasks target different capabilities: **semantic reasoning with memory** versus **long-horizon execution**.

### Task 1 · Drawer Pick-and-Place — comprehension, reasoning, and memory

Each drawer of a three-drawer cabinet contains an **exemplar object** representing a category, and tabletop objects must be sorted by **category kind** — not by a drawer index given in the instruction.

Because drawer contents are hidden again once a drawer is closed, the policy cannot solve the task from a single glance or from proprioception alone. It must:

- **Comprehend** the task instruction and the visual semantic category of objects (an object need only be the same *kind* as the exemplar, not an identical instance).
- **Reason** which tabletop objects belong to each drawer's category, which drawer is their target layer, and when a drawer has no matching tabletop object (open, look, and close it again without placing).
- **Remember** what each drawer held after closing it, and track which objects have already been handled, over an episode spanning thousands of frames.

Task instruction given to the policy (no drawer-to-category mapping is revealed):

> Tidy the table: open the drawers from the top down, see what is already in each, put in the objects of the same kind and close it again; stop once nothing is left on the table.

Layouts, generator, and closed-loop evaluator: [`layouts/drawer_pick_place/`](layouts/drawer_pick_place), [`scripts/gen_tidy_layout_v6.py`](scripts/gen_tidy_layout_v6.py), [`scripts/tidy_eval_env_v6.py`](scripts/tidy_eval_env_v6.py). `distractors` on the table are simulated and must not be placed into drawers.

### Task 2 · Drawer + Mug Hanging — complex long-horizon execution

An episode chains **2–4 heterogeneous subgoals** (1 mug hang plus 1–3 drawer placements) into one multi-minute sequence: pulling drawers by their handles, placing objects into shallow drawer cavities and pushing panels shut, and grasping a mug, rolling the wrist **180°** to invert it, and seating it **mouth-down on a narrow rack peg**.

Here the goal subgoals are stated in the instruction; the challenge is sustained, accurate **long-horizon execution**: multi-skill ordering, left/right fixture swaps, optional bimanual handover, stable grasp retention, and precise peg insertion without disturbing earlier placements.

Layouts, generator, and closed-loop evaluator: [`layouts/drawer_mug_rack/`](layouts/drawer_mug_rack), [`scripts/gen_tidy_layout_v2.py`](scripts/gen_tidy_layout_v2.py), [`scripts/tidy_eval_env_v2.py`](scripts/tidy_eval_env_v2.py).

**Official splits:** [`splits/benchmark_v0.json`](splits/benchmark_v0.json) lists **40 train / 10 val / 10 test** layouts per task with disjoint seeds, plus 3 showcase layouts per task.

## Simulation showcase

All clips come from verified Isaac Sim physical rollouts rendered by synchronized state replay (rendering does not advance physics). Each frame shows head view (top) and left/right wrist views (bottom). GIFs are time-compressed highlight montages.

<table>
  <tr>
    <td width="50%" align="center"><img src="docs/media/task1_s6019.gif" width="100%" alt="Task 1 Drawer Pick-and-Place"/></td>
    <td width="50%" align="center"><img src="docs/media/task2_s2090.gif" width="100%" alt="Task 2 Drawer and Mug Hanging"/></td>
  </tr>
  <tr valign="top">
    <td><b>Drawer Pick-and-Place</b> · pulls open drawers to inspect exemplars and places matching objects (<a href="layouts/drawer_pick_place/showcase/tidy6x_s6019.json">layout</a>)</td>
    <td><b>Drawer + Mug Hanging</b> · 180° wrist roll and mouth-down rack hang + drawer placement (<a href="layouts/drawer_mug_rack/showcase/tidy2x_s2090_d1.json">layout</a>)</td>
  </tr>
</table>

<details>
<summary>More rollouts with different lighting, layouts, and bimanual handover</summary>

| Task 1 (sharp shadows, handover) | Task 1 (dark wood grain, handover) |
| --- | --- |
| ![s6030](docs/media/task1_s6030.gif) | ![s6337](docs/media/task1_s6337.gif) |
| [`tidy6x_s6030.json`](layouts/drawer_pick_place/showcase/tidy6x_s6030.json) | [`tidy6x_s6337.json`](layouts/drawer_pick_place/showcase/tidy6x_s6337.json) |

| Task 2 (long shadows, 4 subgoals) | Task 2 (mirrored layout) |
| --- | --- |
| ![s2014](docs/media/task2_s2014.gif) | ![s2081](docs/media/task2_s2081.gif) |
| [`tidy2x_s2014_d3.json`](layouts/drawer_mug_rack/showcase/tidy2x_s2014_d3.json) | [`tidy2x_s2081_d2.json`](layouts/drawer_mug_rack/showcase/tidy2x_s2081_d2.json) |

</details>

## Hardware

- **Robot:** AgileX Open Nero dual-arm workstation (松灵 Open Nero) — two 7-DoF arms with parallel grippers on a 120 × 80 cm workbench.
- **Cameras:** 3 × Intel RealSense D435-series RGB cameras (1 head, 2 wrist), capturing at 848×480, 15 fps.
- **Physical fixtures:** Desktop three-drawer cabinet and wooden mug rack, with tabletop props modelled after real objects. Camera intrinsics/extrinsics and fixture geometry are matched from real measurements.

## Policy interface and scoring

Policies run at **15 Hz** over **240 Hz** physics (`tidy_eval_env_v6.py` for Task 1, `tidy_eval_env_v2.py` for Task 2):

- Observation: `obs["state"]` (16 floats: 7 left joints, 7 right joints, 2 gripper widths) and `obs["images"]` (`head` 768×480, `left_wrist` / `right_wrist` 640×480 RGB arrays when `--render` is set).
- Action: 16-float next target. Policy returns `None` to end the episode (or stops at `--max-steps`); last action held for 1.5 s before scoring.
- Policy template (`make_policy(info)` returns a callable `policy(obs)`):

```python
def make_policy(info):
    def policy(obs):
        return list(obs["state"])  # 16-dim target, or None to end the episode
    return policy
```

**Scoring is state-only** (computed from recorded object poses, drawer joints, and finger forces, saved to `score.json`):

- Drawer subgoal passes when the object rests inside its target drawer and that drawer is closed (`< 0.015 m`).
- Mug-rack subgoal passes when the mug is on its peg mouth-down (`tilt > 155°`).
- Every subgoal requires hands released (`< 0.05 N` contact) and a stable final second (`< 2 mm` and `< 2°` drift).
- **Task 1 additional episode checks** (`tidy_eval_env_v6.py`): all exemplar objects remain inside their drawers, all distractors remain on the table, and all drawers are closed. Episode `success` requires passing both the subgoal checks and these scene-integrity checks.
- Reported fields: `success` (episode binary), `score` (fraction of placement subgoals completed), and `collateral_damage` (objects knocked out of the tabletop area).

Expert reference rollouts are separately checked by `scripts/audit_prop_run.py` (bilateral finger contact `> 0.95`, carry slip `< 8 mm`, post-release drift `< 2 mm` over 1 s). Expert audit pass rate is not policy benchmark success rate.

## Quickstart

Dependencies (not vendored): Isaac Sim **6.2**, Isaac Lab **3.0**, cuRobo, `pinocchio` (`libpinocchio`), `coal`, `pyyaml`, `ffmpeg`.

```bash
export OPENNERO_PYTHON=/path/to/venv-isaac6/bin/python
export SIM_GPU=0 RENDER_GPU=0

# 1. Generate verified expert rollouts with independent audit and video replay
bash scripts/run_expert.sh outputs/t1 \
    --layout layouts/drawer_pick_place/tidy6x_s75000.json --tidy
bash scripts/run_expert.sh outputs/t2 \
    --layout layouts/drawer_mug_rack/showcase/tidy2x_s2090_d1.json --tidy

# 2. Closed-loop policy evaluation (EVAL_ENV selects the task's evaluator)
EVAL_ENV=tidy_eval_env_v6.py bash scripts/run_eval.sh \
    layouts/drawer_pick_place/tidy6x_s75000.json 0 outputs/eval_t1 \
    --policy my_policy:make_policy --policy-dir /path/to/policies --render --max-steps 6000

EVAL_ENV=tidy_eval_env_v2.py bash scripts/run_eval.sh \
    layouts/drawer_mug_rack/showcase/tidy2x_s2090_d1.json 0 outputs/eval_t2 \
    --policy my_policy:make_policy --policy-dir /path/to/policies --render --max-steps 6000

# 3. Generate more layouts with new seeds
$OPENNERO_PYTHON scripts/gen_tidy_layout_v6.py --seeds 76001,76002
$OPENNERO_PYTHON scripts/gen_tidy_layout_v2.py --seeds 3001,3002 --drawer 2
```

For comparable benchmark numbers, evaluate over fixed `splits/benchmark_v0.json` lists with identical `--rate`, `--hold`, and `--final-hold-seconds` settings and report mean `success`, mean `score`, and collateral-damage rate.

## License

MIT (see [LICENSE](LICENSE)). Isaac Sim, Isaac Lab, cuRobo, pinocchio, coal, and LeRobot remain under their respective upstream licenses.
