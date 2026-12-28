# Evaluation Protocol and Technical Reference

This document collects the low-level specifications kept out of the main README: observation/action spaces, simulator rates, scoring thresholds, expert audit criteria, and camera/fixture calibration notes.

## Simulation stack and timing

- **Simulator:** Isaac Sim 6.2 / Isaac Lab 3.0 (PhysX), physics step `1/240 s`.
- **Policy control rate:** 15 Hz (16 physics ticks per policy step; physical trace recorded every 8 ticks).
- **Episode end and scoring window:** policy returns `None` or reaches `--max-steps`, then holds the last action for `--final-hold-seconds` (default 1.5 s) before final-state scoring.

## Observation and action spaces

- **Robot:** Open Nero dual 7-DoF arms with parallel grippers.
- **State vector `obs["state"]` (16 floats):**
  - left 7 joint positions (rad), right 7 joint positions (rad);
  - left gripper width (m), right gripper width (m).
- **Images `obs["images"]`:** present when `--render` is set:
  - `head`: 768 × 480 RGB uint8;
  - `left_wrist`: 640 × 480 RGB uint8;
  - `right_wrist`: 640 × 480 RGB uint8.
- **Action (16 floats):** next joint and gripper-width targets. Under default `--hold ramp` targets are linearly interpolated across the control step from the previous target (`--hold zero` holds the new target directly).
- **Initialization:** `reset()` advances 8 physics ticks holding the initial command so the first observation matches dataset frame 0.
- **Policy loading:** `--policy module:function` (with `--policy-dir` prepended to `sys.path`) imports `function(info)` which returns `policy(obs) -> action_16d | None`. `--policy replay:<traj_tidy.json>` replays recorded expert commands through the same closed-loop harness.

Policy template (`examples/hold_policy.py`):

```python
def make_policy(info):
    def policy(obs):
        return list(obs["state"])  # 16-dim target; return None to end episode
    return policy
```

Per-task evaluators and instruction strings:

- **Task 1 (`tidy_eval_env_v6.py`):** fixed category instruction without layer mapping. Scene includes exemplar objects in drawers (`drawer_contents`) and tabletop `distractors` as simulated rigid bodies.
- **Task 2 (`tidy_eval_env_v2.py`):** instruction lists explicit subgoals (hang the mug colour on the rack, place named objects in named drawer layers).

## Closed-loop scoring (`scripts/score_tidy_run.py`)

Scoring reads only recorded object poses, drawer joints and finger forces at the end of the trace — never expert phase labels or policy bookkeeping.

For each object in `layout["objects"]`:

| Subgoal check | Threshold |
| --- | --- |
| Drawer placement position | Within `0.12 m` of cabinet centre in x and y; height within `[-0.005, 0.045] m` above measured drawer floor |
| Drawer closed | Target drawer prismatic joint `< 0.015 m` |
| Mug on rack peg | Within `(0.02, 0.02, 0.015) m` of `(rack_x - 0.055, rack_y, TABLE_Z + 0.113)` and tilt of object z-axis `> 155°` (mouth-down) |
| Resting orientation | Upright tilt `< 20°` (or symmetry-axis tilt within `20°` of 90° for lying cylinder-axis assets) |
| Post-release stability | Last 30 trace samples (~1 s): translation `< 0.002 m`, rotation `< 2°` |
| Hands released | Maximum finger contact force over tail `< 0.05 N` |

Episode outputs (`score.json`):

- `score`: fraction of `layout["objects"]` subgoals succeeded (`done / total`);
- `success`: `true` iff all placement subgoals succeed;
- `collateral_damage`: `true` if any object ends outside tabletop bounds `x ∈ (-0.05, 0.85)`, `y ∈ (-0.65, 0.65)` (or below table height);
- **Task 1 additional checks (`tidy_eval_env_v6.py`, stored under `extra_checks`):** each exemplar in `drawer_contents` remains inside its drawer, each `distractor` remains on the table, and all drawer joints `< 0.015 m`. Both `score.json` and `result.json` are written after these checks are merged: episode `success` requires both base placement subgoal success and all `extra_checks`, while `score` remains the placement subgoal fraction (`done / total`).

For benchmark comparisons, report mean episode `success`, mean subgoal `score`, and collateral-damage rate from `score.json` over all fixed layouts in a split of `splits/benchmark_v0.json` with identical `--rate`, `--hold` and `--final-hold-seconds`.

## Independent expert trajectory auditing (`scripts/audit_prop_run.py`)

Every reference expert episode must pass `audit_prop_run.py` before demo publication. The auditor checks dense trace timing consistency, physical grasp quality and post-release outcome:

| Criterion | Threshold |
| --- | --- |
| Carry relative translation slip | `< 8 mm` |
| Carry relative rotation drift | `< 12°` |
| Bilateral finger contact fraction | `> 0.95` (both finger forces `> 0.02 N`) |
| Final 1 s drift after release | `< 2 mm` and `< 2°` |
| Final hand contact force | `< 0.05 N` |
| Drawer survey (look-only layer) | Drawer opened `> 0.07 m` during episode and closed `< 0.015 m` at end |
| Handover (when present) | Giver carry meets slip/contact thresholds; set-down position within `0.02 m` of planned `handover.xy` |

`independent_verification.json` records per-task measurements and SHA-256 hashes of `result.json` and the trajectory file.

## Real-to-Sim calibration summary

- **Cameras:** three Intel RealSense D435 RGB cameras. Real capture mode is 848 × 480 YUYV at 15 fps.
  - Head view: crop `x = 80..847` → 768 × 480; horizontal FOV aligned to measured 64.9°.
  - Wrist views: crop `x = 208..847` → 640 × 480, rotated 180° to match the real inverted wrist camera mounting.
  - Documented visual pitch refinements applied on top of measured 2026-12-17 hand-eye calibration: head `-1°`, left wrist `-5.7°`. Scene selection is pinned in `scripts/scene_selection.py` and `scripts/tidy_eval_env_v*.py` defaults.
- **Cabinet geometry:** handle heights measured on the real cabinet are 60 / 145 / 230 mm above the table. With 5 mm foot pads (`feet_m = 0.005`), simulated handle ball centres sit at 59.7 / 145.0 / 232.3 mm. Some historical showcase layouts (`tidy6x_s6019`, `tidy6x_s6030` and `tidy2x_*` showcase runs) were recorded with 25 mm stand-in foot pads (`feet_m = 0.025`); newly generated official layouts default to `feet_m = 0.005`.
- **Contact model:** gripper fingers use mimic coupling; objects are retained by contact friction (no object-to-hand welding). Rendering replays measured physical states without advancing physics.

## Current expert demonstrator and layout conventions

The expert runner and v6 layout generator enforce causal inspection and collision safety:

- **Inspect before handover/placement:** in drawer flows the arm opens the drawer and performs `look_into_drawer` first; only then is an object from the other side handed over (`hand_over`) and placed.
- **Early release heights:** placement releases the object at `PLACE_RELEASE_GAP = 0.015 m` above set-down height; handover set-down releases at `HANDOVER_RELEASE_GAP = 0.015 m` above the table.
- **Direct handle-to-handle transitions:** after a panel push-close, if the same arm opens the immediately next drawer layer, it moves directly from the panel down to that handle height instead of parking at a high standby pose.
- **Episode termination on cleared table (`TABLE_CLEARED`):** the demonstrator stops as soon as no unstarted placement tasks (`drawer` with objects) remain; lower look-only survey drawers are not opened for nothing. Empty-category drawers that sit above remaining placements are still opened, inspected and closed.
- **Stricter layout collision rules (`gen_tidy_layout_v6.py`):** objects and handover waypoints keep the hand and carried object clear of (a) the robot's torso outline, (b) standing tabletop objects and the open drawer beside handover, and (c) hand paths along the opening and closing sweeps of every drawer reached while that object is still on the table (`sweep_clear` / `drawer_sweep`, including the 15°-down wrist for the bottom handle).

## Quickstart details

Environment variables:

- `OPENNERO_PYTHON`: Python interpreter of an environment with Isaac Sim 6.2, Isaac Lab 3.0 and cuRobo (plus `pinocchio`/`libpinocchio`, `coal`, `pyyaml`, `numpy`, `scipy`, and `ffmpeg` on `PATH`).
- `SIM_GPU` / `RENDER_GPU`: GPU indices for physics and RTX video rendering used by `run_expert.sh`.

Generate layouts:

```bash
$OPENNERO_PYTHON scripts/gen_tidy_layout_v6.py --seeds 76001,76002
$OPENNERO_PYTHON scripts/gen_tidy_layout_v2.py --seeds 3001,3002 --drawer 2
```

Run evaluation with policy module or trace replay:

```bash
EVAL_ENV=tidy_eval_env_v6.py bash scripts/run_eval.sh \
    layouts/drawer_pick_place/tidy6x_s6400.json 0 outputs/eval_t1 \
    --policy my_policy:make_policy --policy-dir /path/to/policies --render --max-steps 6000

EVAL_ENV=tidy_eval_env_v2.py bash scripts/run_eval.sh \
    layouts/drawer_mug_rack/showcase/tidy2x_s2090_d1.json 0 outputs/replay_t2 \
    --policy replay:/path/to/traj_tidy.json --max-steps 6000
```
