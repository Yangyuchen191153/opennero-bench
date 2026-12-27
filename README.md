# OpenNero Bench

**A real-to-sim bimanual manipulation benchmark on the Open Nero dual-arm workstation**, built with Isaac Sim 6.2 / Isaac Lab 3.0, measured camera calibration, seeded visual & spatial randomization, and state-only closed-loop scoring.

![Isaac Sim](https://img.shields.io/badge/Isaac_Sim-6.2-76B900?style=flat-square)
![Isaac Lab](https://img.shields.io/badge/Isaac_Lab-3.0-76B900?style=flat-square)
![Physics](https://img.shields.io/badge/Physics-240_Hz-2E7D6B?style=flat-square)
![Policy rate](https://img.shields.io/badge/Policy_rate-15_Hz-2E7D6B?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-4B5563?style=flat-square)

> **Status:** Private preview with two initial tasks. Expert demonstrations and reference episodes are independently verified against physical traces; policy benchmark scores are produced separately via closed-loop rollouts.

<table>
  <tr>
    <td width="50%" align="center">
      <b>Task 1 · Drawer Pick-and-Place</b><br/>
      <a href="layouts/drawer_pick_place/showcase/tidy6x_s6019.json"><img src="docs/media/task1_s6019.gif" width="100%" alt="Drawer Pick-and-Place demo"/></a><br/>
      <sub>Pull drawer → look inside → grasp → place → close · <a href="layouts/drawer_pick_place/showcase/tidy6x_s6019.json">layout JSON</a></sub>
    </td>
    <td width="50%" align="center">
      <b>Task 2 · Drawer + Mug Hanging</b><br/>
      <a href="layouts/drawer_mug_rack/tidy2x_s2090_d1.json"><img src="docs/media/task2_s2090.gif" width="100%" alt="Drawer and mug hanging demo"/></a><br/>
      <sub>180° wrist roll & mouth-down rack hang + drawer placement · <a href="layouts/drawer_mug_rack/tidy2x_s2090_d1.json">layout JSON</a></sub>
    </td>
  </tr>
</table>

**Jump to:** [Tasks](#tasks) · [Simulation showcase](#simulation-showcase) · [Real-to-Sim alignment](#real-to-sim-alignment) · [Observation & policy interface](#observation-action-and-policy-interface) · [Scoring & auditing](#scoring-and-independent-auditing) · [Quickstart](#quickstart) · [Data export](#lerobot-dataset-export)

---

## Tasks

| | **Task 1 — Drawer Pick-and-Place** | **Task 2 — Drawer + Mug Hanging** |
| --- | --- | --- |
| ID | `drawer_pick_place` | `drawer_mug_rack` |
| Goal | Place each tabletop object into its target drawer of a 3-drawer cabinet and close the drawer | Complete drawer placements **and** hang a mug mouth-down on a wooden mug rack peg |
| Subgoals per episode | **2–3** drawer placements (in official generated layouts) | **2–4** subgoals: 1 mug-rack hang + 1–3 drawer placements |
| Distinguishing skill | Drawer handle grasp/pull, tilted tabletop grasp, placement into shallow drawer cavities, clean panel push-close | **180° wrist roll** and inverted seating on a peg; 2-subgoal to 4-subgoal sequencing |
| Mug rack present | No | Yes (`rack`) |
| Randomization | Object positions & yaw, target drawer layers (`top`/`mid`/`bottom`), cabinet `xy`, lighting intensity & key-light pose/colour, tabletop material/wood texture; optional handover waypoints | Cabinet & rack positions (left/right swaps), mug colour, drawer objects & layers, handover/parallel layout support, seeded lighting & material variation |
| Layout files | [`layouts/drawer_pick_place/`](layouts/drawer_pick_place/) | [`layouts/drawer_mug_rack/`](layouts/drawer_mug_rack/) |
| Generator | [`scripts/gen_drawer_pick_place.py`](scripts/gen_drawer_pick_place.py) | [`scripts/gen_tidy_layout_v2.py`](scripts/gen_tidy_layout_v2.py) |
| Official splits | [`splits/task1_drawer_pick_place.json`](splits/task1_drawer_pick_place.json) — **40 train / 10 val / 10 test** (disjoint seeds `70000–70039`, `71000–71009`, `72000–72009`) + 3 showcase layouts | [`splits/task2_drawer_mug_rack.json`](splits/task2_drawer_mug_rack.json) — **597 train / 299 eval** layout entries with disjoint seed sets |

Single-object scenarios (`--scenario drawer|mugrack|trash`) are also supported on `layouts/default.json` for quick hardware/sim sanity checks.

---

## Simulation showcase

Every clip below comes from a **physical Isaac Sim rollout that passed independent trajectory auditing**, rendered by **synchronized state replay** (rendering never advances simulation physics). Object motion is held by **contact friction and mimic-coupled gripper fingers**, never welded to a hand.

GIFs are two-clip, time-compressed highlight montages of the full episodes. Each links to the exact layout JSON.

### Task 1 · Drawer Pick-and-Place

<table>
  <tr>
    <td width="33%" align="center"><img src="docs/media/task1_s6019.gif" width="100%" alt="Task 1 s6019"/></td>
    <td width="33%" align="center"><img src="docs/media/task1_s6030.gif" width="100%" alt="Task 1 s6030"/></td>
    <td width="33%" align="center"><img src="docs/media/task1_s6337.gif" width="100%" alt="Task 1 s6337"/></td>
  </tr>
  <tr valign="top">
    <td>
      <b>Oak veneer · soft daylight</b><br/>
      <sub>3 drawer placements: iodine bottle → mid, glue stick → bottom, battery box → top. Cabinet at (0.64, +0.20).</sub><br/>
      <a href="layouts/drawer_pick_place/showcase/tidy6x_s6019.json">layout JSON</a>
    </td>
    <td>
      <b>Ash veneer · crisp diagonal shadows</b><br/>
      <sub>3 placements with <b>bimanual handover</b>: stapler → mid, black mouse → bottom, lip balm → top. Cabinet at (0.60, +0.20).</sub><br/>
      <a href="layouts/drawer_pick_place/showcase/tidy6x_s6030.json">layout JSON</a>
    </td>
    <td>
      <b>Hinoki planks · dim ambient, warm key</b><br/>
      <sub>3 placements with <b>bimanual handover</b>: lipstick → bottom, stapler → top, earbuds case → mid. Cabinet at (0.60, −0.12).</sub><br/>
      <a href="layouts/drawer_pick_place/showcase/tidy6x_s6337.json">layout JSON</a>
    </td>
  </tr>
</table>

### Task 2 · Drawer + Mug Hanging

<table>
  <tr>
    <td width="33%" align="center"><img src="docs/media/task2_s2090.gif" width="100%" alt="Task 2 s2090"/></td>
    <td width="33%" align="center"><img src="docs/media/task2_s2014.gif" width="100%" alt="Task 2 s2014"/></td>
    <td width="33%" align="center"><img src="docs/media/task2_s2081.gif" width="100%" alt="Task 2 s2081"/></td>
  </tr>
  <tr valign="top">
    <td>
      <b>Bright high-key light · minimal layout</b><br/>
      <sub>2 subgoals: cream mug → rack, medicine bottle → bottom drawer. Cabinet (0.52, +0.12), rack (0.54, −0.20).</sub><br/>
      <a href="layouts/drawer_mug_rack/tidy2x_s2090_d1.json">layout JSON</a>
    </td>
    <td>
      <b>Strong directional key · long shadows</b><br/>
      <sub>4 subgoals + handover: pink mug → rack, earbuds case → mid (handover), lipstick → bottom, bottle → top. Rack at (0.44, −0.28).</sub><br/>
      <a href="layouts/drawer_mug_rack/tidy2x_s2014_d3.json">layout JSON</a>
    </td>
    <td>
      <b>Warm side light · mirrored fixtures</b><br/>
      <sub>3 subgoals: pink mug → rack (rack on +y side), stapler → bottom, computer mouse → mid. Cabinet (0.58, −0.16), rack (0.44, +0.24).</sub><br/>
      <a href="layouts/drawer_mug_rack/tidy2x_s2081_d2.json">layout JSON</a>
    </td>
  </tr>
</table>

> **Replay note:** Each MP4 frame shows the robot's three cameras — **head view on top, left/right wrist views on the bottom** — with episode and phase labels. Five of the six historical showcase layouts record 25 mm cabinet foot stand-in pads (`feet_m: 0.025`, `tidy6x_s6337` uses 5 mm); newly generated official Task 1 layouts use the measured **5 mm** (`0.005`) foot height.

---

## Real-to-Sim alignment

<p align="center">
  <img src="docs/media/workstation.svg" width="820" alt="Open Nero workstation and camera rig schematic"/>
</p>

- **Measured hand-eye calibration (2026-12-17):** Real cameras stream 848×480 YUYV at 15 fps.
  - **Head:** x-crop `80..847` → **768×480**, horizontal FOV aligned to measured **64.9°** (narrowed from a nominal 90° model).
  - **Wrists:** x-crop `208..847` → **640×480**, rotated **180°** to reproduce the real inverted wrist camera mount.
  - **Documented visual pitch offsets** on top of calibration: head `−1°`, left wrist `−5.7°` (explicitly logged as visual refinements, not remeasured hand-eye parameters).
- **Cabinet geometry measured on the real fixture:** Handle centres are at 60 / 145 / 230 mm above the table. With measured 5 mm foot pads, the simulated asset's handle balls sit at **59.7 / 145.0 / 232.3 mm**.
- **Actuator & contact realism:** 240 Hz PhysX, solver contact parameters tuned and validated on physical grasp metrics; gripper width mapped to two finger joints with mimic coupling; object retention relies on real contact friction.

---

## Observation, action, and policy interface

| Item | Specification |
| --- | --- |
| Robot | Open Nero dual 7-DoF arms with parallel grippers |
| Control / physics rate | **15 Hz** policy steps over **240 Hz** PhysX (16 physics ticks per step, trace logged every 8 ticks) |
| `obs["state"]` | 16 floats: left 7 joints (rad), right 7 joints (rad), left gripper width (m), right gripper width (m) |
| `obs["images"]` | Returned **when `--render` is set**: `head` (768×480), `left_wrist` (640×480), `right_wrist` (640×480) uint8 RGB arrays |
| Other `obs` keys | `step` (policy steps elapsed), `time_s` |
| Action | 16 floats: next joint/gripper target. Default `--hold ramp` linearly ramps from previous target across the step |
| Episode end | Policy callable returns `None` (or `--max-steps` reached), then last action held for `--final-hold-seconds` (default **1.5 s**) before scoring |

**Closed-loop evaluation (`scripts/tidy_eval_env_v2.py`) gives policies only observations and instruction metadata** — no expert phase labels, no object ground-truth poses, and no task bookkeeping. Initial reset advances 8 physics ticks so the first observation matches frame 0 of the expert dataset convention.

Pass `--policy module:function` (plus `--policy-dir` for its search path). The entry function receives `info` (`instruction`, `state_names`, `rate_hz`, `image_sizes`, etc.) and returns `policy(obs) -> action_16d | None`. See [`examples/hold_policy.py`](examples/hold_policy.py):

```python
def make_policy(info):
    def policy(obs):
        return list(obs["state"])  # return a 16-dim target, or None to finish the episode
    return policy
```

---

## Scoring and independent auditing

### Closed-loop policy scoring — `scripts/score_tidy_run.py`

Runs automatically at the end of every `tidy_eval_env_v2.py` rollout and writes `OUTPUT_DIR/score.json` (plus the full trace `traj_tidy.json` and `result.json`). It inspects **only the recorded physical trace**, never controller phase labels.

For each object in `layout["objects"]`, its subgoal passes iff **all** applicable checks hold:

| Check | Threshold |
| --- | --- |
| Drawer placement position | Within `0.12 m` of cabinet centre in x and y, and within `[-0.005, 0.045] m` above the measured drawer floor |
| Drawer closed | Target drawer prismatic joint `< 0.015 m` |
| Mug on rack peg | Within `(0.02, 0.02, 0.015) m` of `(rack_x − 0.055, rack_y, TABLE_Z + 0.113)` and **tilt > 155°** (mouth-down) |
| Resting orientation | Upright `< 20°` tilt (or lying within `20°` of its symmetry axis for cylinder-axis assets) |
| Stability after release | Last 30 trace samples (~1 s): max translation `< 2 mm`, max rotation `< 2°` |
| Hands released | Max finger contact force in tail `< 0.05 N` |

Episode-level outputs:

- `success`: `true` iff **every** subgoal succeeds;
- `score`: subgoal completion fraction `done / total`;
- `collateral_damage`: `true` if any object ends outside tabletop bounds `x ∈ [−0.05, 0.85]`, `y ∈ [−0.65, 0.65]` (or off the table);
- Per-subgoal boolean check breakdown and measured deviations.

### Independent expert trajectory audit — `scripts/audit_prop_run.py`

Before an expert episode is used for demos or LeRobot capture, the auditor re-checks the dense recorded trace and hashes both files:

| Audit criterion | Threshold |
| --- | --- |
| Carry relative slip / rotation | `< 8 mm` / `< 12°` (verified demos typically ~0.01–0.06 mm slip) |
| Bilateral finger contact fraction | `> 0.95` (demo runs typically 1.00; finger force > 0.02 N on both fingers) |
| Post-release 1 s stability | `< 2 mm` and `< 2°` drift; hand contact `< 0.05 N` |
| Final target placement | Inside bin bounds / on peg mouth-down / inside closed target drawer |
| Bimanual handover (when present) | Giver carry meets the same slip/contact thresholds; set-down position within 2 cm of planned `handover.xy` |

> **Expert audit pass rate ≠ policy benchmark success rate.** Reference videos and demonstrations show expert trajectories passing the physical auditor. Compare policies by running closed-loop rollouts over the fixed `splits/` layout lists with identical `--rate`, `--hold`, and `--final-hold-seconds` settings, and report mean `success`, mean `score`, and `collateral_damage` rate.

---

## Quickstart

### 1. Environment setup

Tested on Ubuntu 24.04 with **Isaac Sim 6.2.0**, **Isaac Lab 3.0.0**, Python **3.12**, PyTorch **2.11 (cu130)**. Third-party frameworks are **not vendored** in this repository.

Additional Python/native dependencies: `cuRobo` (IK solver), `numpy`, `scipy`, `pinocchio` (`libpinocchio`), `coal` (`coal==3.0.3`, `libcoal==3.0.3`), `pyyaml`, `Pillow`, plus `ffmpeg` on `PATH`.

```bash
export OPENNERO_PYTHON=/path/to/venv-isaac6/bin/python
export SIM_GPU=0          # GPU for physics
export RENDER_GPU=0       # GPU for RTX video rendering (if separate from physics GPU)
```

All scene USD layers, robot USD (`dual_nero`), prop/fixture USDs, textures, and the robot URDF/meshes are included under `assets/` and `scenes/` with repo-relative references. The cuRobo planner rewrites `package://` mesh URIs to the bundled absolute mesh directory at runtime.

### 2. Generate a verified expert demo + video

```bash
# Single-object drawer placement on the default layout
bash scripts/run_expert.sh outputs/drawer_top \
    --scenario drawer --layer top --layout default

# Task 1: pure drawer pick-and-place layout
bash scripts/run_expert.sh outputs/task1_dpp_s70000 \
    --layout layouts/drawer_pick_place/dpp_s70000.json --tidy

# Task 2: drawer placement + mug rack
bash scripts/run_expert.sh outputs/task2_s2090 \
    --layout layouts/drawer_mug_rack/tidy2x_s2090_d1.json --tidy
```

`run_expert.sh` chains four steps: physical rollout (`--record`) → independent audit (`audit_prop_run.py`) → state-only replay export → RTX synchronized video rendering (`render_prop_demo.py`). Output directory contains `result.json`, `independent_verification.json`, `traj_*.json`, and `<name>_demo.mp4`.

### 3. Generate new layouts

```bash
# Task 1: pure drawer pick-and-place (cabinet only, no survey tasks)
$OPENNERO_PYTHON scripts/gen_drawer_pick_place.py --start-seed 73000 --count 50

# Task 2: cabinet + mug rack layouts (--drawer 1|2|3 sets number of drawer objects)
$OPENNERO_PYTHON scripts/gen_tidy_layout_v2.py --seeds 2100,2101,2102 --drawer 2
```

Layout generation validates non-overlap, drawer sweep clearance, layer fit, and reachability lookup grids (`layouts/*reach*.json` and `layouts/drawer_mug_rack/*grid*.json`).

### 4. Run a closed-loop policy rollout

```bash
# Policy module interface
bash scripts/run_eval.sh layouts/drawer_mug_rack/tidy2x_s2090_d1.json 0 outputs/eval_s2090 \
    --policy my_policy:make_policy --policy-dir /path/to/policies --render --max-steps 6000

# Replay a recorded trace inside the closed-loop harness (verifies env timing/scoring)
bash scripts/run_eval.sh layouts/drawer_mug_rack/tidy2x_s2090_d1.json 0 outputs/replay_s2090 \
    --policy replay:/path/to/traj_tidy.json --max-steps 6000
```

Because `obs["images"]` is only rendered when `--render` is enabled, vision-based policies must pass `--render`. Set `--max-steps` to enforce a fixed episode budget across methods.

---

## LeRobot dataset export

Large datasets and raw recordings are **not stored in Git**. The export pipeline produces **LeRobot v3.0** datasets (`robot_type = opennero_dual7_absolute_position`, 15 fps):

- `observation.images.head` `[3, 480, 768]`, `observation.images.left_wrist` and `observation.images.right_wrist` `[3, 480, 640]`;
- `observation.state` and `action` (16-dim joint positions + gripper widths), timestamp/frame/episode indices;
- Metadata flags explicitly identify simulation origin (`action_recorded_mask = 0`, no fake CAN timestamps).

`capture_tidy_dataset_v2.py` only accepts trajectories that passed the independent auditor (`independent_verification.json` required) and applies the layout's `visual` lighting/material block to the renderer only (physics attributes and cameras untouched):

```bash
$OPENNERO_PYTHON scripts/capture_tidy_dataset_v2.py \
    --states /path/to/render_states.json --result /path/to/result.json --trace /path/to/traj_tidy.json \
    --output-dir /path/to/capture_out \
    --camera-scene scenes/opennero_capture_measured_20261217_candidate.usda \
    --capture-profile config/camera_capture_profiles_measured_20261217.json --fps 15

$OPENNERO_PYTHON scripts/export_sim_lerobot.py --capture /path/to/capture_out --output /path/to/lerobot_dataset
```

`export_sim_lerobot.py` uses a bundled `dataset_alignment.py` and imports `lerobot` from your environment; set `OPENNERO_PLATFORM_ROOT` only if `lerobot` lives in a non-standard external package root.

---

## Repository structure

```text
assets/
  props_usd/                  Tabletop props, 3-drawer cabinet, trash bin, wooden mug rack (USD + payloads)
  textures/                   Seeded tabletop wood/material textures
  converted-isaac6-standalone/  Self-contained Open Nero dual-arm USD + geometry payload
  robot_description/          Source URDF and collision/visual meshes for cuRobo & FK
config/                       Measured camera capture profiles and kinematic offset config
docs/media/                   Showcase highlight GIFs and workstation schematic SVG
examples/hold_policy.py       Minimal policy factory template
layouts/
  default.json                Single-object-per-fixture layout for --scenario runs
  drawer_pick_place/          Task 1 layouts (official generated splits + showcase/ exact JSONs)
  drawer_mug_rack/            Task 2 tidy2x layouts + generator reach grids
scenes/                       Layered USD scene files (all internal @...@ refs relative to repo)
scripts/
  curobo_tasks2.py            Physics expert task runner, trajectory & replay exporter
  audit_prop_run.py           Independent trace auditor
  tidy_eval_env_v2.py         Closed-loop policy environment (15 Hz)
  score_tidy_run.py           State-only scorer (called inside eval env + standalone CLI)
  gen_drawer_pick_place.py    Task 1 layout generator
  gen_tidy_layout_v2.py       Task 2 layout generator (+ shared gen_tidy_layout.py and reach grids)
  capture_tidy_dataset_v2.py  Multi-camera dataset capture from verified episodes
  export_sim_lerobot.py       LeRobot v3.0 exporter
  run_expert.sh / run_eval.sh Clean repo-relative entrypoint wrappers
splits/                       Official train/val/test seed layout manifests
```

## License and acknowledgments

Released under the **MIT License** (see [LICENSE](LICENSE)). Isaac Sim, Isaac Lab, cuRobo, pinocchio, coal, and LeRobot remain under their respective upstream licenses and are not redistributed as source here.
