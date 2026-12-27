<div align="center">

<h1>OpenNero Bench</h1>
<h3>A Real-to-Sim Bimanual Manipulation Benchmark on AgileX Open Nero</h3>

</div>

<p align="center">
  <img src="docs/media/opennero_front.png" width="400" alt="AgileX Open Nero dual-arm robot, front view"/>
</p>
<p align="center"><i>The AgileX Open Nero dual-arm platform (front view).</i></p>

## Overview

OpenNero Bench is a tabletop bimanual manipulation benchmark for **AgileX Open Nero**, designed around distinct **capability dimensions** rather than object or layout reskins. Two complementary tasks probe how well a policy understands object semantics and remembers partially observable scenes, and how reliably it executes complex multi-step manipulation over long horizons.

## Highlights

- **Built for AgileX Open Nero** — tasks and workspace are designed around the dual-arm platform, its bimanual reach and its head/wrist camera perception.
- **Distinct capability dimensions** — semantic comprehension, reasoning and memory in Drawer Pick-and-Place; long-horizon execution, precision and coordination in Drawer + Mug Hanging.
- **Challenging by design** — hidden drawer contents create partial observability; mouth-down peg hanging, changing left/right layouts and bimanual handovers stress long-horizon execution.
- **Seeded task variation** — layouts vary object poses, fixture positions, lighting and tabletop materials while keeping official train/val/test splits disjoint.
- **Closed-loop, outcome-based evaluation** — policies interact with the environment from observations and are scored from physical outcomes, not scripted stage labels.

## Tasks

### Drawer Pick-and-Place

*Comprehension · Reasoning · Memory*

Each drawer of a three-drawer cabinet contains an **exemplar object** representing a category, and tabletop objects must be sorted into drawers by category. The task instruction is stated at a general level and never reveals which category belongs to which drawer.

Because a drawer's contents are hidden again once it closes, a policy cannot solve the task by inspecting a single frame. It must open and inspect drawers, remember the category-to-drawer correspondence across the episode, understand category similarity beyond identical instances, and reason about which tabletop objects belong in each drawer — or open, inspect and close a drawer without placing anything when no matching object is present. Unrelated distractors must remain undisturbed.

> *Tidy the table: open the drawers from the top down, see what is already in each, put in the objects of the same kind and close it again; stop once nothing is left on the table.*

### Drawer + Mug Hanging

*Long-Horizon Execution · Precision · Bimanual Coordination*

An extended manipulation sequence that combines drawer placements with **hanging an inverted mug on a narrow rack peg**. Here the goal subgoals are stated in the instruction; the challenge is carrying out the full sequence cleanly and in the right order.

The policy must grasp and invert a mug with a wrist roll, align and seat it mouth-down on its peg without losing it, and place additional objects into specified drawers under changing fixture layouts. Variants include left/right fixture swaps and bimanual handovers when a target lies outside one arm's comfortable workspace. Sustained accuracy and multi-skill composition matter more than any single pick.

## Simulation Showcase

Representative verified rollouts shown through the robot's head (top) and left/right wrist (bottom) cameras. Clips are highlight montages; layout links point to the exact scene configurations.

<table>
  <tr>
    <td width="50%" align="center"><img src="docs/media/task1_s6019.gif" width="100%" alt="Drawer Pick-and-Place"/></td>
    <td width="50%" align="center"><img src="docs/media/task2_s2090.gif" width="100%" alt="Drawer and Mug Hanging"/></td>
  </tr>
  <tr valign="top">
    <td><b>Drawer Pick-and-Place</b> · inspecting drawer exemplars and sorting tabletop objects (<a href="layouts/drawer_pick_place/showcase/tidy6x_s6019.json">layout</a>)</td>
    <td><b>Drawer + Mug Hanging</b> · wrist-roll mug hanging plus drawer placement (<a href="layouts/drawer_mug_rack/showcase/tidy2x_s2090_d1.json">layout</a>)</td>
  </tr>
</table>

<details>
<summary>More rollouts with varied lighting, layouts, and bimanual handover</summary>

| Drawer Pick-and-Place (handover) | Drawer Pick-and-Place (handover) |
| --- | --- |
| ![s6030](docs/media/task1_s6030.gif) | ![s6337](docs/media/task1_s6337.gif) |
| [`tidy6x_s6030.json`](layouts/drawer_pick_place/showcase/tidy6x_s6030.json) | [`tidy6x_s6337.json`](layouts/drawer_pick_place/showcase/tidy6x_s6337.json) |

| Drawer + Mug Hanging (4 subgoals) | Drawer + Mug Hanging (mirrored layout) |
| --- | --- |
| ![s2014](docs/media/task2_s2014.gif) | ![s2081](docs/media/task2_s2081.gif) |
| [`tidy2x_s2014_d3.json`](layouts/drawer_mug_rack/showcase/tidy2x_s2014_d3.json) | [`tidy2x_s2081_d2.json`](layouts/drawer_mug_rack/showcase/tidy2x_s2081_d2.json) |

</details>

## Evaluation and Usage

- **Evaluation protocol, observation/action specifications, scoring criteria and calibration notes:** see [Evaluation Protocol](docs/evaluation_protocol.md).
- **Official layout splits:** [`splits/benchmark_v0.json`](splits/benchmark_v0.json) (`train` / `val` / `test` with disjoint seeds, plus showcase layouts).
- **Policy interface example:** [`examples/hold_policy.py`](examples/hold_policy.py).

```bash
export OPENNERO_PYTHON=/path/to/isaaclab_env/bin/python

# Generate and independently verify an expert rollout, then render a replay video
bash scripts/run_expert.sh outputs/demo \
    --layout layouts/drawer_mug_rack/showcase/tidy2x_s2090_d1.json --tidy

# Evaluate a policy module in closed loop (set EVAL_ENV for the task being run)
EVAL_ENV=tidy_eval_env_v2.py bash scripts/run_eval.sh \
    layouts/drawer_mug_rack/showcase/tidy2x_s2090_d1.json 0 outputs/eval \
    --policy my_policy:make_policy --policy-dir /path/to/policies --render
```

## Hardware

- **Robot:** AgileX Open Nero dual-arm workstation — two 7-DoF arms with parallel grippers and a central head-camera mount.
- **Cameras:** Three Intel RealSense D435 RGB cameras (one head camera, two wrist cameras).
- **Fixtures:** Three-drawer desktop cabinet, wooden mug rack, and tabletop props modelled after real objects.

## Acknowledgements

OpenNero Bench builds on [Isaac Sim](https://developer.nvidia.com/isaac/sim), [Isaac Lab](https://github.com/isaac-sim/IsaacLab), [cuRobo](https://github.com/NVlabs/curobo) and [LeRobot](https://github.com/huggingface/lerobot), and follows benchmark presentation conventions from [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin) and [RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo).

## License

MIT (see [LICENSE](LICENSE)). Third-party frameworks remain under their respective upstream licenses.
