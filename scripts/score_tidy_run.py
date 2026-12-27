"""Score a tidy run from its recorded states alone.

The run's own trace is enough to judge it: object poses, drawer joints and finger forces,
read at the end of the episode. Nothing here looks at the expert's phase labels or its
per-task bookkeeping, so the same scorer judges an expert run and a policy run.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from layout_cfg import ASSETS, PEG_DX, TABLE_Z, fixture_xy, handle_z  # noqa: E402

CLOSED_PULL = 0.015          # a drawer this far out still counts as shut
CABINET_HALF = 0.12          # the object has to sit this close to the cabinet centre, in x and y
FLOOR_BELOW_HANDLE = 0.030   # drawer floor below its handle centre
FLOOR_BAND = (-0.005, 0.045)  # where an object of this dataset rests above that floor
PEG_Z = TABLE_Z + 0.113
PEG_TOL = (0.02, 0.02, 0.015)
PEG_TILT_DEG = 155.0
STABLE_SAMPLES = 30          # one second of the 30 Hz trace
STABLE_TOL = (0.002, 2.0)    # metres, degrees
RELEASED_N = 0.05
TABLE_XY = ((-0.05, 0.85), (-0.65, 0.65))
DRAWER_INDEX = {"bottom": 0, "mid": 1, "top": 2}


def tilt_deg(q):
    """Angle between the object's own z axis and the world vertical."""
    qx, qy = float(q[0]), float(q[1])
    return math.degrees(math.acos(max(-1.0, min(1.0, 1 - 2 * (qx * qx + qy * qy)))))


def axis_tilt_deg(q, axis):
    """Angle between the asset's symmetry axis and the world vertical."""
    x, y, z, w = (float(v) for v in q)
    m = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    col = {"x": 0, "y": 1, "z": 2}[axis]
    return float(np.degrees(np.arccos(np.clip(m[2, col], -1.0, 1.0))))


def drift_deg(q0, q1):
    dot = abs(sum(float(a) * float(b) for a, b in zip(q0, q1)))
    return math.degrees(2 * math.acos(min(1.0, dot)))


def score(layout, trace):
    storage = layout["storage"]
    cab = fixture_xy(layout, "cabinet")
    rack = fixture_xy(layout, "rack") if "rack" in layout["storage"] else None
    tail = trace[-STABLE_SAMPLES:]
    final = trace[-1]
    contact = max(max(r["grasp"][side]["forces"]) for r in tail for side in ("left", "right"))
    released = contact < RELEASED_N
    tasks = []
    for obj in layout["objects"]:
        asset = ASSETS[obj["asset"]]
        key = asset["prop"].lower()
        poses = [r["objects"][key] for r in tail]
        end = poses[-1]
        move = max(float(np.linalg.norm(np.subtract(poses[0][:3], p[:3]))) for p in poses)
        turn = max(drift_deg(poses[0][3:7], p[3:7]) for p in poses)
        stable = len(tail) == STABLE_SAMPLES and move < STABLE_TOL[0] and turn < STABLE_TOL[1]
        axis = asset.get("axis", "z")
        resting = (abs(axis_tilt_deg(end[3:7], axis) - 90) < 20 if axis != "z"
                   else tilt_deg(end[3:7]) < 20)
        if obj["target"] == "cabinet":
            layer = obj["layer"]
            floor = TABLE_Z + handle_z(storage, layer) - FLOOR_BELOW_HANDLE
            inside = (abs(end[0] - cab[0]) < CABINET_HALF and abs(end[1] - cab[1]) < CABINET_HALF
                      and FLOOR_BAND[0] < end[2] - floor < FLOOR_BAND[1])
            closed = final["cab"][DRAWER_INDEX[layer]] < CLOSED_PULL
            checks = {"inside_drawer": inside, "drawer_closed": closed, "resting": resting}
        else:
            peg = (rack[0] - PEG_DX, rack[1])
            on_peg = (abs(end[0] - peg[0]) < PEG_TOL[0] and abs(end[1] - peg[1]) < PEG_TOL[1]
                      and abs(end[2] - PEG_Z) < PEG_TOL[2] and tilt_deg(end[3:7]) > PEG_TILT_DEG)
            checks = {"on_peg": on_peg, "mouth_down": tilt_deg(end[3:7]) > PEG_TILT_DEG}
        checks.update({"stable_one_second": stable, "hands_released": released})
        tasks.append({"object": asset["prop"], "asset": obj["asset"], "target": obj["target"],
                      "layer": obj.get("layer"), "success": all(checks.values()), "checks": checks,
                      "final": [round(float(v), 4) for v in end[:3]],
                      "max_translation_m": round(move, 6), "max_rotation_deg": round(turn, 4),
                      "max_hand_contact_N": round(float(contact), 4)})
    on_table = {key: (TABLE_XY[0][0] < pose[0] < TABLE_XY[0][1] and TABLE_XY[1][0] < pose[1] < TABLE_XY[1][1]
                     and pose[2] > TABLE_Z - 0.02)
                for key, pose in final["objects"].items()}
    done = sum(t["success"] for t in tasks)
    return {"success": done == len(tasks), "score": done / len(tasks) if tasks else 0.0,
            "tasks": tasks, "objects_on_table": on_table,
            "collateral_damage": not all(on_table.values())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("layout")
    parser.add_argument("trace")
    parser.add_argument("--output")
    args = parser.parse_args()
    result = score(json.loads(Path(args.layout).read_text()), json.loads(Path(args.trace).read_text()))
    if args.output:
        Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n")
    print("SCORE", result["score"], "success", result["success"],
          "tasks", [(t["object"], t["success"]) for t in result["tasks"]],
          "collateral", result["collateral_damage"])
