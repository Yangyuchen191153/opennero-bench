"""Generate pure Drawer Pick-and-Place layouts (cabinet only, no mug rack, no survey tasks).

Each object targets one specified drawer layer and is placed into it. All drawers start
empty of loose props so final placement is unambiguous. Spatial positions, drawer-layer
assignment, cabinet pose and the visual block (light intensities, key-light direction and
colour, tabletop material) are derived deterministically from the seed.
"""
import argparse
import json
import random
from pathlib import Path

from layout_cfg import ASSETS, load_layout
from gen_tidy_layout_v2 import visual_block

ALL_LAYERS = ("top", "mid", "bottom")
POOL = sorted(
    asset for asset, spec in ASSETS.items()
    if not asset.startswith(("mug_", "cap_"))
    and all(layer in spec.get("drawer_layers", ()) for layer in ALL_LAYERS)
)
LAYOUT_DIR = Path(__file__).resolve().parents[1] / "layouts" / "drawer_pick_place"


def sample_layout(seed, handover_chance=0.0):
    rng = random.Random(f"{seed}/drawer-pick-place")
    cab_y = rng.choice((-1.0, 1.0)) * round(rng.uniform(0.10, 0.20), 3)
    storage = {"cabinet": {"xy": [round(rng.uniform(0.58, 0.64), 3), cab_y], "yaw_deg": 180.0, "feet_m": 0.005}}
    n_objects = rng.choice((2, 3))
    layers = rng.sample(list(ALL_LAYERS), n_objects)
    assets = rng.sample(POOL, n_objects)

    for _ in range(500):
        spots = []
        for _obj in range(n_objects):
            for _try in range(100):
                x = round(rng.uniform(0.22, 0.32), 3)
                y = round(rng.uniform(-0.32, 0.32), 3)
                if all((x - px) ** 2 + (y - py) ** 2 >= 0.08 ** 2 for px, py in spots):
                    spots.append((x, y))
                    break
            else:
                break
        if len(spots) != n_objects:
            continue
        objects = []
        for asset, layer, (x, y) in zip(assets, layers, spots):
            entry = {
                "asset": asset,
                "xy": [x, y],
                "yaw_deg": round(rng.uniform(-75.0, 75.0), 1),
                "target": "cabinet",
                "layer": layer,
            }
            if handover_chance > 0 and rng.random() < handover_chance:
                hy = round(rng.uniform(-0.03, 0.03), 3)
                entry["handover"] = {"xy": [0.24, hy], "heading": 0.0}
            objects.append(entry)
        layout = {
            "name": f"dpp_s{seed}",
            "storage": storage,
            "objects": objects,
            "distractors": [],
            "drawer_contents": [],
            "visual": visual_block(seed),
        }
        try:
            return load_layout(layout)
        except ValueError:
            continue
    raise RuntimeError(f"seed {seed}: no valid drawer-pick layout found in 500 tries")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start-seed", type=int, default=70000)
    parser.add_argument("--count", type=int, default=60)
    parser.add_argument("--handover-chance", type=float, default=0.0)
    parser.add_argument("--out-dir", type=Path, default=LAYOUT_DIR)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    seed = args.start_seed
    while written < args.count:
        layout = sample_layout(seed, args.handover_chance)
        out = args.out_dir / f'{layout["name"]}.json'
        out.write_text(json.dumps(layout, ensure_ascii=False, indent=1) + "\n")
        written += 1
        seed += 1
    print(f"WROTE {written} layouts in {args.out_dir} (seeds {args.start_seed}..{seed - 1})")


if __name__ == "__main__":
    main()
