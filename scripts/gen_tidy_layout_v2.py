"""Sample a v2 tidy layout: fixtures on the probed reach grid, handovers and a visual block.

A v2 layout is the v1 layout plus three things. The cabinet and the cup rack are sampled
from the cells that ``layouts_v2/usable_cells_v2.json`` found both reachable and visible in
the head camera, on either side of the centre line; the drawer objects come from the pool of
the three v1 props and the four of the second batch and only ever go into a layer the arm
can reach where the cabinet was put; and the layout carries a ``visual`` block that seeds the
look of the episode without touching physics.

Everything else is the v1 generator: ``gen_tidy_layout.try_sample`` places the objects,
``handover_spot`` finds the spots in the central band, ``load_layout`` lints the result and
``dump`` writes it. The v1 module is imported and configured at run time (FIXED, the v2
fixture grid, the drawer pool, the pick grid, ``fixed_storage``, ``cabinet_options`` and
``handover_spot``), never edited.

One thing the probed data does not cover came out of validating v2 layouts with the expert
pipeline and the independent audit, and is built into the sampling here: a mug never changes
hands. The top drawer's handle is above the head camera at every probed position, so it is
never the layer that makes a position usable, but it can still take an object: the position
needs one visible layer to localise the cabinet, the wrist cameras cover the rest. A cabinet
on the left takes the mid drawer as well; its transfer crosses in front of the handle balls
of the drawers closed above it. See ``cabinet_layers``, ``cabinet_options`` and
``handover_spot``.

    python scripts/gen_tidy_layout_v2.py --seed 7 --drawer 2
"""
import argparse
import contextlib
import functools
import json
import math
import random
from pathlib import Path

import gen_tidy_layout as gen
from layout_cfg import (ASSETS, CAB_FEET, CABINET_HALF_WIDTH, HANDLE_TIP_DX, MUGS, OBJECT_RADIUS,
                        PULL_NOMINAL, load_layout)

PROJECT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT / 'layouts' / 'drawer_mug_rack'
FIXTURE_GRID_V2 = PROJECT / 'assets' / 'grids' / 'fixture_grid_v2.json'
USABLE_CELLS_V2 = PROJECT / 'assets' / 'grids' / 'usable_cells_v2.json'
PICK_GRID_V2 = gen.PICK_GRID_V2
NAME_PREFIX = 'tidy2x'

LAYERS = ("top", "mid", "bottom")
# The v2 drawer pool: the three v1 props and the four of the second batch. The pick grid
# that covers the second batch is read with them, as --new-props does in v1.
POOL = tuple(gen.DRAWER_ASSETS) + tuple(gen.NEW_PROPS)
SWAP_CHANCE = 0.5        # the cabinet stands on the right (v1) or on the left
INTERIOR_CHANCE = 0.8    # how often a fixture is taken from the inside of the usable set
HANDOVER_CHANCE = 0.5    # per target, as in v1: about half the objects change hands
FIXTURE_GAP = 0.02       # the two fixtures never stand closer than this
ATTEMPTS = 40            # placement retries per seed, as in v1's sample()
# The v1 lint keeps an object out from under its own open drawer: inside |y - cy| <
# CABINET_HALF_WIDTH + OBJECT_RADIUS (0.17) it has to stand at x <= cx - HANDLE_TIP_DX -
# PULL_NOMINAL - OBJECT_RADIUS. The v2 probe only covers offsets up to 0.16 from the
# cabinet, so every probed offset is inside that band, and a cabinet that stands further in
# than the spawn strip reaches has no probed offset it can take an object at. No waypoint of
# the drawer flow reads the object's y (only `place_shift` reads the object at all, and only
# its x), so such a cabinet offers the two outward offsets that v1's own free grid probes;
# the pick itself stays covered by the pick grid and by pick_clear.
OUTWARD_OFFSETS = (0.20, 0.24)
SPAWN_FOOTPRINT = (0.034, 0.021, 0.032)   # the largest drawer prop, for the camera check
PROBE_ARM_Y = 0.03       # the object's |y| bounds probe_fixture_reach.py samples within
PROBE_MAX_Y = 0.55
STORAGE_ATTEMPTS = 8     # fixture candidates a seed may go through before it gives up
_V1_CABINET_OPTIONS = gen.cabinet_options
_V1_HANDOVER_SPOT = gen.handover_spot
# The visual block: the nominal key light pose and how far the seed may turn it.
KEY_ROTATE = (-35.0, -25.0, 20.0)
KEY_ROTATE_SPREAD = (12.0, 12.0, 15.0)
VISUAL_RANGES = {"scene_dome_intensity": (700.0, 1100.0), "demo_dome_intensity": (100.0, 220.0),
                 "demo_key_intensity": (500.0, 950.0), "table_roughness": (0.3, 0.9)}
VISUAL_KEYS = {"seed", "lighting", "materials"}
LIGHTING_KEYS = {"scene_dome_intensity", "demo_dome_intensity", "demo_key_intensity",
                 "demo_key_rotate_xyz_deg", "demo_key_color"}
MATERIAL_KEYS = {"table_color", "table_roughness"}
OPTIONAL_MATERIAL_KEYS = {"table_texture", "table_tile"}
TEXTURE_CHANCE = 0.5      # share of layouts whose table carries a scanned wood texture


def _round3(value):
    return round(float(value), 3)


# --------------------------------------------------------------------------------------
# the fixture cells
# --------------------------------------------------------------------------------------
@functools.lru_cache(maxsize=None)
def candidates(kind):
    """[{side, x, abs_y, usable_layers, interior}] of the usable cells of one fixture.

    A cell is usable when the probe reached the flow from it and the head camera sees it
    (per drawer layer for the cabinet). A usable cell is interior when every neighbour the
    probe covered is usable too and the probe reached one cell further on every side:
    reachability was seen to flip within 2 cm, so the outside ring of the usable set is
    kept for the layouts that ask for it. A cabinet cell is only a candidate when an object
    can stand in front of it at all (see cabinet_options).
    """
    rows = json.loads(USABLE_CELLS_V2.read_text())[kind]
    grid = json.loads(FIXTURE_GRID_V2.read_text())[kind]
    xs, ys = sorted(grid["x"]), sorted(grid["y"])
    step_x = min(b - a for a, b in zip(xs, xs[1:]))
    step_y = min(b - a for a, b in zip(ys, ys[1:]))
    usable = {(r["side"], r["x"], r["abs_y"]) for r in rows
              if (r["usable_layers"] if kind == "cabinet" else r["usable"])
              and r["x"] in xs and r["abs_y"] in ys}
    out = []
    for side, x, y in sorted(usable):
        cell = next(r for r in rows if (r["side"], r["x"], r["abs_y"]) == (side, x, y))
        if kind == "cabinet" and not _spawnable(x, y):
            continue
        inside = True
        for nx, ny in ((_round3(x - step_x), y), (_round3(x + step_x), y),
                       (x, _round3(y - step_y)), (x, _round3(y + step_y))):
            if nx not in xs or ny not in ys or (side, nx, ny) not in usable:
                inside = False
                break
        out.append({"side": side, "x": x, "abs_y": y, "interior": inside,
                    "usable_layers": tuple(cell.get("usable_layers", ())),
                    "reach_layers": tuple(layer for layer in LAYERS
                                          if cell.get("layers", {}).get(layer, {}).get("reach"))})
    return out


def _pick(rng, cells, interior_chance):
    """One cell: from the inside of the usable set when the seed asks for it."""
    inside = [c for c in cells if c["interior"]]
    if inside and rng.random() < interior_chance:
        return rng.choice(inside)
    return rng.choice(cells)


def fixtures_clear(storage):
    """True when the cabinet body and the cup rack's base plate do not touch."""
    cx, cy = storage["cabinet"]["xy"]
    rx, ry = storage["rack"]["xy"]
    cabinet = (cx - gen.FACE_DX, cx + 0.11, cy - CABINET_HALF_WIDTH, cy + CABINET_HALF_WIDTH)
    rack = (rx - gen.RACK_HALF[0], rx + gen.RACK_HALF[0], ry - gen.RACK_HALF[1], ry + gen.RACK_HALF[1])
    return not (cabinet[0] - FIXTURE_GAP < rack[1] and rack[0] - FIXTURE_GAP < cabinet[1]
                and cabinet[2] - FIXTURE_GAP < rack[3] and rack[2] - FIXTURE_GAP < cabinet[3])


def sample_storage(seed, swap=None, interior_chance=INTERIOR_CHANCE, attempt=0):
    """The cabinet and the cup rack of a seed, on opposite sides of the centre line.

    Returns (storage, cabinet cell, rack cell). `swap` forces the side: True puts the
    cabinet on the left, False on the right, None lets the seed decide. `attempt` numbers
    the fixture candidates of a seed: the first one that packs is the one the layout uses.
    """
    rng = random.Random(f'{seed}/storage' if attempt == 0 else f'{seed}/storage/{attempt}')
    swapped = rng.random() < SWAP_CHANCE if swap is None else bool(swap)
    cabinet_side, rack_side = (1, -1) if swapped else (-1, 1)
    cabinet = _pick(rng, [c for c in candidates("cabinet") if c["side"] == cabinet_side],
                    interior_chance)
    for _ in range(60):
        rack = _pick(rng, [c for c in candidates("rack") if c["side"] == rack_side], interior_chance)
        storage = {"cabinet": {"xy": [cabinet["x"], _round3(cabinet["side"] * cabinet["abs_y"])],
                               "yaw_deg": 180.0, "feet_m": CAB_FEET},
                   "rack": {"xy": [rack["x"], _round3(rack["side"] * rack["abs_y"])], "yaw_deg": 0.0}}
        if fixtures_clear(storage):
            return storage, cabinet, rack
    raise RuntimeError(f'seed {seed}: no rack position clear of the cabinet')


# --------------------------------------------------------------------------------------
# the drawer objects
# --------------------------------------------------------------------------------------
def _spawn_visible(y):
    """True when an object standing at `y` anywhere in the spawn strip is inside the camera."""
    hx, hy, top = SPAWN_FOOTPRINT
    return all(gen.inside_view(*gen.camera, (x, y, hx, hy, top)) for x in (gen.REGION[0], gen.REGION[1]))


@functools.lru_cache(maxsize=None)
def _outward_offsets(cy):
    """The outward offsets a cabinet at |y| = `cy` can take an object at."""
    return tuple(off for off in OUTWARD_OFFSETS
                 if PROBE_ARM_Y <= abs(cy) + off <= PROBE_MAX_Y
                 and _spawn_visible(math.copysign(abs(cy) + off, cy)))


def _spawnable(cx, abs_y):
    """True when an object can stand in front of a cabinet at (cx, abs_y) at all.

    Either the spawn strip reaches in front of the open drawer, or the cabinet stands
    close enough to the centre line for an outward offset the camera can see.
    """
    if cx - HANDLE_TIP_DX - PULL_NOMINAL - OBJECT_RADIUS >= gen.REGION[0]:
        return True
    return bool(_outward_offsets(-abs_y))


def handover_spot(rng, obj, storage, placed):
    """The v1 handover spot, minus the mug handovers that turn the mug.

    The mug hangs on the peg by its handle, so it has to reach the receiver's grasp the way
    the giver set it down. The probed band offers four spots per direction and every one of
    them needs a 45 degree turn (the two arms only work at the nominal heading on their own
    side of the centre line), and a turned mug never seats: v1 rejects the spot it ran and
    found that out on, and the same turn at the same spot on the other side of the centre
    line failed the audit here as well. A mug therefore only changes hands where the giver
    can put it down at the heading the receiver picks it up at, which today is nowhere.
    """
    spot = _V1_HANDOVER_SPOT(rng, obj, storage, placed)
    if spot is None or obj["asset"] not in MUGS:
        return spot
    entry = spot[1]
    heading = entry.get("heading", 0.0)
    pick = (entry.get("yaws") or [0.0])[0]
    return spot if abs(heading - pick) < 1.0 else None


def cabinet_layers(cabinet_cell, storage):
    """The drawer layers a cabinet position can take an object in.

    The layers the arm can reach from this position. An object is transferred into a drawer
    from the cabinet's outer side and set down beside the handle; on a cabinet that stands on
    the left the mid drawer's transfer crosses further out, in front of the handle balls of
    the drawers closed above it, which the collector does (LEFT_TRANSFER).

    A layer does not have to be visible in the head camera: the position itself was chosen
    among the cells where at least one layer is fully visible, which is what localises the
    cabinet, and the wrist cameras cover the drawers the head camera cannot see (the top
    drawer's handle is above the head camera's frame at every probed position).
    """
    return [layer for layer in LAYERS if layer in cabinet_cell["reach_layers"]]


def cabinet_options(storage):
    """[(layer, offset)] the sampled cabinet can take an object at.

    The probed offsets of the cell when the spawn strip reaches in front of the open drawer,
    and the outward offsets the head camera can see (see OUTWARD_OFFSETS) whether it does
    or not. Either way the layer has to be one the grid found reachable at this position.
    """
    cx, cy = storage["cabinet"]["xy"]
    limit = cx - HANDLE_TIP_DX - PULL_NOMINAL - OBJECT_RADIUS
    probed = _V1_CABINET_OPTIONS(storage)
    outward = [(layer, off) for layer in sorted({layer for layer, _ in probed})
               for off in _outward_offsets(cy)]
    return list(probed) + outward if limit >= gen.REGION[0] else outward


def drawer_pairs(seed, n_drawer, layers, pool=POOL):
    """[(asset, layer)]: a drawer count that fits the usable layers, one object per drawer."""
    rng = random.Random(f'{seed}/drawers')
    available = [layer for layer in LAYERS if layer in layers]
    chosen = rng.sample(available, min(n_drawer, len(available)))
    used, pairs = [], []
    for layer in chosen:
        options = [a for a in pool if layer in ASSETS[a]["drawer_layers"] and a not in used]
        if not options:
            raise RuntimeError(f'no asset of {pool} fits the {layer} drawer')
        asset = rng.choice(options)
        used.append(asset)
        pairs.append((asset, layer))
    return pairs


# --------------------------------------------------------------------------------------
# the visual block
# --------------------------------------------------------------------------------------
def visual_block(seed):
    """The look of the episode, from the seed. Nothing here reaches the solver."""
    rng = random.Random(f'{seed}/visual')
    if rng.random() < 0.5:      # warm
        key_color = [rng.uniform(0.95, 1.0), rng.uniform(0.90, 0.97), rng.uniform(0.85, 0.92)]
    else:                       # cool
        key_color = [rng.uniform(0.85, 0.92), rng.uniform(0.92, 0.98), rng.uniform(0.95, 1.0)]
    base = rng.uniform(0.6, 0.95)
    table = [min(0.95, max(0.6, base + rng.uniform(-0.049, 0.049))) for _ in range(3)]
    lighting = {name: _round3(rng.uniform(*VISUAL_RANGES[name]))
                for name in ("scene_dome_intensity", "demo_dome_intensity", "demo_key_intensity")}
    lighting["demo_key_rotate_xyz_deg"] = [
        _round3(nominal + rng.uniform(-spread, spread))
        for nominal, spread in zip(KEY_ROTATE, KEY_ROTATE_SPREAD)]
    lighting["demo_key_color"] = [_round3(c) for c in key_color]
    materials = {"table_color": [_round3(c) for c in table],
                 "table_roughness": _round3(rng.uniform(*VISUAL_RANGES["table_roughness"]))}
    if rng.random() < TEXTURE_CHANCE:
        from table_textures import available
        names = available()
        if names:
            materials["table_texture"] = rng.choice(names)
            materials["table_tile"] = _round3(rng.uniform(0.6, 1.0))
    return {"seed": int(seed), "lighting": lighting, "materials": materials}


def check_visual(visual, seed=None):
    """Raise ValueError unless `visual` is the schema the renderer reads and stays in range."""
    if set(visual) != VISUAL_KEYS:
        raise ValueError(f'visual keys {sorted(visual)} != {sorted(VISUAL_KEYS)}')
    if not isinstance(visual["seed"], int):
        raise ValueError(f'visual seed {visual["seed"]!r} is not an int')
    if seed is not None and visual["seed"] != seed:
        raise ValueError(f'visual seed {visual["seed"]} != layout seed {seed}')
    lighting, materials = visual["lighting"], visual["materials"]
    if set(lighting) != LIGHTING_KEYS or not (MATERIAL_KEYS <= set(materials)
                                              <= MATERIAL_KEYS | OPTIONAL_MATERIAL_KEYS):
        raise ValueError('visual lighting/materials keys do not match the schema')
    if "table_tile" in materials and not 0.3 <= materials["table_tile"] <= 2.0:
        raise ValueError(f'table_tile {materials["table_tile"]} outside 0.3..2.0')
    for name, (lo, hi) in VISUAL_RANGES.items():
        value = lighting[name] if name in lighting else materials[name]
        if not lo <= value <= hi:
            raise ValueError(f'{name} {value} outside {lo}..{hi}')
    rotate = lighting["demo_key_rotate_xyz_deg"]
    if len(rotate) != 3 or any(abs(v - n) > s + 1e-6
                               for v, n, s in zip(rotate, KEY_ROTATE, KEY_ROTATE_SPREAD)):
        raise ValueError(f'demo_key_rotate_xyz_deg {rotate} is outside the nominal pose')
    for channel in lighting["demo_key_color"]:
        if not 0.85 <= channel <= 1.0:
            raise ValueError(f'demo_key_color {lighting["demo_key_color"]} outside 0.85..1.0')
    color = materials["table_color"]
    if len(color) != 3 or any(not 0.6 <= c <= 0.95 for c in color) or max(color) - min(color) > 0.1 + 1e-9:
        raise ValueError(f'table_color {color} is not a light desaturated colour')
    return visual


# --------------------------------------------------------------------------------------
# sampling
# --------------------------------------------------------------------------------------
@contextlib.contextmanager
def v2_mode(storage, pool=POOL, pick_grid=None):
    """Run the v1 generator as the v2 one: fixed fixtures, v2 grid, v2 drawer pool."""
    saved = (gen.FIXED, gen.FIXTURE_GRID, gen.DRAWER_ASSETS, gen.PICK_GRID, gen.PAIR_BY_LAYER,
             gen.fixed_storage, gen.cabinet_options, gen.handover_spot)
    gen.FIXED, gen.FIXTURE_GRID = True, FIXTURE_GRID_V2
    gen.DRAWER_ASSETS = tuple(pool)
    if pick_grid:
        gen.PICK_GRID = Path(pick_grid)
    elif any(a in gen.NEW_PROPS for a in pool):
        # The grid that covers the second batch of props, as --new-props reads it in v1.
        gen.PICK_GRID = PICK_GRID_V2
    gen.PAIR_BY_LAYER = True
    gen.fixed_storage = lambda rng: storage
    gen.cabinet_options = cabinet_options
    gen.handover_spot = handover_spot
    caches = (gen.fixture_grid, gen.pick_grid, gen.handover_grid)
    for cache in caches:
        cache.cache_clear()
    try:
        yield
    finally:
        (gen.FIXED, gen.FIXTURE_GRID, gen.DRAWER_ASSETS, gen.PICK_GRID, gen.PAIR_BY_LAYER,
         gen.fixed_storage, gen.cabinet_options, gen.handover_spot) = saved
        for cache in caches:
            cache.cache_clear()


def _attempt(seed, layers, handover, mug, pairs):
    """The first layout of a seed that packs, or None."""
    error = None
    for attempt in range(ATTEMPTS):
        try:
            layout = gen.try_sample(random.Random(f'{seed}/{attempt}'), layers, handover, mug, pairs)
        except Exception as exc:                       # a probe grid that cannot answer
            error = exc
            continue
        if layout is not None:
            return layout
    if error is not None:
        print(f'== seed {seed}: {type(error).__name__}: {error}')
    return None


def build(seed, n_drawer=1, handover_chance=HANDOVER_CHANCE, pool=POOL, mug=None, swap=None,
          interior_chance=INTERIOR_CHANCE, pick_grid=None):
    """The v2 layout of a seed: (layout, info).

    `info` says what the seed sampled: the fixture cells, how many drawers were asked for
    and how many the cabinet position can take, whether handovers were asked for and which
    objects actually change hands. A fixture candidate that cannot be packed (no object
    fits in front of the cabinet, or the handover path does not fit) goes on to the next
    candidate of the seed, and a candidate whose handovers do not fit falls back to the
    layout without handovers.
    """
    hand = random.Random(f'{seed}/handover')
    asked = {target: hand.random() < handover_chance for target in ("cabinet", "rack")}
    mug = mug or random.Random(f'{seed}/mug').choice(MUGS)
    for storage_attempt in range(STORAGE_ATTEMPTS):
        storage, cabinet, rack = sample_storage(seed, swap, interior_chance, storage_attempt)
        layers = cabinet_layers(cabinet, storage)
        if not layers:
            continue
        pairs = drawer_pairs(seed, n_drawer, layers, pool)
        drawer_layers = [layer for _, layer in pairs]
        wanted = dict(asked)
        with v2_mode(storage, pool, pick_grid):
            layout = _attempt(seed, drawer_layers, wanted, mug, pairs) if any(wanted.values()) else None
            if layout is None:
                # The handover path does not fit this seed: the layout without handovers is
                # the one the generator produced before handovers existed.
                wanted = {target: False for target in wanted}
                layout = _attempt(seed, drawer_layers, wanted, mug, pairs)
            pick_grid_name = gen.PICK_GRID.name
        if layout is not None:
            break
    else:
        raise RuntimeError(f'no valid layout for seed {seed}')
    layout["name"] = f'{NAME_PREFIX}_s{seed}_d{len(pairs)}'
    layout["visual"] = visual_block(seed)
    info = {"seed": seed, "storage": storage, "cabinet_cell": cabinet, "rack_cell": rack,
            "drawers_requested": n_drawer, "drawers": len(pairs),
            "usable_layers": layers, "handover_requested": wanted, "pick_grid": pick_grid_name,
            "pool": tuple(pool), "storage_attempt": storage_attempt,
            "handed_over": [o["asset"] for o in layout["objects"] if o.get("handover")],
            "new_props": [o["asset"] for o in layout["objects"] if o["asset"] in gen.NEW_PROPS],
            "swapped": storage["cabinet"]["xy"][1] > 0}
    return layout, info


def _visual_lines(visual, indent='    '):
    """The visual block one leaf per line, as the v1 dump writes one object per line."""
    lines = []
    items = list(visual.items())
    for i, (key, value) in enumerate(items):
        tail = ',' if i < len(items) - 1 else ''
        if isinstance(value, dict):
            lines.append(f'{indent}{json.dumps(key)}: {{')
            lines += _visual_lines(value, indent + '  ')
            lines.append(f'{indent}}}{tail}')
        else:
            lines.append(f'{indent}{json.dumps(key)}: {json.dumps(value)}{tail}')
    return lines


def dump_layout(layout):
    """The v1 dump of the layout with its visual block appended."""
    text = gen.dump(layout).rstrip('\n')
    head = text[:text.rindex('}')].rstrip()
    visual = ['  "visual": {'] + _visual_lines(layout["visual"]) + ['  }']
    return head + ',\n' + '\n'.join(visual) + '\n}\n'


def write_layout(layout, path):
    """Lint the layout, write it, and lint what was written."""
    check_visual(layout["visual"])
    load_layout(layout)
    text = dump_layout(layout)
    load_layout(json.loads(text))
    Path(path).write_text(text)
    return text


def describe(layout, info):
    """What the seed sampled, as the CLI prints it."""
    cabinet, rack = info["storage"]["cabinet"], info["storage"]["rack"]
    lines = [f'== {layout["name"]} seed={info["seed"]} lint: OK',
             f'  drawer pool {", ".join(info.get("pool", POOL))}; pick grid {info["pick_grid"]}',
             f'  cabinet xy=({cabinet["xy"][0]:+.2f},{cabinet["xy"][1]:+.2f}) '
             f'{"left" if info["swapped"] else "right"} '
             f'{"interior" if info["cabinet_cell"]["interior"] else "boundary"} '
             f'usable layers {",".join(info["usable_layers"])}',
             f'  rack    xy=({rack["xy"][0]:+.2f},{rack["xy"][1]:+.2f}) '
             f'{"right" if info["swapped"] else "left"} '
             f'{"interior" if info["rack_cell"]["interior"] else "boundary"}',
             f'  drawers requested {info["drawers_requested"]} -> {info["drawers"]}; '
             f'handover asked {sum(info["handover_requested"].values())} of 2 targets '
             f'(a mug never changes hands); '
             f'handed over {info["handed_over"] or "none"}; new props {info["new_props"] or "none"}']
    for obj in layout["objects"]:
        handover = obj.get("handover")
        lines.append(f'  {obj["asset"]:22s} xy=({obj["xy"][0]:+.3f},{obj["xy"][1]:+.3f}) '
                     f'-> {obj["target"]} {obj.get("layer", "")}'
                     + (f' handover at ({handover["xy"][0]:+.2f},{handover["xy"][1]:+.2f})'
                        if handover else ''))
    lines.append(f'  visual {json.dumps(layout["visual"])}')
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--seed', type=int)
    parser.add_argument('--seeds', help='comma separated seeds; one layout is written per seed')
    parser.add_argument('--drawer', type=int, default=1, choices=(1, 2, 3),
                        help='number of objects that go into a drawer; a cabinet position with '
                             'fewer usable layers takes fewer drawers')
    parser.add_argument('--handover', type=float, default=HANDOVER_CHANCE,
                        help='chance that an object changes hands, per target')
    parser.add_argument('--swap', choices=('auto', 'no', 'yes'), default='auto',
                        help='put the cabinet on the left (yes) or the right (no); auto is the '
                             'seed\'s choice')
    parser.add_argument('--interior-chance', type=float, default=INTERIOR_CHANCE,
                        help='how often a fixture is taken from the inside of the usable set')
    parser.add_argument('--drawer-assets',
                        help='comma separated drawer assets to sample from instead of the v2 pool')
    parser.add_argument('--pick-grid', help='pick-reach grid to read instead of the v2 one')
    parser.add_argument('--mug', choices=MUGS, help='mug colour to use instead of the seed\'s')
    parser.add_argument('--out', help='path to write; the default is layouts_v2/<name>.json')
    parser.add_argument('--check', help='report an existing layout instead of sampling one')
    args = parser.parse_args()

    if args.check:
        layout = load_layout(args.check)
        check_visual(layout["visual"], layout["visual"]["seed"])
        print(f'== {layout["name"]} lint: OK')
        gen.report(layout, *gen.camera)
        print('  visual', json.dumps(layout["visual"]))
        return
    pool = POOL
    if args.drawer_assets:
        pool = tuple(a.strip() for a in args.drawer_assets.split(',') if a.strip())
        for asset in pool:
            if asset not in ASSETS or not ASSETS[asset].get('drawer_layers'):
                raise SystemExit(f'{asset} is not a drawer asset')
    swap = {'auto': None, 'no': False, 'yes': True}[args.swap]
    seeds = [int(s) for s in args.seeds.split(',')] if args.seeds else [args.seed]
    if any(s is None for s in seeds):
        raise SystemExit('--seed or --seeds is required')
    OUT_DIR.mkdir(exist_ok=True)
    for seed in seeds:
        layout, info = build(seed, args.drawer, args.handover, pool, args.mug, swap,
                             args.interior_chance, args.pick_grid)
        path = Path(args.out) if args.out and len(seeds) == 1 else OUT_DIR / f'{layout["name"]}.json'
        print(describe(layout, info))
        write_layout(layout, path)
        print('WROTE', path)


if __name__ == '__main__':
    main()
