# U-Nesting

A high-performance 2D/3D spatial optimization engine for nesting and bin packing problems.

[![PyPI version](https://badge.fury.io/py/u-nesting.svg)](https://badge.fury.io/py/u-nesting)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Features

- **2D Nesting**: Optimal placement of irregular polygons on sheets
- **3D Bin Packing**: Efficient box placement in containers
- **Multiple Algorithms**: BLF, NFP-guided, Genetic Algorithm, BRKGA, Simulated Annealing
- **High Performance**: Written in Rust with Python bindings
- **Type Hints**: Full type annotation support

## Installation

```bash
pip install u-nesting
```

## Quick Start

### 2D Nesting

```python
import u_nesting

# Define polygons to nest
geometries = [
    {
        "id": "part1",
        "polygon": [[0, 0], [100, 0], [100, 50], [0, 50]],
        "quantity": 5,
        "rotations": [0, 90, 180, 270]
    },
    {
        "id": "triangle",
        "polygon": [[0, 0], [80, 0], [40, 60]],
        "quantity": 3
    }
]

# Define sheet boundary
boundary = {"width": 500, "height": 300}

# Configure solver
config = {
    "strategy": "nfp",      # Options: blf, nfp, ga, brkga, sa, gdrr, alns, separation
    "spacing": 2.0,         # Gap between parts
    "time_limit_ms": 30000  # 30 second timeout
}

# Solve
result = u_nesting.solve_2d(geometries, boundary, config)

print(f"Utilization: {result['utilization']:.1%}")
print(f"Placed: {len(result['placements'])} items")
for p in result['placements']:
    print(f"  {p['id']}[{p['instance']}]: ({p['x']:.1f}, {p['y']:.1f})")
```

### 3D Bin Packing

```python
import u_nesting

# Define boxes to pack
geometries = [
    {
        "id": "small",
        "dimensions": [20, 20, 20],
        "quantity": 10
    },
    {
        "id": "large",
        "dimensions": [40, 30, 25],
        "quantity": 5,
        "mass": 2.5  # Optional weight
    }
]

# Define container
boundary = {
    "dimensions": [200, 150, 100],
    "max_mass": 50.0,    # Optional mass limit
    "gravity": True,     # Stack from bottom
    "stability": True    # Require stable placement
}

# Configure solver
config = {
    "strategy": "ep",       # Extreme Point heuristic
    "time_limit_ms": 10000
}

# Solve
result = u_nesting.solve_3d(geometries, boundary, config)

print(f"Utilization: {result['utilization']:.1%}")
print(f"Containers used: {result['bins_used']}")
```

## API Reference

### `solve_2d(geometries, boundary, config=None) -> dict`

Solve a 2D nesting problem.

**Parameters:**

> Nothing a request asks for is raised as an exception: every refusal comes
> back in the result dict, with `success` `False`, a stable `code` and the
> values behind it in `details` -- the same codes and paths the C and
> WebAssembly bindings give. Branch on `code`, not on the `error` text.
>
> - Keys are read strictly: an unrecognized key in `geometries`, `boundary` or
>   `config`, or a value of the wrong type -- a count given as a fraction
>   (`2.5`) included -- is `malformed_input` with `details` `parameter` the
>   path of the field (`config.stratgy`, `geometries[0].quantity`). A typo can
>   never silently fall back to a default.
> - A number that is not finite (`float("nan")`, `math.inf`) is
>   `value_not_finite`: `parameter` is the path of the value
>   (`config.spacing`), or of the list it is in with its position as `index`
>   (`geometries[0].polygon[2]`, `index` 1 for the y coordinate), and `id`
>   names the geometry. A value JSON cannot hold (a set, a non-string key) is
>   `malformed_input`.
> - A value outside its range (a negative one included) is
>   `parameter_out_of_range`: a geometry's `quantity` below 1 has `parameter`
>   `geometries[i].quantity` and the geometry's `id`; a `config` setting
>   (`population_size` below 2, `seed` below 0, ...) has `parameter`
>   `config.population_size`; a boundary side, dimension or `max_mass` of 0
>   or below names it (`boundary.width`, `boundary.dimensions[i]`,
>   `boundary.max_mass`, with `exclusive_min` 0).
> - An empty `geometries` list is `empty_input` (`parameter` `geometries`); a
>   strategy the dimension does not offer is `invalid_option` (`parameter`
>   `config.strategy`); a boundary given as both a rectangle and a polygon, or
>   half of a rectangle, is `invalid_boundary`.

- `geometries`: List of geometry definitions
  - `id` (str): Unique identifier
  - `polygon` (list): Vertices as [[x, y], ...]
  - `quantity` (int): Number of copies (default: 1)
  - `rotations` (list): Allowed rotation angles in degrees — at least one; omit it for a fixed orientation (an empty list is refused)
  - `allow_flip` (bool): Allow horizontal flip
  - `allow_part_in_part` (bool): Let other pieces be placed in this piece's holes (default: false). Read by `nfp`, `ga`, `brkga`, `sa`, `gdrr` and `alns`; any other strategy refuses a request that sets it
  - `holes` (list): Interior holes as list of polygons
- `boundary`: Sheet definition
  - `width`, `height` (float): Rectangle dimensions, OR
  - `polygon` (list): Custom boundary shape
- `config`: Solver configuration (optional)
  - `strategy` (str): "blf", "nfp", "ga", "brkga", "sa", "gdrr", "alns", "separation"
  - `spacing` (float): Gap between geometries
  - `margin` (float): Gap from boundary
  - `time_limit_ms` (int): Timeout in milliseconds, at least 0 (0 = no
    limit; default 30000)
  - `target_utilization` (float): `ga`, `brkga`, `sa`, `separation` stop once every part is
    placed at this utilization or more, in [0, 1]
  - `population_size` (int): GA/BRKGA population, at least 2, run as given.
    Omitted, each search uses the size it is tuned for: 30 in 2D
  - `max_generations` (int): GA/BRKGA generation budget, at least 0, run as
    given. Omitted, 50 in 2D
  - `max_iterations` (int): SA/GDRR/ALNS/separation iteration budget, at least 1; a seeded
    run that ends on it rather than on the time limit is reproduced exactly
  - `stagnation_limit` (int): how long `ga`, `brkga` (generations) or `sa`,
    `separation` (iterations) may go without a better layout before the search stops, from 0
    to 4294967295; 0 never stops for a stall (`ga`/`brkga` run on to their
    generation budget, `sa` restarts from its best layout each time it has
    cooled, `separation` goes back to its first step). Omitted, `ga`/`brkga` stop after 50 generations without
    improvement, `sa` when it has cooled and `separation` when its smallest step fails
  - A setting only some strategies read (`target_utilization`, `population_size`,
    `max_generations`, `max_iterations`, `stagnation_limit`, `crossover_rate`, `mutation_rate`, `seed`) is refused as
    `invalid_option` under a strategy that does not read it, not ignored
  - `crossover_rate` / `mutation_rate` (float): GA crossover and mutation
    probabilities, in [0, 1] (default 0.85 / 0.05)
  - `seed` (int): RNG seed of `ga`, `brkga`, `sa`, `gdrr`, `alns`, `separation` and `hybridexact`. The same
    problem with the same seed returns the same layout when the run ends on its
    own budget rather than on the clock (with `time_limit_ms` 0 a search runs to
    its own budget, `max_generations` / `max_iterations`)
  - `multi_sheet` (bool): Distribute overflow across multiple sheets (`separation` looks for the
    fewest; default:
    `False`). When `True`, parts that do not fit on one sheet spill onto extra
    sheets instead of becoming unplaced; `sheets_used` reports the sheet count
    and each placement's `sheet_index` selects its sheet with sheet-local
    coordinates.

**Returns:** The 2D response the C ABI and the WebAssembly binding answer, as a dictionary:
- `version` (str): The response contract's version
- `success` (bool): Whether solve succeeded
- `placements` (list): Placement results (instance-level), each
  `{"id", "instance", "x", "y", "rotation", "sheet_index", "flipped"}` -- `rotation` in degrees
- `utilization` (float): Placed area over the area of the sheets taken
  (`sheets_used` × the boundary's area), in every mode
- `sheets_used` (int): Number of sheets used (>1 only when `multi_sheet=True`)
- `total_requested` (int): Σ of every geometry's quantity (instance-level total).
  Unplaced instance count = `total_requested - len(placements)`
- `unplaced` (list): **Deduplicated** IDs of items that couldn't be placed (not
  per-instance, so `len(unplaced)` under-reports the failed-instance count)
- `unplaced_reasons` (list): Why each entry of `unplaced` is unplaced, in the same
  order: `{"id": ..., "reason": "exceeds_boundary" | "no_room" | "unsupported"}` --
  `exceeds_boundary`: no allowed rotation of the part fits the sheet less the margin,
  so more sheets will not help; `no_room`: it fits, the layout was full;
  `unsupported` (3D): there is room, but nothing that would carry it as `gravity` or
  `stability` asks
- `unplaced_count` (int): Instance-level count of unplaced instances
- `all_placed` (bool): Whether every requested instance was placed -- prefer it
  to `success`, which only says the solve was not refused
- `used_bounding_box` (list or `None`): `[width, height]` of the placed parts'
  footprint; `None` where there is none (multi-sheet, nothing placed, 3D, a
  refusal) -- never `[0, 0]`
- `used_utilization` (float or `None`): Part area over `used_bounding_box`;
  `None` exactly where it is
- `stop_reason` (str): Why the run stopped — `completed` (the method ran to its own end), `optimal` (an exact method proved it), `target_reached` (every part placed at `target_utilization` or more), `iteration_limit`, `no_improvement` (the search stalled), `time_limit` (`time_limit_ms` ran out; the layout is the best found by then) or `cancelled` (reachable only through the C ABI's progress callback -- a Python call takes no cancel argument, so bound a run with `time_limit_ms`). `None` on a refusal
- `elapsed_ms` (int): Solve time
- `error` (str | None): Readable text when the request was refused
- `code` (str | None): Stable reason for that refusal (`invalid_geometry`,
  `duplicate_id`, `parameter_out_of_range`, ...)
- `details` (dict | None): The values behind `code` (`id`, `first`, `index`,
  `parameter`, `got`, ...). A range gives each bounded side as `min` / `max`
  when the bound itself is accepted, or `exclusive_min` / `exclusive_max` when
  it is not

### `solve_3d(geometries, boundary, config=None) -> dict`

Solve a 3D bin packing problem.

**Parameters:**
- `geometries`: List of box definitions
  - `id` (str): Unique identifier
  - `dimensions` (list): [width, depth, height]
  - `quantity` (int): Number of copies
  - `mass` (float): Weight, at least 0 (optional)
  - `orientation` (str): `"any"`, `"upright"` or `"fixed"` (optional)
- `boundary`: Container definition
  - `dimensions` (list): [width, depth, height], each above 0
  - `max_mass` (float): Weight limit, above 0 (optional)
  - `gravity` (bool): Enable gravity constraint
  - `stability` (bool): Enable stability constraint
- `config`: Same as solve_2d but `multi_sheet`, which is refused
  (`invalid_option`, `config.multi_sheet`: one container, no sheets), and:
  - `strategy`: "blf", "ep", "block", "ga", "brkga", "sa"
  - `population_size` / `max_generations` omitted: 100 / 500 for `ga`, 50 /
    100 for `brkga`

**Returns:** The 3D response the C ABI and the WebAssembly binding answer: the keys of
solve_2d with `bins_used` for `sheets_used`, no footprint fields (`used_bounding_box`,
`used_utilization`), and placements `{"id", "instance", "bin_index", "x", "y", "z",
"orientation"}` -- `orientation` an axis permutation such as `"xyz"`.

### `check_2d(geometries, boundary, solve_result, config=None) -> dict`

Check a 2D layout against the problem it answers -- by the rules the nester places under,
by code that shares no placement code with it. `geometries`, `boundary` and `config` are the
problem, exactly as `solve_2d` takes them; `solve_result` is a successful `solve_2d` result
for it (edited or from elsewhere, any layout of that shape can be checked).

**Returns:** `{"version", "success", "error", "code", "details", "feasible", "violations"}`.
Each violation is `{"code": ..., ...}` with the values behind it; `codes()["violations"]` lists
them. A layout that breaks its problem is a result (`feasible` False), not a refusal; a problem
`solve_2d` refuses, or a `solve_result` that is itself a refusal, comes back with `success`
False and `error`, `code`, `details`. Nothing is raised.

```python
import u_nesting

problem = dict(
    geometries=[{"id": "p", "polygon": [[0, 0], [40, 0], [40, 20], [0, 20]], "quantity": 3}],
    boundary={"width": 100, "height": 100},
)
solved = u_nesting.solve_2d(**problem)
assert u_nesting.check_2d(solve_result=solved, **problem)["feasible"]

# Put two pieces on one spot: the check names the rule.
solved["placements"][1].update(x=solved["placements"][0]["x"], y=solved["placements"][0]["y"])
answer = u_nesting.check_2d(solve_result=solved, **problem)
assert not answer["feasible"] and answer["violations"]
```

### `optimize_cutting_path(geometries, solve_result, cutting_config=None) -> dict`

Optimize the cutting path of a 2D layout for a laser, plasma or knife cutter: the order of
the contours (holes before the parts around them), where each is pierced, and the rapid
travel between them. `geometries` are the problem's geometries as `solve_2d` takes them;
`solve_result` is a successful `solve_2d` result for it.

`cutting_config` (optional): `kerf_width`, `pierce_weight`, `max_2opt_iterations`,
`time_limit_ms` (the budget of the improvement phase, default 5000, `0` = unlimited),
`rapid_speed`, `cut_speed` (units/s, for the time estimate), `exterior_direction` /
`interior_direction` (`"ccw"`, `"cw"` or `"auto"`), `home_position` (`[x, y]`),
`pierce_candidates`, `tolerance`.

**Returns:** `{"version", "success", "error", "code", "details", "sequence",
"total_cut_distance", "total_rapid_distance", "total_pierces", "estimated_time_seconds",
"efficiency", "computation_time_ms", "skipped_contours"}` -- the response the C ABI and the
WebAssembly binding answer. `skipped_contours` lists the contours of placed parts the plan
cannot cut and why. Every refusal comes back with `success` False; nothing is raised.

```python
import u_nesting

geometries = [{"id": "p", "polygon": [[0, 0], [40, 0], [40, 20], [0, 20]], "quantity": 3}]
# A kerf is cut out of the gap between parts: nest with a spacing at least as wide.
solved = u_nesting.solve_2d(geometries, {"width": 100, "height": 100}, {"spacing": 1.0})
cut = u_nesting.optimize_cutting_path(geometries, solved, {"kerf_width": 0.2})
assert cut["success"], cut["error"]
print(len(cut["sequence"]), cut["total_pierces"], cut["estimated_time_seconds"])
```

### `check_3d(geometries, boundary, solve_result, config=None) -> dict`

Check a 3D packing against the problem it answers, as `check_2d` does: every box inside the
container and its margin, no overlap or spacing breach, allowed orientations, one container,
copy counts, `max_mass`, and support under `gravity` / `stability`. `solve_result` is a
successful `solve_3d` result.

### `available_strategies() -> dict`

The strategies each dimension offers and the settings each reads:
`{"2d": [{"name": "blf", "reads": ["spacing", ...]}, ...], "3d": [...]}`. A setting the
chosen strategy does not read is refused (`invalid_option`), not ignored; this is the
table that refusal is made from, so a caller can offer only the settings that change
the run:

```python
import u_nesting

catalog = u_nesting.available_strategies()
reads = {s["name"]: set(s["reads"]) for s in catalog["2d"]}
assert "target_utilization" in reads["ga"]
assert "target_utilization" not in reads["nfp"]
```

### `codes() -> dict`

Every refusal `code` the functions answer with (with the `details` fields that can come
with it) and every violation `code` the checkers report:
`{"refusals": [{"code", "fields"}], "violations": [{"code", "fields", "checkers"}]}`. It is
read off the engine's own refusal and violation types, so a caller that translates codes
can check its list against the package's:

```python
import u_nesting

known = {r["code"] for r in u_nesting.codes()["refusals"]}
assert "parameter_out_of_range" in known
```

## Strategy Selection Guide

| Strategy | Speed | Quality | Best For |
|----------|-------|---------|----------|
| `blf` | Fast | Good | Large instances, quick results |
| `nfp` | Medium | Better | 2D with complex shapes |
| `ep` | Fast | Good | 3D bin packing |
| `block` | Medium | Best | 3D, filling one container, many equal boxes |
| `ga` | Slow | Best | Small instances, max quality |
| `brkga` | Slow | Best | Complex constraints |
| `sa` | Medium | Better | Balanced speed/quality |
| `gdrr` | Medium | Better | 2D, ruin-and-recreate on dense layouts |
| `alns` | Medium | Better | 2D, adaptive neighborhood search |
| `separation` | Slow | Best | 2D, rectangular sheets, a minute or more; fewest sheets with `multi_sheet` |

## Requirements

- Python 3.9+
- No additional dependencies

## License

MIT License - see [LICENSE](https://github.com/iyulab/U-Nesting/blob/main/LICENSE) for details.

## Links

- [GitHub Repository](https://github.com/iyulab/U-Nesting)
- [Issue Tracker](https://github.com/iyulab/U-Nesting/issues)
- [Documentation](https://github.com/iyulab/U-Nesting/tree/main/docs)
