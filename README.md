# U-Nesting

**2D/3D Spatial Optimization Engine** - High-performance nesting and bin packing algorithms in Rust with C FFI support

[![Crates.io](https://img.shields.io/crates/v/u-nesting.svg)](https://crates.io/crates/u-nesting)
[![docs.rs](https://docs.rs/u-nesting/badge.svg)](https://docs.rs/u-nesting)
[![Build Status](https://github.com/iyulab/U-Nesting/actions/workflows/ci.yml/badge.svg)](https://github.com/iyulab/U-Nesting/actions)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/rust-1.90+-orange.svg)](https://www.rust-lang.org/)

<p align="center">
  <img src="assets/U-Nesting.gif" alt="U-Nesting Demo" width="800">
</p>

## Overview

U-Nesting provides domain-agnostic spatial optimization algorithms for 2D nesting and 3D bin packing problems:

- **2D Nesting** - Optimal polygon placement on bounded surfaces
- **3D Bin Packing** - Optimal volume arrangement in containers
- **Genetic Algorithm** - Metaheuristic optimization for complex layouts
- **NFP/NFR Computation** - Precise collision-free placement

Background article: [Where parts go on a sheet and boxes in a container](https://research.iyulab.com/en/technology/u-nesting/) ([한국어](https://research.iyulab.com/technology/u-nesting/))

### Design Philosophy

U-Nesting is a **pure computation engine** with no domain-specific logic. Industry context (manufacturing, textile, logistics, etc.) is determined by consuming applications.

```text
┌─────────────────────────────────────────┐
│         Consuming Applications          │
│  (Manufacturing, Textile, Logistics)    │
└─────────────────┬───────────────────────┘
                  │ Domain Context
                  ▼
┌─────────────────────────────────────────┐
│            U-Nesting Engine             │
│   Pure Geometry + Optimization Math     │
│      (Domain Agnostic)                  │
└─────────────────────────────────────────┘
```

## Features

- 🚀 **High Performance** - Written in Rust; the `parallel` feature evaluates GA/BRKGA populations and no-fit polygons on Rayon's thread pool
- 🎯 **Domain Agnostic** - Abstract models adaptable to any spatial optimization
- 📐 **2D Support** - Polygon nesting with NFP and holes (curves are supplied as polylines — flatten with a tolerance before submitting)
- 📦 **3D Support** - Box packing with physical constraints (gravity, stability, mass limits)
- 🔌 **C FFI Support** - Use from C#, Python, or any language with C bindings
- 📦 **Zero Domain Dependencies** - Pure mathematical optimization

## Demo

### Sample Dataset

A test dataset with **9 different polygon shapes** and **50 total pieces** on a 500×500 boundary:

<p align="center">
  <img src="assets/samples.png" alt="Sample Shapes" width="400">
  <img src="assets/random.png" alt="Randomized Order" width="400">
</p>

<p align="center">
  <em>Left: Original shapes | Right: Randomized input order</em>
</p>

## Installation

### From crates.io

```toml
[dependencies]
u-nesting = "0.32"                                   # 2D + 3D (default features)
u-nesting = { version = "0.32", default-features = false, features = ["d2"] }  # 2D only
```

Features: `d2` and `d3` (default) select the dimensions, `cutting` adds cutting
path optimization for a 2D layout, `serde` serialization, and `parallel` runs a
search's population evaluation and the no-fit polygon computation on Rayon's
thread pool (without it a solve runs on the calling thread; bound the pool with
`rayon::ThreadPool::install` or `RAYON_NUM_THREADS`).

### From GitHub

```toml
[dependencies]
u-nesting = { git = "https://github.com/iyulab/u-nesting" }
```

## Quick Start

### 2D Nesting

```rust
use u_nesting::d2::{Boundary2D, Geometry2D, Nester2D};
use u_nesting::{Config, Solver, Strategy};

// Define geometries to place
let geometries = vec![
    Geometry2D::new("G1")
        .with_polygon(vec![(0.0, 0.0), (100.0, 0.0), (100.0, 50.0), (0.0, 50.0)])
        .with_quantity(5)
        .with_rotations_deg(vec![0.0, 90.0, 180.0, 270.0]),
];

// Define boundary
let boundary = Boundary2D::rectangle(1000.0, 500.0);

// Configure and run
let config = Config::new()
    .with_strategy(Strategy::NfpGuided)
    .with_spacing(3.0)
    .with_margin(10.0);

let result = Nester2D::new(config).solve(&geometries, &boundary).unwrap();
assert_eq!(result.placements.len(), 5);
println!("Utilization: {:.1}%", result.utilization * 100.0);
```

### 3D Bin Packing

```rust
use u_nesting::d3::{Boundary3D, Geometry3D, Packer3D};
use u_nesting::{Config, Solver, Strategy};

// Define geometries to place
let geometries = vec![
    Geometry3D::new("G1", 30.0, 20.0, 15.0)
        .with_quantity(10)
        .with_mass(2.5),
];

// Define boundary; gravity and stability are properties of the container
let boundary = Boundary3D::new(120.0, 80.0, 100.0)
    .with_max_mass(500.0)
    .with_gravity(true)
    .with_stability(true);

// Configure and run
let config = Config::new().with_strategy(Strategy::ExtremePoint);

let result = Packer3D::new(config).solve(&geometries, &boundary).unwrap();
assert_eq!(result.placements.len(), 10);
println!("Utilization: {:.1}%", result.utilization * 100.0);
```

## Core Concepts

| Concept | Description | 2D | 3D |
|---------|-------------|----|----|
| **Geometry** | Shape to be placed | Polygon | Box |
| **Boundary** | Containing region | Rectangle, Polygon | Box |
| **Placement** | Position + orientation | x, y, θ | x, y, z, rotation |
| **Spacing** | Minimum distance between two placed geometries | Float | Float |
| **Margin** | Minimum distance from a geometry to the boundary edge | Float | Float |
| **Constraint** | Placement rules | Rotation, Direction | Orientation, Stability |

## Module Structure

```text
u-nesting/
├── core/             # Shared abstractions
│   ├── geometry.rs   # Geometry, Boundary traits
│   ├── solver.rs     # Solver trait, Config, Strategy
│   ├── ga.rs, brkga.rs, sa.rs, gdrr.rs, alns.rs  # Search frameworks
│   ├── api_types.rs  # JSON request / response types
│   └── result.rs     # Unified result types
│
├── d2/               # 2D Module
│   ├── geometry.rs   # Polygon geometry (Geometry2D)
│   ├── boundary.rs   # 2D boundary definitions
│   ├── nfp.rs        # No Fit Polygon
│   ├── nester.rs     # Nester2D: placement and search strategies
│   └── *_nesting.rs  # GA, BRKGA, SA, GDRR, ALNS for 2D
│   ├── separation.rs # Overlap separation
│
├── d3/               # 3D Module
│   ├── geometry.rs   # Box (Geometry3D)
│   ├── boundary.rs   # 3D boundary definitions
│   ├── packer.rs     # Packer3D: placement and search strategies
│   ├── extreme_point.rs
│   ├── block_building.rs # Blocks of equal boxes in the largest empty spaces
│   └── physics.rs, stability.rs  # Gravity, stability
│
├── cutting/          # Cutting path optimization for a 2D layout
└── ffi/              # C FFI interface
```

## Algorithms

### 2D Algorithms

| Algorithm | Description |
|-----------|-------------|
| **BLF** (Bottom-Left Fill) | Greedy placement at bottom-left positions |
| **NFP** (No-Fit Polygon Guided) | NFP-based collision-free placement |
| **GA** (Genetic Algorithm) | Sequence optimization with crossover/mutation |
| **BRKGA** (Biased Random-Key GA) | Random-key encoding with elite inheritance |
| **SA** (Simulated Annealing) | Temperature-based neighborhood search |
| **GDRR** (Goal-Driven Ruin and Recreate) | Removes and re-inserts parts of the layout |
| **ALNS** (Adaptive Large Neighborhood Search) | Destroy-repair with operator selection |
| **Separation** | Shortens a layout and moves the parts that then overlap apart; with `multi_sheet`, looks for fewer sheets. Rectangular sheets |

How dense each comes out is measured under [Performance](#performance).

Separation needs time: on twelve irregular strip-packing instances run on one
thread it gave denser layouts than ALNS on every one, on average over the seeds,
at half a minute and at two minutes. Shorter limits were not compared.

A run uses one thread. With threads to spare, run several seeds at once and keep
the densest layout: on the same instances the best of three seeds was 0.8
percentage points denser than one at a minute (80.9 % against 80.1 %, measured
before the search took its present, smaller steps).

### What the 2D heuristic and search strategies guarantee

BLF, NFP, GA, BRKGA, SA, GDRR, ALNS and separation (the optional exact MILP strategies are
not covered here):

- **`spacing`** is the minimum distance between any two placed parts (it may be
  exceeded by at most 0.12 %, the allowance for rounded offsets). It does not
  apply to the boundary.
- **`margin`** is the minimum distance from any part to every boundary edge,
  including slanted edges of a polygon boundary and the edges of holes.
- Parts are placed inside the boundary polygon, never over a hole.
- Layouts advance along the boundary's longer side (the strip's length) and
  fill across the shorter one; on a square boundary the length is `y`.
- **`time_limit_ms`** bounds the whole solve: the search strategies return the
  best layout found within it, plus the time of the bottom-left pass they are
  compared against.
- The search strategies (GA, BRKGA, SA, GDRR, ALNS, separation) never return a layout that
  places fewer parts, or uses more length, than bottom-left fill on the same
  input — nor than greedy NFP placement, whenever that pass completes within
  the time limit (it runs first, inside the limit).

### 3D Algorithms

| Algorithm | Description |
|-----------|-------------|
| **Extreme Point** (`ep`) | Placement at extreme points, once per order of preference among the orientations |
| **Block Building** (`block`) | Blocks of equal boxes in the largest empty spaces, over many fills; packs for volume |
| **Layer Packing** (`blf`) | Layer-based bottom-up placement |
| **Genetic Algorithm** (`ga`) | Sequence and orientation optimization |
| **BRKGA** (`brkga`) | Random-key encoding with elite inheritance |
| **Simulated Annealing** (`sa`) | Temperature-based neighborhood search |

To see how many boxes of one size a container takes, use `block`. The order in
which the sides of a box are written changes no packing.

## Configuration

### 2D Configuration

```rust
use u_nesting::{Config, Strategy};

// One `Config` serves 2D and 3D; every setting has a builder method.
let config = Config::new()
    .with_spacing(3.0)            // Minimum distance between geometries
    .with_margin(10.0)            // Minimum distance to the boundary edge
    .with_strategy(Strategy::GeneticAlgorithm)
    .with_time_limit(30_000)      // Whole solve, in milliseconds (0 = unlimited)
    .with_target_utilization(0.90)
    .with_seed(42);               // Reproducible runs
```

Rotation and mirroring are per geometry (`Geometry2D::with_rotations_deg`,
`with_flip`), not part of the configuration.

### 3D Configuration

```rust
use u_nesting::d3::geometry::OrientationConstraint;
use u_nesting::d3::{Boundary3D, Geometry3D};
use u_nesting::{Config, Strategy};

let config = Config::new()
    .with_margin(5.0)             // Boundary wall offset
    .with_strategy(Strategy::ExtremePoint)
    .with_time_limit(30_000);

// Physics lives on the container, orientation on each geometry.
let boundary = Boundary3D::new(120.0, 80.0, 100.0)
    .with_gravity(true)
    .with_stability(true);
let item = Geometry3D::new("crate", 30.0, 20.0, 15.0)
    .with_orientation(OrientationConstraint::Upright);
```

## FFI Interface

### JSON Request (2D)

```json
{
  "mode": "2d",
  "geometries": [
    {
      "id": "G1",
      "polygon": [[0,0], [100,0], [100,50], [0,50]],
      "quantity": 5,
      "rotations": [0, 90, 180, 270]
    }
  ],
  "boundary": { "width": 1000, "height": 500 },
  "config": { "spacing": 3.0, "strategy": "ga" }
}
```

### JSON Request (3D)

```json
{
  "mode": "3d",
  "geometries": [
    {
      "id": "G1",
      "dimensions": [30, 20, 15],
      "quantity": 10,
      "mass": 2.5
    }
  ],
  "boundary": {
    "dimensions": [120, 80, 100], "max_mass": 500,
    "gravity": true, "stability": true
  },
  "config": { "strategy": "ep" }
}
```

Gravity and stability are properties of the container (`boundary`), not of the
configuration. With either, boxes rest on each other: `spacing` is then kept
between boxes side by side, not between a box and the one it stands on. Every key a request takes is in the
[JSON schemas](docs/json-schema/README.md); a key the engine does not read is
refused (`malformed_input`), not ignored.

### C Interface

```c
// 2D or 3D by the request's "mode" ("2d" when absent).
int unesting_solve(const char* request_json, char** result_ptr);
int unesting_solve_2d(const char* request_json, char** result_ptr);
int unesting_solve_3d(const char* request_json, char** result_ptr);
void unesting_free_string(char* ptr);
```

The response is JSON with `success`, a stable `code` and `details` on a
refusal. The .NET package (`UNesting`) wraps this interface; see
[its README](bindings/csharp/README.md) and the
[FFI guide](docs/user-guide/ffi-integration.md).

## Result Structure

```text
SolveResult {
    placements: Vec<Placement>,   // Position + orientation for each placed instance
    boundaries_used: usize,       // Number of boundaries needed
    utilization: f64,             // Area/volume efficiency (0.0 - 1.0)
    unplaced: Vec<String>,        // Deduplicated IDs of geometries that couldn't fit
    total_requested: usize,       // Σ quantity; unplaced instances = total_requested - placements.len()
    computation_time_ms: u64,
}
```

## Performance

How dense a layout comes out depends on the pieces, the sheet and the time given, so the figures below are for
public instances, with the conditions they were measured under.

### Strip packing on the ESICUP instances

The twelve 2D irregular strip-packing instances of the ESICUP collection
(`albano`, `dagli`, `fu`, `jakobs1`, `jakobs2`, `mao`, `marques`, `shapes0`,
`shapes1`, `shirts`, `swim`, `trousers`), with `spacing` and `margin` 0. The
figure is the mean density over the twelve -- piece area over strip height times
used length -- of five runs each (seeds 1 to 5). [Sparrow](https://github.com/JeroenGar/sparrow)
is an open-source solver made for this one problem, run on the same machine with
the same time:

| Solver | 30 s | 120 s |
|--------|------|-------|
| Sparrow 0.3.0 | 81.8 % | 83.2 % |
| `separation` | 80.8 % | 82.2 % |
| `alns` | 76.0 % | 76.8 % |
| `gdrr` | 74.6 % | |
| `brkga` | 74.4 % | |
| `sa` | 74.0 % | |
| `ga` | 72.3 % | |

Sparrow packs these strips more densely: by 1.0 point at both times against the
best strategy here. If the shortest strip is all you need, use it. This library is for
the cases around it: sheets and boxes in one engine, holes, margins and
several sheets, a checker that judges any layout, and the same calls from Rust,
JavaScript, C, .NET and Python.

Conditions: December 2026, AMD Ryzen 5 3500U, Windows 11, one thread, release
builds, runs one after another. `separation` (the development version of 0.31.0) and
Sparrow were measured on the same day; the other strategies some days earlier on
the version before, when the machine ran somewhat slower. Sparrow is commit
`6186a79`, built with the stable toolchain and without SIMD, which its authors
recommend for speed. `ga`, `brkga` and `sa` stopped at their own budget after 9
to 14 s of the 30 on average. Every layout was checked by a separate script
(pieces complete, rotations allowed, inside the strip, no overlap); none failed.

The instances are not in this repository; `bench-runner run -d MARQUES -i marques
-s separation -t 30` (`crates/benchmark`) downloads one and runs it.

### Loading one container

70 of the container loading problems of Bischoff and Ratcliff (1995), from the
OR-Library (`thpack1` to `thpack7`, the first ten of each): one container, 3 to
20 kinds of box, more or less a full load. The figure is the mean share of the
container's volume filled, with 5 s for each problem:

| Strategy | Filled | with `stability` |
|----------|--------|------------------|
| `block` | 92.9 % | 92.6 % |
| `brkga` | 88.2 % | |
| `ga` | 88.1 % | |
| `sa` | 87.4 % | |
| `ep` | 83.6 % | 81.2 % |
| `blf` | 59.7 % | |

`block` filled more than every other strategy in each of the seven files. `ep` and
`blf` do not search and took 0.2 s at most. `ga`, `brkga` and `sa` pack for the
number of boxes, not for volume, and return a short run of `block` where their own
packing holds less.

The problems say of each side of a box whether it may stand upright. The packer
knows any, upright or fixed, so a box with only some sides allowed was held
upright. The packings are valid for the problems, but the figures are not
comparable with published ones, which use the wider choice.

Conditions: January 2027, development version of 0.32.0, AMD Ryzen 5 3500U,
Windows 11, one thread per run, four runs at a time, one run per problem (seed 1).
Every packing passed `check_packing`. `cargo run --release -p u-nesting-benchmark
--example container_loading` runs a file.

### Bin packing in 3D

The 240 instances of Martello, Pisinger and Vigo's 3D bin packing problem that
the literature tabulates (classes 1, 4, 5, 6, 7 and 8; 50, 100, 150 and 200
boxes; ten instances each): fewest equal cubic bins, boxes not rotated. The
figure is the sum over the 24 groups of the mean number of bins, so lower is
better:

| Method | Bins | Against GLS |
|--------|------|-------------|
| Lower bound | 708.8 | -2.9 % |
| GLS, 1000 s | 730.2 | |
| PackingSolver, 10 s, same machine | 735.7 | +0.8 % |
| C-EPBFD, constructive | 743.4 | +1.8 % |
| `block` | 753.4 | +3.2 % |
| `ep` | 757.8 | +3.8 % |
| MPV, 1000 s | 769.9 | +5.4 % |
| `brkga` | 850.8 | +16.5 % |
| `sa` | 851.8 | +16.7 % |
| `ga` | 854.5 | +17.0 % |
| `blf` | 890.7 | +22.0 % |

[PackingSolver](https://github.com/fontanf/packingsolver) is an open-source
solver that fills all the bins together. On the same machine it needs 2.9 % fewer
bins than `ep`: fewer on 162 instances, as many on 78, more on none. If the
fewest bins matter more than the time, use it. With 1 s it had an answer for 130
of the 240 instances.

The other methods without a strategy name are published values
([Crainic, Perboli and Tadei](https://www.cirrelt.ca/documentstravail/cirrelt-2007-41.pdf)),
from other machines and other time limits: they say where the results stand,
not which solver is faster. The instances were generated again, from
the published definition and the seeding of its authors' generator; they were
not compared box by box with that generator's output.

A call packs one container, so the bins were filled one after another, each with
the boxes the last one left. Use `ep` for that; it took 7 ms per instance on
average. `block` took 4.8 s to save 0.6 % of the bins: fewer than `ep` on 78
instances, as many on 113, more on 49. The searches (`ga`, `brkga`, `sa`) are made for one container: they put
the number of boxes first, not the bins the rest will need.
With `gravity` `ep` needs 755.2 bins, with `stability` 764.2.

Conditions: December 2026, development version of 0.31.0, AMD Ryzen 5 3500U, Windows 11,
one thread per run, five runs at a time, one run per instance and strategy, at
most 10 s for an instance (`block`: three days later, the development version of 0.32.0, four
runs at a time). Every packing was checked by a separate script (each
box once, inside the bin, no overlap, support where asked); none failed.
PackingSolver is its Windows release build of 26 December 2026, each run held to
one core and five at a time, with `--reduce false --use-tree-search true
--use-sequential-value-correction true`: with its default settings it had no
answer for most trial instances of 150 and 200 boxes within the 10 s. Its runs
took 9.7 s on average and 16.9 s at most.

`cargo run --release -p u-nesting-benchmark --example bin_packing_3d -- ep none
MPV1 50 1 10 10000` runs one group and prints every placement.

## Architecture

```text
┌──────────────────────────────────────────────┐
│              U-Nesting Engine                │
├──────────────────────────────────────────────┤
│  Core: Traits, GA Framework, Config          │
├─────────────────────┬────────────────────────┤
│     2D Module       │       3D Module        │
├─────────────────────┼────────────────────────┤
│  Polygon, NFP       │  Box, NFR              │
│  BLF, GA Nester     │  EP, LAFF, GA Packer   │
└─────────────────────┴────────────────────────┘
          ▲                    ▲
          │                    │
┌─────────┴────────────────────┴───────────────┐
│           Consuming Applications             │
│  ┌─────────┐ ┌─────────┐ ┌─────────┐        │
│  │  Sheet  │ │  Mold   │ │Container│  ...   │
│  │  Metal  │ │  Design │ │ Loading │        │
│  └─────────┘ └─────────┘ └─────────┘        │
└──────────────────────────────────────────────┘
```

## License

Licensed under either of:

- MIT license ([LICENSE](LICENSE))

## Contributing

Contributions are welcome! Please read [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## Related

- [u-numflow](https://github.com/iyulab/u-numflow) — Mathematical primitives
- [u-metaheur](https://github.com/iyulab/u-metaheur) — Metaheuristic optimization (GA, SA, ALNS, CP)
- [u-geometry](https://github.com/iyulab/u-geometry) — Computational geometry
- [u-schedule](https://github.com/iyulab/u-schedule) — Scheduling framework