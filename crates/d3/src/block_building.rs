//! Block building: equal boxes set down together, a grid of them at a time.
//!
//! # Algorithm
//!
//! The empty room of the container is kept as its *maximal empty spaces*, the
//! largest boxes of empty room, which may overlap each other. Each step takes
//! the space nearest a corner of the container and sets down in it one block:
//! a grid of copies of one box in one orientation. A fill repeats that until
//! no space takes a box. The search fills the container many times: half the
//! fills start empty, half keep the first blocks of the best packing found and
//! fill the rest again, and each draws how far from the largest block it may
//! choose.
//!
//! Copies of a single geometry that need no support start from a cutting
//! pattern ([`crate::cutting`]) where that holds more than the first fill.
//!
//! It packs for *volume*: of two packings the one that fills more of the
//! container is better, and of two that fill the same, the one with more
//! boxes. The other searches count boxes first.
//!
//! Reference: Parreño, Alvarez-Valdés, Tamarit & Oliveira (2008), "A
//! maximal-space algorithm for the container loading problem", INFORMS Journal
//! on Computing 20(3).
//!
//! # Complexity
//!
//! One fill of `b` blocks from `k` kinds of box is O(b (36 k + s²)) with `s`
//! the empty spaces alive at once, plus the support tests where the container
//! asks for them.

use crate::boundary::Boundary3D;
use crate::cutting::cutting_pattern;
use crate::geometry::Geometry3D;
use crate::packing_utils::build_unplaced_list;
use crate::support::{is_supported, required_base, vertical_spacing, Extent};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use u_nesting_core::geometry::{Boundary, Geometry};
use u_nesting_core::solver::Config;
use u_nesting_core::{Placement, SolveResult, StopReason};

/// The fills a run makes when the caller sets no
/// [`Config::max_iterations`].
const FILLS: u64 = 10_000;

/// How far down the list of blocks, best first, a fill may reach: the mean of
/// the exponential draw. 0 always takes the best.
const REACH: [f64; 5] = [0.0, 0.5, 1.0, 2.0, 4.0];

/// Where the container limits the mass, the weight a fill gives to volume per
/// mass: 0 looks at volume alone.
const LIGHTNESS: [f64; 3] = [0.0, 0.3, 1.0];

/// The orders a block grows in: along the first axis as far as it goes, then
/// the second, then the third.
const GROWTH: [[usize; 3]; 6] = [
    [0, 1, 2],
    [0, 2, 1],
    [1, 0, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
];

/// One orientation of a box: its index and the size it has in it.
struct Turn {
    index: usize,
    size: [f64; 3],
    /// The size with the gap kept after it on each axis.
    cell: [f64; 3],
}

/// The copies of one geometry.
struct Kind {
    quantity: usize,
    volume: f64,
    mass: f64,
    turns: Vec<Turn>,
}

/// An empty box of room, with the block count at which nothing was carried in
/// it: it is asked again only once another block is down.
#[derive(Clone)]
struct Space {
    lo: [f64; 3],
    hi: [f64; 3],
    refused_at: Option<usize>,
}

/// A grid of copies of one box.
#[derive(Clone)]
struct Block {
    kind: usize,
    turn: usize,
    count: [usize; 3],
    at: [f64; 3],
}

impl Block {
    fn boxes(&self) -> usize {
        self.count.iter().product()
    }
}

/// How one fill chooses.
struct Choice {
    reach: f64,
    lightness: f64,
}

/// A container being filled.
struct Fill {
    spaces: Vec<Space>,
    left: Vec<usize>,
    blocks: Vec<Block>,
    /// The topmost boxes of each block, kept only where boxes need support:
    /// the ones below are covered by their own block.
    tops: Vec<Extent>,
    volume: f64,
    mass: f64,
    boxes: usize,
}

struct Builder {
    kinds: Vec<Kind>,
    /// The room, each axis longer by the gap kept after its last box.
    lo: [f64; 3],
    hi: [f64; 3],
    max_mass: Option<f64>,
    base: Option<f64>,
    eps: f64,
    total: usize,
}

impl Builder {
    fn new(geometries: &[Geometry3D], boundary: &Boundary3D, config: &Config) -> Self {
        let gap = [
            config.spacing,
            config.spacing,
            vertical_spacing(boundary, config.spacing),
        ];
        let size = boundary.dimensions();
        let kinds = geometries
            .iter()
            .map(|g| {
                let mut turns: Vec<Turn> = Vec::new();
                for index in 0..g.allowed_orientations().len() {
                    let d = g.dimensions_for_orientation(index);
                    let size = [d.x, d.y, d.z];
                    // A cube has six orientations and one size.
                    if turns.iter().all(|t| t.size != size) {
                        let cell = std::array::from_fn(|k| size[k] + gap[k]);
                        turns.push(Turn { index, size, cell });
                    }
                }
                Kind {
                    quantity: g.quantity(),
                    volume: g.measure(),
                    mass: g.mass().unwrap_or(0.0),
                    turns,
                }
            })
            .collect();
        Self {
            kinds,
            lo: [config.margin; 3],
            hi: std::array::from_fn(|k| size[k] - config.margin + gap[k]),
            max_mass: boundary.max_mass(),
            base: required_base(boundary),
            eps: 1e-10 * size.max(),
            total: geometries.iter().map(|g| g.quantity()).sum(),
        }
    }

    fn empty(&self) -> Fill {
        Fill {
            spaces: vec![Space {
                lo: self.lo,
                hi: self.hi,
                refused_at: None,
            }],
            left: self.kinds.iter().map(|k| k.quantity).collect(),
            blocks: Vec::new(),
            tops: Vec::new(),
            volume: 0.0,
            mass: 0.0,
            boxes: 0,
        }
    }

    /// The copies of `kind` that may still go in: what is left of it, and
    /// what the mass limit leaves.
    fn available(&self, fill: &Fill, kind: usize) -> usize {
        let left = fill.left[kind];
        let mass = self.kinds[kind].mass;
        match self.max_mass {
            Some(max) if mass > 0.0 && left > 0 => {
                // The packing keeps to the limit exactly, so count down from
                // the division rather than trust its last digit.
                let mut n = left.min(((max - fill.mass) / mass + 1.0).max(0.0) as usize);
                while n > 0 && fill.mass + mass * n as f64 > max {
                    n -= 1;
                }
                n
            }
            _ => left,
        }
    }

    /// The open space nearest a corner of the container -- its distances to
    /// the nearest wall on each axis, least first, compared in turn -- and of
    /// two as near, the larger. Height is measured from the floor only: boxes
    /// are piled up, not hung from the roof.
    fn next_space(&self, fill: &Fill) -> Option<usize> {
        let key = |s: &Space| {
            let mut d = [
                (s.lo[0] - self.lo[0]).min(self.hi[0] - s.hi[0]),
                (s.lo[1] - self.lo[1]).min(self.hi[1] - s.hi[1]),
                s.lo[2] - self.lo[2],
            ];
            d.sort_unstable_by(f64::total_cmp);
            let volume: f64 = (0..3).map(|k| s.hi[k] - s.lo[k]).product();
            [d[0], d[1], d[2], -volume]
        };
        fill.spaces
            .iter()
            .enumerate()
            .filter(|(_, s)| s.refused_at.is_none_or(|n| n < fill.blocks.len()))
            .map(|(i, s)| (i, key(s)))
            .min_by(|(_, a), (_, b)| {
                a.iter()
                    .zip(b)
                    .map(|(x, y)| x.total_cmp(y))
                    .find(|o| o.is_ne())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .map(|(i, _)| i)
    }

    /// The blocks `space` takes, the best first.
    fn blocks_for(&self, fill: &Fill, space: &Space, lightness: f64) -> Vec<Block> {
        let room: [f64; 3] = std::array::from_fn(|k| space.hi[k] - space.lo[k]);
        let mut found: Vec<([f64; 2], Block)> = Vec::new();
        for (kind, k) in self.kinds.iter().enumerate() {
            let available = self.available(fill, kind);
            if available == 0 {
                continue;
            }
            let worth = if self.max_mass.is_some() && k.mass > 0.0 {
                k.volume * (k.volume / k.mass).powf(lightness)
            } else {
                k.volume
            };
            for (turn, t) in k.turns.iter().enumerate() {
                let most: [usize; 3] =
                    std::array::from_fn(|a| ((room[a] + self.eps) / t.cell[a]) as usize);
                if most.contains(&0) {
                    continue;
                }
                let mut tried: Vec<[usize; 3]> = Vec::with_capacity(7);
                let mut offer = |count: [usize; 3]| {
                    if tried.contains(&count) {
                        return;
                    }
                    tried.push(count);
                    let boxes: usize = count.iter().product();
                    let mut slack: [f64; 3] =
                        std::array::from_fn(|a| room[a] - count[a] as f64 * t.cell[a]);
                    slack.sort_unstable_by(f64::total_cmp);
                    let block = Block {
                        kind,
                        turn,
                        count,
                        at: space.lo,
                    };
                    found.push(([boxes as f64 * worth, -(slack[0] + slack[1])], block));
                };
                for order in GROWTH {
                    let mut count = [1; 3];
                    let mut rest = available;
                    for axis in order {
                        count[axis] = most[axis].min(rest).max(1);
                        rest /= count[axis];
                    }
                    offer(count);
                }
                if self.base.is_some() {
                    // A column asks for the least floor.
                    offer([1, 1, most[2].min(available)]);
                }
            }
        }
        // A stable sort, so that equal blocks keep one order in every run.
        found.sort_by(|(a, _), (b, _)| b[0].total_cmp(&a[0]).then(b[1].total_cmp(&a[1])));
        found.into_iter().map(|(_, block)| block).collect()
    }

    fn cell(&self, block: &Block) -> [f64; 3] {
        self.kinds[block.kind].turns[block.turn].cell
    }

    /// The box at `step` of the block's grid.
    fn extent(&self, block: &Block, step: [usize; 3]) -> Extent {
        let t = &self.kinds[block.kind].turns[block.turn];
        let min: [f64; 3] = std::array::from_fn(|k| block.at[k] + step[k] as f64 * t.cell[k]);
        (min, std::array::from_fn(|k| min[k] + t.size[k]))
    }

    /// Whether every box at the bottom of `block` is carried.
    fn carried(&self, fill: &Fill, block: &Block) -> bool {
        let Some(base) = self.base else { return true };
        let size = self.kinds[block.kind].turns[block.turn].size;
        grid([block.count[0], block.count[1], 1]).all(|step| {
            let (min, _) = self.extent(block, step);
            is_supported(base, self.lo[2], min, size, fill.tops.iter().copied())
        })
    }

    /// `block` moved to the corners of `space`'s floor, the one nearest the
    /// container's own corner first.
    fn corners(&self, space: &Space, block: &Block) -> [[f64; 3]; 4] {
        let cell = self.cell(block);
        let ends: [[f64; 2]; 2] = std::array::from_fn(|k| {
            let low = space.lo[k];
            let high = (space.hi[k] - block.count[k] as f64 * cell[k]).max(low);
            if space.lo[k] - self.lo[k] <= self.hi[k] - space.hi[k] {
                [low, high]
            } else {
                [high, low]
            }
        });
        let z = space.lo[2];
        [
            [ends[0][0], ends[1][0], z],
            [ends[0][0], ends[1][1], z],
            [ends[0][1], ends[1][0], z],
            [ends[0][1], ends[1][1], z],
        ]
    }

    /// Chooses the block to set down in `space`: the one `skip` places from
    /// the best, or the next one down the list -- then the ones above -- that
    /// is carried.
    fn choose(&self, fill: &Fill, space: &Space, lightness: f64, skip: usize) -> Option<Block> {
        let blocks = self.blocks_for(fill, space, lightness);
        let first = skip.min(blocks.len().checked_sub(1)?);
        let (above, below) = blocks.split_at(first);
        let corners = if self.base.is_some() { 4 } else { 1 };
        below.iter().chain(above.iter().rev()).find_map(|block| {
            self.corners(space, block)[..corners]
                .iter()
                .find_map(|&at| {
                    let block = Block {
                        at,
                        ..block.clone()
                    };
                    self.carried(fill, &block).then_some(block)
                })
        })
    }

    /// Sets `block` down and cuts it out of every space it takes room from.
    fn set_down(&self, fill: &mut Fill, block: Block) {
        let kind = &self.kinds[block.kind];
        let n = block.boxes();
        fill.left[block.kind] -= n;
        fill.boxes += n;
        fill.volume += n as f64 * kind.volume;
        fill.mass += n as f64 * kind.mass;
        if self.base.is_some() {
            let top = block.count[2] - 1;
            fill.tops.extend(
                grid([block.count[0], block.count[1], 1])
                    .map(|[x, y, _]| self.extent(&block, [x, y, top])),
            );
        }
        let cell = self.cell(&block);
        let lo = block.at;
        let hi: [f64; 3] = std::array::from_fn(|k| lo[k] + block.count[k] as f64 * cell[k]);
        fill.blocks.push(block);

        // The least room any box left needs on each axis: a thinner space
        // takes nothing.
        let mut least = [f64::INFINITY; 3];
        for (kind, k) in self.kinds.iter().enumerate() {
            if fill.left[kind] > 0 {
                for t in &k.turns {
                    for (l, c) in least.iter_mut().zip(t.cell) {
                        *l = l.min(c);
                    }
                }
            }
        }
        let eps = self.eps;
        let takes = |s: &Space| (0..3).all(|k| s.hi[k] - s.lo[k] >= least[k] - eps);
        let mut cut: Vec<Space> = Vec::new();
        fill.spaces.retain(|s| {
            if (0..3).any(|k| hi[k] <= s.lo[k] + eps || lo[k] >= s.hi[k] - eps) {
                return takes(s);
            }
            for k in 0..3 {
                for low in [true, false] {
                    let mut part = Space {
                        refused_at: None,
                        ..s.clone()
                    };
                    if low {
                        part.hi[k] = lo[k];
                    } else {
                        part.lo[k] = hi[k];
                    }
                    if takes(&part) {
                        cut.push(part);
                    }
                }
            }
            false
        });
        let inside = |a: &Space, b: &Space| {
            (0..3).all(|k| a.lo[k] >= b.lo[k] - eps && a.hi[k] <= b.hi[k] + eps)
        };
        // A part lies in the space it was cut from, so it can lie in another
        // space but hold none.
        for i in 0..cut.len() {
            let covered = fill.spaces.iter().any(|s| inside(&cut[i], s))
                || cut
                    .iter()
                    .enumerate()
                    // Of two the same, the first stays.
                    .any(|(j, c)| j != i && inside(&cut[i], c) && (j < i || !inside(c, &cut[i])));
            if !covered {
                fill.spaces.push(cut[i].clone());
            }
        }
    }

    /// The container filled by straight cuts, as far as the copies and the mass
    /// limit go: for one kind of box that needs nothing under it.
    fn cut(&self) -> Option<Fill> {
        let [kind] = self.kinds.as_slice() else {
            return None;
        };
        if self.base.is_some() {
            return None;
        }
        let room = std::array::from_fn(|k| self.hi[k] - self.lo[k]);
        let cells: Vec<[f64; 3]> = kind.turns.iter().map(|t| t.cell).collect();
        let mut fill = self.empty();
        for (turn, [x, y, z], corner) in cutting_pattern(room, &cells, self.eps)? {
            let corner: [f64; 3] = std::array::from_fn(|k| self.lo[k] + corner[k]);
            // What is left of the copies may end inside the grid: its full
            // layers, then the full rows of the next, then part of a row.
            let n = self.available(&fill, 0).min(x * y * z);
            let (layers, rest) = (n / (x * y), n % (x * y));
            for (count, step) in [
                ([x, y, layers], [0, 0]),
                ([x, rest / x, 1], [0, layers]),
                ([rest % x, 1, 1], [rest / x, layers]),
            ] {
                if count.contains(&0) {
                    continue;
                }
                let mut at = corner;
                at[1] += step[0] as f64 * cells[turn][1];
                at[2] += step[1] as f64 * cells[turn][2];
                self.set_down(
                    &mut fill,
                    Block {
                        kind: 0,
                        turn,
                        count,
                        at,
                    },
                );
            }
        }
        Some(fill)
    }

    /// Fills the container after the blocks in `kept`, until nothing more goes
    /// in or `stop` -- asked before each block -- answers a reason.
    fn fill(
        &self,
        kept: &[Block],
        choice: &Choice,
        rng: &mut StdRng,
        mut stop: impl FnMut() -> Option<StopReason>,
    ) -> (Fill, Option<StopReason>) {
        let mut fill = self.empty();
        for block in kept {
            self.set_down(&mut fill, block.clone());
        }
        while let Some(i) = self.next_space(&fill) {
            if let Some(reason) = stop() {
                return (fill, Some(reason));
            }
            let skip = if choice.reach > 0.0 {
                (-(1.0 - rng.random::<f64>()).ln() * choice.reach) as usize
            } else {
                0
            };
            match self.choose(&fill, &fill.spaces[i], choice.lightness, skip) {
                Some(block) => self.set_down(&mut fill, block),
                // Boxes set down later may carry one here; without a need for
                // support nothing will ever go in.
                None if self.base.is_some() => {
                    fill.spaces[i].refused_at = Some(fill.blocks.len());
                }
                None => {
                    fill.spaces.swap_remove(i);
                }
            }
        }
        (fill, None)
    }

    fn placements(&self, geometries: &[Geometry3D], blocks: &[Block]) -> Vec<Placement<f64>> {
        let mut next = vec![0; self.kinds.len()];
        let mut out = Vec::new();
        for block in blocks {
            let turn = self.kinds[block.kind].turns[block.turn].index;
            for step in grid(block.count) {
                let ([x, y, z], _) = self.extent(block, step);
                let instance = next[block.kind];
                next[block.kind] += 1;
                let id = geometries[block.kind].id().clone();
                out.push(
                    Placement::new_3d(id, instance, x, y, z, 0.0, 0.0, 0.0)
                        .with_rotation_index(turn),
                );
            }
        }
        out
    }
}

/// The steps of a grid, the lowest layer first.
fn grid([nx, ny, nz]: [usize; 3]) -> impl Iterator<Item = [usize; 3]> {
    (0..nz).flat_map(move |z| (0..ny).flat_map(move |y| (0..nx).map(move |x| [x, y, z])))
}

/// What a run has reached, for its progress reports.
pub(crate) struct BlockProgress {
    /// Fills finished.
    pub(crate) fills: u64,
    /// The fills the run may make.
    pub(crate) budget: u64,
    /// The share of the container the best packing fills.
    pub(crate) utilization: f64,
    /// The boxes in the best packing.
    pub(crate) boxes: usize,
}

/// Packs `geometries` into `boundary` by building blocks, for as many fills as
/// `config` allows. `stop` is told of the progress before each block of the
/// first fill and before each later fill, and is asked again before every
/// block; once it answers a reason the best packing so far is the result.
///
/// The run ends on its own when every box is packed.
pub(crate) fn run_block_building(
    geometries: &[Geometry3D],
    boundary: &Boundary3D,
    config: &Config,
    mut stop: impl FnMut(Option<BlockProgress>) -> Option<StopReason>,
) -> SolveResult<f64> {
    let builder = Builder::new(geometries, boundary, config);
    let mut rng = match config.seed {
        Some(seed) => StdRng::seed_from_u64(seed),
        None => rand::make_rng::<StdRng>(),
    };
    let budget = config.max_iterations.unwrap_or(FILLS).max(1);
    let stall = config.stagnation_limit.filter(|&n| n > 0).map(u64::from);
    let container = boundary.measure();
    let report = |fills, best: &Fill| BlockProgress {
        fills,
        budget,
        utilization: best.volume / container,
        boxes: best.boxes,
    };

    let greedy = Choice {
        reach: 0.0,
        lightness: 0.0,
    };
    let nothing = builder.empty();
    let (mut best, stopped) =
        builder.fill(&[], &greedy, &mut rng, || stop(Some(report(0, &nothing))));
    if stopped.is_none() && best.boxes < builder.total {
        if let Some(cut) = builder.cut().filter(|cut| cut.boxes > best.boxes) {
            best = cut;
        }
    }
    let mut fills = 1;
    let mut last_gain = 1;
    let stop_reason = loop {
        if let Some(reason) = stopped {
            break reason;
        }
        if best.boxes == builder.total {
            break StopReason::Completed;
        }
        if fills >= budget {
            break StopReason::IterationLimit;
        }
        if stall.is_some_and(|n| fills - last_gain >= n) {
            break StopReason::NoImprovement;
        }
        if let Some(reason) = stop(Some(report(fills, &best))) {
            break reason;
        }
        let kept = if rng.random::<bool>() {
            rng.random_range(0..best.blocks.len().max(1))
        } else {
            0
        };
        let choice = Choice {
            reach: REACH[rng.random_range(0..REACH.len())],
            lightness: if builder.max_mass.is_some() {
                LIGHTNESS[rng.random_range(0..LIGHTNESS.len())]
            } else {
                0.0
            },
        };
        let (next, stopped) = builder.fill(&best.blocks[..kept], &choice, &mut rng, || stop(None));
        fills += 1;
        let gain = next.volume - best.volume;
        let same = 1e-9 * container;
        if gain > same || (gain >= -same && next.boxes > best.boxes) {
            best = next;
            last_gain = fills;
        }
        if let Some(reason) = stopped {
            break reason;
        }
    };

    let mut result = SolveResult::new();
    result.placements = builder.placements(geometries, &best.blocks);
    result.boundaries_used = usize::from(!result.placements.is_empty());
    result.utilization = best.volume / container;
    result.unplaced = build_unplaced_list(&result.placements, geometries);
    result.iterations = Some(fills);
    result.stop_reason = stop_reason;
    result.strategy = Some("BlockBuilding".to_string());
    result
}
