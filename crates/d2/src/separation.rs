//! Strip nesting by overlap separation: shorten a layout, then remove the
//! overlaps that makes.
//!
//! The other searches build every layout piece by piece and never allow an
//! overlap, so they move between orders. This one moves between positions: it
//! takes a layout that places every piece, shortens the strip, pulls the pieces
//! that stick out back inside -- which makes them overlap -- and moves
//! overlapping pieces one at a time to where they overlap least until nothing
//! does. Pairs that keep overlapping weigh more each round (guided local
//! search), which carries the search out of a local minimum. When it cannot
//! separate the pieces it goes back to the last layout without overlaps and
//! shortens by half as much. The answer is always the last layout without
//! overlaps.
//!
//! Over several sheets the goal is one sheet fewer instead of a shorter one: the
//! emptiest sheet is taken away, its pieces are put down over the others, and
//! the same moves -- now to any sheet -- separate them.
//!
//! # Reference
//! Gardeyn, Vanden Berghe & Wauters (2025), "An open-source heuristic to reboot
//! 2D nesting research", arXiv:2509.13329 -- the collision measure over
//! inscribed circles (Alg. 3-4), the sampled repositioning (Alg. 5-7), the pair
//! weights (Alg. 8) and the separation procedure (Alg. 9), with the parameters
//! of its Table 1 and one worker. Written from the paper. Whether two pieces
//! overlap is decided exactly; the measure only orders positions.
//!
//! # Complexity
//! A round costs O(c · e · n · v²) for c overlapping pieces, e positions tried
//! per piece, n pieces and v vertices; pairs whose bounding boxes are apart are
//! skipped in O(1).

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use rand::prelude::*;
use rand::rngs::StdRng;
use u_nesting_core::geometry::{Boundary, Geometry};
use u_nesting_core::solver::{Config, ProgressCallback, ProgressInfo};
use u_nesting_core::timing::Timer;
use u_nesting_core::{Placement, SolveResult, StopReason};

use crate::boundary::Boundary2D;
use crate::check::same_angle;
use crate::geometry::Geometry2D;
use crate::nfp::PackingAxis;
use crate::polygon_ops::mirror_polygon;
use u_nesting_core::geom::collision::{boundary_distance, polygons_intersect};
use u_nesting_core::geom::inscribed::inscribed_circles;
use u_nesting_core::geom::polygon::{area, convex_hull};

type Point = (f64, f64);

/// Where the collision measure starts to decay, relative to the diameter of the
/// larger piece (the paper's R_ε).
const DECAY: f64 = 0.01;
/// How much a pair's weight grows in a round: the pair that overlaps most, and
/// one that barely does (M_u, M_l). A pair apart decays by the last (M_d).
const WEIGHT_UP_MOST: f64 = 2.0;
const WEIGHT_UP_LEAST: f64 = 1.2;
const WEIGHT_DOWN: f64 = 0.95;
/// Attempts in a row that find nothing better before a separation gives up (K).
const STRIKES: usize = 5;
/// Rounds without a lower total before an attempt ends (N).
const STALE_ROUNDS: usize = 100;
/// Inscribed circles that stand in for a piece, at most.
const POLES: usize = 12;
/// Positions drawn over the whole strip, and near the piece's own.
const SAMPLES_ANYWHERE: usize = 50;
const SAMPLES_NEAR: usize = 25;
/// Positions drawn over the whole of every sheet grow with the sheets up to
/// this many.
const SHEETS_SAMPLED: usize = 4;
/// The best positions drawn that are refined.
const REFINED: usize = 3;
/// How far "near" reaches, how far apart refined positions start, and the first
/// and last step of the refinement -- all relative to the piece's diameter.
const NEAR: f64 = 0.1;
const FIRST_STEP: f64 = 0.05;
const LAST_STEP: f64 = 1e-4;
/// The share of the length taken off at first, and the least one: below it the
/// layout is as short as this search gets it. Small from the start: a layout
/// shortened by a tenth of a percent overlaps little, so most attempts succeed
/// and each carries on from the last. Starting at 4 % left the same time about
/// one percentage point less dense.
const SHRINK: f64 = 1e-3;
const LEAST_SHRINK: f64 = 1e-5;

/// The settings of one run.
#[derive(Debug, Clone)]
pub struct SeparationConfig {
    /// Rounds of repositioning over the whole run.
    pub max_iterations: u64,
    /// What is left of the solve's time limit in milliseconds.
    pub time_limit_ms: u64,
    /// Rounds since the last shorter layout after which the run stops. `None`
    /// stops when the least shortening fails; `Some(0)` never stops for a
    /// stall: the run shortens from the start of the scale again until another
    /// limit ends it.
    pub stagnation_limit: Option<u64>,
    /// The density ([`crate::placement_utils::layout_density`]) to stop at.
    pub target_density: Option<f64>,
    /// Seed of the run; drawn at random when unset.
    pub seed: Option<u64>,
}

impl SeparationConfig {
    pub(crate) fn rng(&self) -> StdRng {
        match self.seed {
            Some(seed) => StdRng::seed_from_u64(seed),
            None => rand::make_rng::<StdRng>(),
        }
    }
}

/// Whether `boundary` is one the search can shorten: a rectangle with sides
/// along the axes, or a strip, without holes.
pub(crate) fn can_shorten(boundary: &Boundary2D) -> bool {
    if !boundary.holes().is_empty() {
        return false;
    }
    if boundary.is_infinite() {
        return true;
    }
    let (min, max) = boundary.aabb();
    let rectangle = (max[0] - min[0]) * (max[1] - min[1]);
    (area(boundary.exterior()) - rectangle).abs() <= 1e-9 * rectangle
}

/// A piece in one of the orientations its geometry allows, in its own frame.
struct Oriented {
    rotation: f64,
    mirrored: bool,
    ring: Vec<Point>,
    poles: Vec<(Point, f64)>,
    min: Point,
    max: Point,
}

struct Shape {
    orientations: Vec<Oriented>,
    diameter: f64,
    /// The square root of the convex hull's area: a large piece overlapping is
    /// worse than a small one.
    size: f64,
}

impl Shape {
    /// # Errors
    /// Why the run must end, if it must before every orientation is ready.
    fn new(geometry: &Geometry2D, spacing: f64, limits: &Limits) -> Result<Self, StopReason> {
        let exterior = geometry.exterior();
        let diameter = exterior
            .iter()
            .flat_map(|a| exterior.iter().map(|b| (a.0 - b.0).hypot(a.1 - b.1)))
            .fold(0.0, f64::max);
        let mirrors: &[bool] = if geometry.allow_flip() {
            &[false, true]
        } else {
            &[false]
        };
        let orientations = mirrors
            .iter()
            .flat_map(|&mirrored| geometry.rotations().into_iter().map(move |r| (mirrored, r)))
            .map(|(mirrored, rotation)| {
                limits.check()?;
                Ok(Oriented::new(exterior, rotation, mirrored, spacing))
            })
            .collect::<Result<_, _>>()?;
        Ok(Self {
            orientations,
            diameter,
            size: area(&convex_hull(exterior)).sqrt(),
        })
    }

    /// The pose of a copy placed on `sheet`; `None` when it is in none of the
    /// orientations its geometry allows.
    fn pose_of(&self, placement: &Placement<f64>, sheet: usize) -> Option<Pose> {
        let rotation = placement.rotation.first().copied().unwrap_or(0.0);
        let orientation = self
            .orientations
            .iter()
            .position(|o| o.mirrored == placement.mirrored && same_angle(o.rotation, rotation))?;
        Some(Pose {
            sheet,
            orientation,
            t: (*placement.position.first()?, *placement.position.get(1)?),
        })
    }
}

impl Oriented {
    fn new(exterior: &[Point], rotation: f64, mirrored: bool, spacing: f64) -> Self {
        let (sin, cos) = rotation.sin_cos();
        let ring: Vec<Point> = if mirrored {
            mirror_polygon(exterior)
        } else {
            exterior.to_vec()
        }
        .into_iter()
        .map(|(x, y)| (x * cos - y * sin, x * sin + y * cos))
        .collect();
        let (mut min, mut max) = (ring[0], ring[0]);
        for &(x, y) in &ring {
            min = (min.0.min(x), min.1.min(y));
            max = (max.0.max(x), max.1.max(y));
        }
        let extent = (max.0 - min.0).max(max.1 - min.1);
        // Two pieces closer than the spacing count as overlapping, so half of
        // it belongs to each.
        let poles = inscribed_circles(&ring, &[], POLES, extent * 1e-3)
            .into_iter()
            .map(|c| (c.center, c.radius + spacing / 2.0))
            .collect();
        Self {
            rotation,
            mirrored,
            ring,
            poles,
            min,
            max,
        }
    }

    fn placed_at(&self, t: Point, out: &mut Vec<Point>) {
        out.clear();
        out.extend(self.ring.iter().map(|p| (p.0 + t.0, p.1 + t.1)));
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Pose {
    sheet: usize,
    orientation: usize,
    t: Point,
}

/// The pieces and the region they must stay in; `end` is how far the strip
/// reaches along its length axis and is what the run shortens. Pieces on
/// different sheets never overlap; every sheet is the same region.
struct Strip {
    sheets: usize,
    /// Index of each piece's shape: copies share one.
    shape_of: Vec<usize>,
    shapes: Vec<Shape>,
    spacing: f64,
    /// Slack on the spacing, below what the layout checker tolerates.
    tolerance: f64,
    axis: PackingAxis,
    lo: Point,
    hi: Point,
}

impl Strip {
    fn shape(&self, piece: usize) -> &Shape {
        &self.shapes[self.shape_of[piece]]
    }

    fn oriented(&self, piece: usize, pose: Pose) -> &Oriented {
        &self.shape(piece).orientations[pose.orientation]
    }

    fn set_end(&mut self, end: f64) {
        match self.axis {
            PackingAxis::X => self.hi.0 = end,
            PackingAxis::Y => self.hi.1 = end,
        }
    }

    fn start(&self) -> f64 {
        self.axis.key(self.lo).0
    }

    /// How far the piece reaches along the length axis.
    fn reach(&self, piece: usize, pose: Pose) -> f64 {
        self.axis.key(self.oriented(piece, pose).max).0 + self.axis.key(pose.t).0
    }

    fn end_of(&self, poses: &[Pose]) -> f64 {
        poses
            .iter()
            .enumerate()
            .map(|(i, &p)| self.reach(i, p))
            .fold(f64::NEG_INFINITY, f64::max)
    }

    /// The translations that keep an orientation inside; `None` when it does
    /// not fit.
    fn bounds(&self, piece: usize, orientation: usize) -> Option<(Point, Point)> {
        let o = &self.shape(piece).orientations[orientation];
        let lo = (self.lo.0 - o.min.0, self.lo.1 - o.min.1);
        let hi = (self.hi.0 - o.max.0, self.hi.1 - o.max.1);
        (hi.0 >= lo.0 && hi.1 >= lo.1).then_some((lo, hi))
    }

    /// The strip end below which the pieces cannot fit: their area over the
    /// strip's width, and the extent of the piece that is longest in its
    /// shortest orientation that fits across.
    fn least_end(&self, geometries: &[Geometry2D]) -> f64 {
        let across = self.axis.key(self.hi).1 - self.axis.key(self.lo).1;
        let total: f64 = geometries
            .iter()
            .map(|g| area(g.exterior()) * g.quantity() as f64)
            .sum();
        let longest = self
            .shapes
            .iter()
            .map(|s| {
                s.orientations
                    .iter()
                    .map(|o| self.axis.key((o.max.0 - o.min.0, o.max.1 - o.min.1)))
                    .filter(|&(_, width)| width <= across)
                    .map(|(length, _)| length)
                    .fold(f64::INFINITY, f64::min)
            })
            .fold(0.0, f64::max);
        self.start() + longest.max(total / across)
    }

    fn boxes_apart(&self, a: &Oriented, ta: Point, b: &Oriented, tb: Point) -> bool {
        let gap = self.spacing - self.tolerance;
        a.max.0 + ta.0 + gap <= b.min.0 + tb.0
            || b.max.0 + tb.0 + gap <= a.min.0 + ta.0
            || a.max.1 + ta.1 + gap <= b.min.1 + tb.1
            || b.max.1 + tb.1 + gap <= a.min.1 + ta.1
    }

    fn pair_apart(&self, (a, pa): (usize, Pose), (b, pb): (usize, Pose)) -> bool {
        pa.sheet != pb.sheet
            || self.boxes_apart(self.oriented(a, pa), pa.t, self.oriented(b, pb), pb.t)
    }

    fn collide(&self, a: &[Point], b: &[Point]) -> bool {
        polygons_intersect(a, b)
            || (self.spacing > 0.0
                && boundary_distance(a, b).is_some_and(|d| d < self.spacing - self.tolerance))
    }

    /// How badly two pieces overlap: 0 when they do not, which is decided
    /// exactly; else the summed depth of their circles, each depth decaying to
    /// a small positive value where the circles are apart, so that an overlap
    /// the circles miss still has a slope to follow.
    fn overlap(
        &self,
        (a, pa, ring_a): (usize, Pose, &[Point]),
        (b, pb, ring_b): (usize, Pose, &[Point]),
    ) -> f64 {
        if self.pair_apart((a, pa), (b, pb)) || !self.collide(ring_a, ring_b) {
            return 0.0;
        }
        let (oa, ob) = (self.oriented(a, pa), self.oriented(b, pb));
        let (sa, sb) = (self.shape(a), self.shape(b));
        let eps = DECAY * sa.diameter.max(sb.diameter);
        let offset = (pa.t.0 - pb.t.0, pa.t.1 - pb.t.1);
        let mut sum = 0.0;
        for &(ca, ra) in &oa.poles {
            for &(cb, rb) in &ob.poles {
                let distance = (ca.0 - cb.0 + offset.0).hypot(ca.1 - cb.1 + offset.1);
                let depth = ra + rb - distance;
                let depth = if depth > eps {
                    depth
                } else {
                    eps * eps / (2.0 * eps - depth)
                };
                sum += depth * 2.0 * ra.min(rb);
            }
        }
        sum.sqrt() * (sa.size * sb.size).sqrt()
    }
}

/// A position under evaluation: `cost` sums the pieces before `next`, so it is
/// a lower bound until none are left.
#[derive(Debug, Clone, Copy)]
struct Candidate {
    pose: Pose,
    cost: f64,
    next: usize,
}

impl Candidate {
    fn new(pose: Pose) -> Self {
        Self {
            pose,
            cost: 0.0,
            next: 0,
        }
    }
}

/// Overlaps of every pair, symmetric, row-major.
struct Pairs {
    n: usize,
    values: Vec<f64>,
}

impl Pairs {
    fn row(&self, piece: usize) -> &[f64] {
        &self.values[piece * self.n..(piece + 1) * self.n]
    }

    fn total(&self) -> f64 {
        (0..self.n)
            .flat_map(|a| &self.row(a)[a + 1..])
            .fold(0.0, |sum, v| sum + v)
    }
}

/// When a run must end, whatever it has found.
pub(crate) struct Limits<'a> {
    clock: Timer,
    time_limit_ms: u64,
    max_iterations: u64,
    stagnation_limit: Option<u64>,
    cancelled: &'a AtomicBool,
}

impl Limits<'_> {
    pub(crate) fn interrupted(&self) -> Option<StopReason> {
        if self.cancelled.load(Ordering::Relaxed) {
            Some(StopReason::Cancelled)
        } else if self.clock.elapsed_ms() >= self.time_limit_ms {
            Some(StopReason::TimeLimit)
        } else {
            None
        }
    }

    fn check(&self) -> Result<(), StopReason> {
        self.interrupted().map_or(Ok(()), Err)
    }

    /// As [`Self::interrupted`], or the rounds have run out: `iterations` in
    /// all, `stalled` of them since the last shorter layout.
    fn spent(&self, iterations: u64, stalled: u64) -> Option<StopReason> {
        if let Some(reason) = self.interrupted() {
            Some(reason)
        } else if iterations >= self.max_iterations {
            Some(StopReason::IterationLimit)
        } else if self.stagnation_limit.is_some_and(|l| l > 0 && stalled >= l) {
            Some(StopReason::NoImprovement)
        } else {
            None
        }
    }
}

struct Search<'a> {
    strip: Strip,
    limits: Limits<'a>,
    poses: Vec<Pose>,
    rings: Vec<Vec<Point>>,
    weights: Vec<f64>,
    rng: StdRng,
    iterations: u64,
    /// The round that found the shortest layout so far, and its fitness: the
    /// share of the strip it leaves empty.
    improved_at: u64,
    fitness: f64,
    progress: Option<&'a ProgressCallback>,
    scratch: Vec<Point>,
}

/// How a separation ended.
enum Separated {
    Yes,
    No,
    Interrupted(StopReason),
}

impl Search<'_> {
    fn report(&self, running: bool) {
        if let Some(callback) = self.progress {
            callback(ProgressInfo::search_step(
                "Separation",
                self.iterations,
                self.limits.max_iterations,
                self.fitness,
                self.limits.clock.elapsed_ms(),
                running,
            ));
        }
    }

    fn set_poses(&mut self, poses: &[Pose]) {
        self.poses.clear();
        self.poses.extend_from_slice(poses);
        for (i, &pose) in poses.iter().enumerate() {
            let oriented = self.strip.oriented(i, pose);
            oriented.placed_at(pose.t, &mut self.rings[i]);
        }
    }

    fn pairs(&self) -> Pairs {
        let n = self.poses.len();
        let mut pairs = Pairs {
            n,
            values: vec![0.0; n * n],
        };
        self.measure_pairs(&mut pairs, |_, _| true);
        pairs
    }

    /// Measures again the pairs of pieces `of` picks, the lower index first.
    fn measure_pairs(&self, pairs: &mut Pairs, of: impl Fn(usize, usize) -> bool) {
        let n = pairs.n;
        for a in 0..n {
            for b in (a + 1..n).filter(|&b| of(a, b)) {
                let v = self.strip.overlap(
                    (a, self.poses[a], &self.rings[a]),
                    (b, self.poses[b], &self.rings[b]),
                );
                pairs.values[a * n + b] = v;
                pairs.values[b * n + a] = v;
            }
        }
    }

    /// The weighted overlap the piece would have at `pose`, or `None` as soon
    /// as it is known to reach `limit`: the terms are never negative, so a sum
    /// over some of the other pieces is a lower bound.
    fn cost_below(&mut self, piece: usize, pose: Pose, limit: f64) -> Option<f64> {
        let mut candidate = Candidate::new(pose);
        while candidate.cost < limit {
            if !self.extend(piece, &mut candidate) {
                return Some(candidate.cost);
            }
        }
        None
    }

    /// Adds the next term that is not 0 to the candidate's cost; `false` when
    /// there is none left, so that the cost is the whole sum.
    fn extend(&mut self, piece: usize, candidate: &mut Candidate) -> bool {
        let n = self.poses.len();
        let pose = candidate.pose;
        let oriented = self.strip.oriented(piece, pose);
        let mut ring_ready = false;
        while candidate.next < n {
            let other = candidate.next;
            candidate.next += 1;
            if other == piece
                || self
                    .strip
                    .pair_apart((piece, pose), (other, self.poses[other]))
            {
                continue;
            }
            if !ring_ready {
                oriented.placed_at(pose.t, &mut self.scratch);
                ring_ready = true;
            }
            let overlap = self.strip.overlap(
                (piece, pose, &self.scratch),
                (other, self.poses[other], &self.rings[other]),
            );
            if overlap > 0.0 {
                candidate.cost += self.weights[piece * n + other] * overlap;
                return true;
            }
        }
        false
    }

    /// A position drawn over all sheets, in an orientation that fits.
    fn anywhere(&mut self, piece: usize, pose: Pose) -> Pose {
        let fitting: Vec<usize> = (0..self.strip.shape(piece).orientations.len())
            .filter(|&o| self.strip.bounds(piece, o).is_some())
            .collect();
        let sheet = self.draw_sheet();
        let Some(&orientation) = fitting.choose(&mut self.rng) else {
            return Pose { sheet, ..pose };
        };
        let (lo, hi) = self
            .strip
            .bounds(piece, orientation)
            .expect("chosen for it");
        Pose {
            sheet,
            orientation,
            t: (self.draw(lo.0, hi.0), self.draw(lo.1, hi.1)),
        }
    }

    fn draw_sheet(&mut self) -> usize {
        match self.strip.sheets {
            1 => 0,
            sheets => self.rng.random_range(0..sheets),
        }
    }

    fn draw(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.rng.random::<f64>()
    }

    /// The position where the piece overlaps least among those drawn over the
    /// strip and near its own, the best of them refined.
    ///
    /// # Errors
    /// Why the run must end, if it must before the position is found: among
    /// many pieces one search takes long enough to overrun a short limit.
    fn reposition(&mut self, piece: usize) -> Result<Pose, StopReason> {
        let current = self.poses[piece];
        let shape = self.strip.shape(piece);
        let (orientations, diameter) = (shape.orientations.len(), shape.diameter);
        let mut drawn = vec![Candidate::new(current)];
        for _ in 0..SAMPLES_ANYWHERE * self.strip.sheets.min(SHEETS_SAMPLED) {
            self.limits.check()?;
            let sheet = self.draw_sheet();
            let orientation = self.rng.random_range(0..orientations);
            if let Some((lo, hi)) = self.strip.bounds(piece, orientation) {
                let t = (self.draw(lo.0, hi.0), self.draw(lo.1, hi.1));
                let pose = Pose {
                    sheet,
                    orientation,
                    t,
                };
                drawn.push(Candidate::new(pose));
            }
        }
        if let Some((lo, hi)) = self.strip.bounds(piece, current.orientation) {
            let reach = NEAR * diameter;
            for _ in 0..SAMPLES_NEAR {
                self.limits.check()?;
                let t = (
                    (current.t.0 + self.draw(-reach, reach)).clamp(lo.0, hi.0),
                    (current.t.1 + self.draw(-reach, reach)).clamp(lo.1, hi.1),
                );
                let pose = Pose { t, ..current };
                drawn.push(Candidate::new(pose));
            }
        }
        // The best come out in order without measuring the rest to the end: of
        // the lower bounds the least is extended, and once it is a whole sum no
        // other position can cost less. Equal costs keep the order drawn.
        let mut chosen: Vec<(f64, Pose)> = Vec::with_capacity(REFINED);
        while chosen.len() < REFINED {
            self.limits.check()?;
            let Some(least) =
                (0..drawn.len()).min_by(|&a, &b| drawn[a].cost.total_cmp(&drawn[b].cost))
            else {
                break;
            };
            if self.extend(piece, &mut drawn[least]) {
                continue;
            }
            let Candidate { pose, cost, .. } = drawn.remove(least);
            let distinct = chosen.iter().all(|(_, c)| {
                c.sheet != pose.sheet
                    || c.orientation != pose.orientation
                    || (c.t.0 - pose.t.0).hypot(c.t.1 - pose.t.1) > FIRST_STEP * diameter
            });
            if distinct {
                chosen.push((cost, pose));
            }
        }
        let mut best = chosen[0];
        for (cost, pose) in chosen {
            let refined = self.refine(piece, cost, pose, diameter)?;
            if refined.0 < best.0 {
                best = refined;
            }
        }
        Ok(best.1)
    }

    /// Coordinate descent with a halving step.
    fn refine(
        &mut self,
        piece: usize,
        cost: f64,
        pose: Pose,
        diameter: f64,
    ) -> Result<(f64, Pose), StopReason> {
        let (mut cost, mut pose) = (cost, pose);
        let Some((lo, hi)) = self.strip.bounds(piece, pose.orientation) else {
            return Ok((cost, pose));
        };
        let mut step = FIRST_STEP * diameter;
        while cost > 0.0 && step > LAST_STEP * diameter {
            self.limits.check()?;
            let mut improved = false;
            for (dx, dy) in [(step, 0.0), (-step, 0.0), (0.0, step), (0.0, -step)] {
                let t = (
                    (pose.t.0 + dx).clamp(lo.0, hi.0),
                    (pose.t.1 + dy).clamp(lo.1, hi.1),
                );
                if t == pose.t {
                    continue;
                }
                let candidate = Pose { t, ..pose };
                if let Some(less) = self.cost_below(piece, candidate, cost) {
                    (cost, pose, improved) = (less, candidate, true);
                }
            }
            if !improved {
                step /= 2.0;
            }
        }
        Ok((cost, pose))
    }

    /// One round: every overlapping piece is repositioned once, in a random
    /// order. `pairs` holds the overlaps before it and after it.
    fn round(&mut self, pairs: &mut Pairs) -> Result<(), StopReason> {
        let mut overlapping: Vec<usize> = (0..self.poses.len())
            .filter(|&i| pairs.row(i).iter().any(|&v| v > 0.0))
            .collect();
        overlapping.shuffle(&mut self.rng);
        let mut moved = vec![false; self.poses.len()];
        for piece in overlapping {
            let pose = self.reposition(piece)?;
            moved[piece] = pose != self.poses[piece];
            self.poses[piece] = pose;
            self.strip
                .oriented(piece, pose)
                .placed_at(pose.t, &mut self.rings[piece]);
        }
        self.measure_pairs(pairs, |a, b| moved[a] || moved[b]);
        Ok(())
    }

    fn update_weights(&mut self, pairs: &Pairs) {
        let most = pairs.values.iter().fold(0.0_f64, |m, &v| m.max(v));
        for (weight, &overlap) in self.weights.iter_mut().zip(&pairs.values) {
            let factor = if overlap > 0.0 {
                WEIGHT_UP_LEAST
                    + (WEIGHT_UP_MOST - WEIGHT_UP_LEAST) * (overlap / most.max(f64::MIN_POSITIVE))
            } else {
                WEIGHT_DOWN
            };
            *weight = (*weight * factor).max(1.0);
        }
    }

    /// Moves the pieces from `poses` until none overlap; `poses` then holds
    /// the layout.
    fn separate(&mut self, poses: &mut Vec<Pose>) -> Separated {
        self.weights.fill(1.0);
        self.set_poses(poses);
        let mut pairs = self.pairs();
        let mut least = pairs.total();
        let mut strikes = 0;
        while least > 0.0 {
            if strikes == STRIKES {
                return Separated::No;
            }
            self.set_poses(poses);
            pairs = self.pairs();
            let (mut stale, mut improved) = (0, false);
            while stale < STALE_ROUNDS && least > 0.0 {
                let stalled = self.iterations - self.improved_at;
                if let Some(reason) = self.limits.spent(self.iterations, stalled) {
                    return Separated::Interrupted(reason);
                }
                if let Err(reason) = self.round(&mut pairs) {
                    return Separated::Interrupted(reason);
                }
                self.iterations += 1;
                self.report(true);
                self.update_weights(&pairs);
                stale += 1;
                let total = pairs.total();
                if total < least {
                    least = total;
                    poses.clone_from(&self.poses);
                    (stale, improved) = (0, true);
                }
            }
            strikes = if improved { 0 } else { strikes + 1 };
        }
        Separated::Yes
    }

    /// `poses` with every piece that sticks out of the strip pulled back in,
    /// turned to an orientation that fits when its own no longer does.
    fn pulled_in(&self, poses: &[Pose]) -> Vec<Pose> {
        poses
            .iter()
            .enumerate()
            .map(|(i, &pose)| {
                let all = self.strip.shape(i).orientations.len();
                std::iter::once(pose.orientation)
                    .chain(0..all)
                    .find_map(|o| self.strip.bounds(i, o).map(|b| (o, b)))
                    .map_or(pose, |(orientation, (lo, hi))| Pose {
                        sheet: pose.sheet,
                        orientation,
                        t: (pose.t.0.clamp(lo.0, hi.0), pose.t.1.clamp(lo.1, hi.1)),
                    })
            })
            .collect()
    }
}

/// Shortens `start`, a layout of every piece on one sheet, for as long as
/// `settings` allow. The result is `start` itself when no shorter layout is
/// found, or when it leaves a piece out: a layout has a length to shorten only
/// when it holds everything.
pub(crate) fn run_separation(
    geometries: &[Geometry2D],
    boundary: &Boundary2D,
    config: &Config,
    settings: &SeparationConfig,
    start: SolveResult<f64>,
    cancelled: &Arc<AtomicBool>,
    progress: Option<&ProgressCallback>,
) -> SolveResult<f64> {
    let limits = Limits::new(settings, cancelled);
    let (b_min, b_max) = boundary.aabb();
    let margin = config.margin;
    let across = [b_min[0], b_min[1], b_max[0], b_max[1]]
        .into_iter()
        .filter(|v| v.abs() < 1e12)
        .fold(0.0_f64, |m, v| m.max(v.abs()));
    let pieces: Vec<(usize, usize)> = geometries
        .iter()
        .enumerate()
        .flat_map(|(g, geometry)| (0..geometry.quantity()).map(move |k| (g, k)))
        .collect();
    // The start may have used the whole limit: then there is nothing to add.
    let shapes = match geometries
        .iter()
        .map(|g| Shape::new(g, config.spacing, &limits))
        .collect()
    {
        Ok(shapes) => shapes,
        Err(stop_reason) => {
            return SolveResult {
                strategy: Some("Separation".to_string()),
                iterations: Some(0),
                stop_reason,
                ..start
            }
        }
    };
    let mut strip = Strip {
        sheets: 1,
        shape_of: pieces.iter().map(|&(g, _)| g).collect(),
        shapes,
        spacing: config.spacing,
        tolerance: 1e-9 * across,
        axis: PackingAxis::of(boundary),
        lo: (b_min[0] + margin, b_min[1] + margin),
        hi: (b_max[0] - margin, b_max[1] - margin),
    };
    let Some(mut best) = poses_of(&strip, geometries, &pieces, &start) else {
        return SolveResult {
            strategy: Some("Separation".to_string()),
            ..start
        };
    };

    let n = pieces.len();
    let least_end = strip.least_end(geometries);
    let mut best_end = strip.end_of(&best);
    let piece_area: f64 = geometries
        .iter()
        .map(|g| g.measure() * g.quantity() as f64)
        .sum();
    // Density as `layout_density` counts it: from the boundary's own edge.
    let (_, frame_start, frame_width) = crate::placement_utils::strip_frame(boundary);
    let density = |end: f64| (piece_area / ((end - frame_start) * frame_width)).min(1.0);
    let reached = |end: f64| settings.target_density.is_some_and(|t| density(end) >= t);

    strip.set_end(best_end);
    let mut search = Search {
        strip,
        limits,
        poses: best.clone(),
        rings: vec![Vec::new(); n],
        weights: vec![1.0; n * n],
        rng: settings.rng(),
        iterations: 0,
        improved_at: 0,
        fitness: 0.0,
        progress,
        scratch: Vec::new(),
    };
    let mut share = SHRINK;
    let stop_reason = loop {
        search.fitness = 1.0 - density(best_end);
        if reached(best_end) {
            break StopReason::TargetReached;
        }
        if best_end <= least_end * (1.0 + 1e-9) {
            break StopReason::NoImprovement;
        }
        let length = best_end - search.strip.start();
        search
            .strip
            .set_end((best_end - share * length).max(least_end));
        let mut poses = search.pulled_in(&best);
        match search.separate(&mut poses) {
            Separated::Yes => {
                let end = search.strip.end_of(&poses);
                if end >= best_end {
                    break StopReason::NoImprovement;
                }
                (best, best_end) = (poses, end);
                search.improved_at = search.iterations;
            }
            Separated::Interrupted(reason) => break reason,
            Separated::No if share / 2.0 >= LEAST_SHRINK => share /= 2.0,
            Separated::No if settings.stagnation_limit == Some(0) => share = SHRINK,
            Separated::No => break StopReason::NoImprovement,
        }
    };
    search.fitness = 1.0 - density(best_end);
    search.report(false);

    let mut result = SolveResult::new();
    result.placements = pieces
        .iter()
        .zip(&best)
        .enumerate()
        .map(|(i, (&(g, instance), &pose))| {
            let oriented = search.strip.oriented(i, pose);
            Placement::new_2d(
                geometries[g].id().to_string(),
                instance,
                pose.t.0,
                pose.t.1,
                oriented.rotation,
            )
            .with_mirrored(oriented.mirrored)
        })
        .collect();
    result.boundaries_used = 1;
    result.utilization = piece_area / boundary.measure();
    result.computation_time_ms = search.limits.clock.elapsed_ms();
    result.iterations = Some(search.iterations);
    result.stop_reason = stop_reason;
    result.best_fitness = Some(search.fitness);
    result.strategy = Some("Separation".to_string());
    result
}

impl<'a> Limits<'a> {
    pub(crate) fn new(settings: &SeparationConfig, cancelled: &'a AtomicBool) -> Self {
        Self {
            clock: Timer::now(),
            time_limit_ms: settings.time_limit_ms,
            max_iterations: settings.max_iterations,
            stagnation_limit: settings.stagnation_limit,
            cancelled,
        }
    }
}

/// A layout over several sheets and how the search for it ended. Placements
/// are in their own sheet's frame, the sheet in `boundary_index`.
pub(crate) struct SheetLayout {
    pub(crate) placements: Vec<Placement<f64>>,
    pub(crate) sheets: usize,
    pub(crate) iterations: u64,
    pub(crate) stop_reason: StopReason,
}

/// Takes `start` to fewer sheets for as long as `settings` allow, whatever it
/// leaves unplaced aside. The result is `start` itself when no layout on fewer
/// sheets is found.
pub(crate) fn separate_sheets(
    geometries: &[Geometry2D],
    boundary: &Boundary2D,
    config: &Config,
    settings: &SeparationConfig,
    start: SheetLayout,
    limits: Limits,
    rng: StdRng,
    progress: Option<&ProgressCallback>,
) -> SheetLayout {
    let ended = |stop_reason| SheetLayout {
        stop_reason,
        placements: start.placements.clone(),
        ..start
    };
    let (b_min, b_max) = boundary.aabb();
    let margin = config.margin;
    let across = [b_min[0], b_min[1], b_max[0], b_max[1]]
        .into_iter()
        .fold(0.0_f64, |m, v| m.max(v.abs()));
    let shapes: Vec<Shape> = match geometries
        .iter()
        .map(|g| Shape::new(g, config.spacing, &limits))
        .collect()
    {
        Ok(shapes) => shapes,
        Err(stop_reason) => return ended(stop_reason),
    };
    let index: HashMap<&str, usize> = geometries
        .iter()
        .enumerate()
        .map(|(g, geometry)| (geometry.id().as_str(), g))
        .collect();
    let pieces: Option<Vec<(usize, Pose)>> = start
        .placements
        .iter()
        .map(|p| {
            let g = *index.get(p.geometry_id.as_str())?;
            Some((g, shapes[g].pose_of(p, p.boundary_index)?))
        })
        .collect();
    let Some(pieces) = pieces else {
        return ended(start.stop_reason);
    };
    let (shape_of, mut best): (Vec<usize>, Vec<Pose>) = pieces.into_iter().unzip();
    let n = best.len();
    let areas: Vec<f64> = shape_of.iter().map(|&g| geometries[g].measure()).collect();
    let piece_area: f64 = areas.iter().sum();
    let sheet_area = boundary.measure();
    let usable = (b_max[0] - b_min[0] - 2.0 * margin) * (b_max[1] - b_min[1] - 2.0 * margin);
    let least = ((piece_area / usable - 1e-9).ceil() as usize).max(1);

    let mut search = Search {
        strip: Strip {
            sheets: start.sheets,
            shape_of,
            shapes,
            spacing: config.spacing,
            tolerance: 1e-9 * across,
            axis: PackingAxis::of(boundary),
            lo: (b_min[0] + margin, b_min[1] + margin),
            hi: (b_max[0] - margin, b_max[1] - margin),
        },
        limits,
        poses: best.clone(),
        rings: vec![Vec::new(); n],
        weights: vec![1.0; n * n],
        rng,
        iterations: start.iterations,
        improved_at: start.iterations,
        fitness: 0.0,
        progress,
        scratch: Vec::new(),
    };
    let mut sheets = start.sheets;
    let mut failed = 0;
    let stop_reason = loop {
        let density = piece_area / (sheets as f64 * sheet_area);
        search.fitness = 1.0 - density;
        if settings.target_density.is_some_and(|t| density >= t) {
            break StopReason::TargetReached;
        }
        if sheets <= least || (failed == sheets && settings.stagnation_limit != Some(0)) {
            break StopReason::NoImprovement;
        }
        // The emptiest sheet goes first; when its pieces found no room, the next.
        let mut filled = vec![0.0; sheets];
        for (pose, area) in best.iter().zip(&areas) {
            filled[pose.sheet] += area;
        }
        let mut order: Vec<usize> = (0..sheets).collect();
        order.sort_by(|&a, &b| filled[a].total_cmp(&filled[b]));
        let gone = order[failed % sheets];
        search.strip.sheets = sheets - 1;
        let mut poses = best.clone();
        for (piece, pose) in poses.iter_mut().enumerate() {
            if pose.sheet == gone {
                *pose = search.anywhere(piece, *pose);
            } else if pose.sheet > gone {
                pose.sheet -= 1;
            }
        }
        match search.separate(&mut poses) {
            Separated::Yes => {
                (best, sheets, failed) = (poses, sheets - 1, 0);
                search.improved_at = search.iterations;
            }
            Separated::Interrupted(reason) => break reason,
            Separated::No => failed += 1,
        }
    };
    search.report(false);

    let placements = start
        .placements
        .iter()
        .zip(&best)
        .enumerate()
        .map(|(i, (placed, &pose))| {
            let oriented = search.strip.oriented(i, pose);
            let mut placement = Placement::new_2d(
                placed.geometry_id.clone(),
                placed.instance,
                pose.t.0,
                pose.t.1,
                oriented.rotation,
            )
            .with_mirrored(oriented.mirrored);
            placement.boundary_index = pose.sheet;
            placement
        })
        .collect();
    SheetLayout {
        placements,
        sheets,
        iterations: search.iterations,
        stop_reason,
    }
}

/// The pose of each of `pieces` in `layout`; `None` when it does not hold every
/// piece on its first sheet.
fn poses_of(
    strip: &Strip,
    geometries: &[Geometry2D],
    pieces: &[(usize, usize)],
    layout: &SolveResult<f64>,
) -> Option<Vec<Pose>> {
    let placed: HashMap<(&str, usize), &Placement<f64>> = layout
        .placements
        .iter()
        .filter(|p| p.boundary_index == 0)
        .map(|p| ((p.geometry_id.as_str(), p.instance), p))
        .collect();
    pieces
        .iter()
        .enumerate()
        .map(|(i, &(g, instance))| {
            let placement = placed.get(&(geometries[g].id().as_str(), instance))?;
            strip.shape(i).pose_of(placement, 0)
        })
        .collect()
}
