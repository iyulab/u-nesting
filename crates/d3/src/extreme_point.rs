//! Extreme Point heuristic for 3D bin packing.
//!
//! This module implements the Extreme Point (EP) heuristic for 3D bin packing,
//! which is more efficient than simple layer-based packing for many real-world
//! scenarios.
//!
//! # Algorithm Overview
//!
//! Extreme Points are positions where a new box could be placed touching at least
//! two surfaces (walls or other boxes). When a box is placed, it generates new
//! extreme points at its corners and edges.
//!
//! # References
//!
//! - Crainic, T. G., Perboli, G., & Tadei, R. (2008). Extreme point-based heuristics
//!   for three-dimensional bin packing.

use crate::boundary::Boundary3D;
use crate::geometry::Geometry3D;
use crate::support::{is_supported, required_base, vertical_spacing, Extent};
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use u_nesting_core::geom::nalgebra_types::NaVector3 as Vector3;
use u_nesting_core::geometry::{Boundary, Geometry};

/// A 3D point representing a candidate placement position (a box's min corner).
///
/// An extreme point only carries its position. Whether a box actually fits there is
/// decided exactly against the container bounds and the placed boxes at placement time
/// (see `ExtremePointSet::fits_at`). A previous design precomputed per-axis "residual"
/// free space and gated EPs on it; that approximation under-counted space for boxes
/// placed flush against each other and discarded valid EPs, stalling the pack.
#[derive(Debug, Clone, Copy)]
pub struct ExtremePoint {
    /// Position (x, y, z) — the box min corner this point represents.
    pub position: Vector3<f64>,
}

impl ExtremePoint {
    /// Creates a new extreme point at the given position.
    pub fn new(x: f64, y: f64, z: f64) -> Self {
        Self {
            position: Vector3::new(x, y, z),
        }
    }

    /// Returns the position as a tuple.
    pub fn pos(&self) -> (f64, f64, f64) {
        (self.position.x, self.position.y, self.position.z)
    }
}

impl PartialEq for ExtremePoint {
    fn eq(&self, other: &Self) -> bool {
        (self.position - other.position).norm() < 1e-9
    }
}

impl Eq for ExtremePoint {}

/// Wrapper for BinaryHeap ordering (min-heap by z, then y, then x).
#[derive(Debug, Clone)]
struct OrderedEP(ExtremePoint);

impl PartialEq for OrderedEP {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}

impl Eq for OrderedEP {}

impl PartialOrd for OrderedEP {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for OrderedEP {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap: prefer lower z, then lower y, then lower x (reversed for BinaryHeap)
        let z_cmp = other
            .0
            .position
            .z
            .partial_cmp(&self.0.position.z)
            .unwrap_or(Ordering::Equal);
        if z_cmp != Ordering::Equal {
            return z_cmp;
        }

        let y_cmp = other
            .0
            .position
            .y
            .partial_cmp(&self.0.position.y)
            .unwrap_or(Ordering::Equal);
        if y_cmp != Ordering::Equal {
            return y_cmp;
        }

        other
            .0
            .position
            .x
            .partial_cmp(&self.0.position.x)
            .unwrap_or(Ordering::Equal)
    }
}

/// A placed box in the container.
#[derive(Debug, Clone)]
pub struct PlacedBox {
    /// Geometry ID.
    pub id: String,
    /// Instance number.
    pub instance: usize,
    /// Position (min corner).
    pub position: Vector3<f64>,
    /// Dimensions after orientation applied.
    pub dimensions: Vector3<f64>,
    /// Mass of the box.
    pub mass: Option<f64>,
}

impl PlacedBox {
    /// Returns the max corner of the box.
    pub fn max_corner(&self) -> Vector3<f64> {
        self.position + self.dimensions
    }

    fn extent(&self) -> Extent {
        (self.position.into(), self.max_corner().into())
    }

    /// Checks if this box overlaps with another box.
    pub fn overlaps(&self, other: &PlacedBox) -> bool {
        let self_max = self.max_corner();
        let other_max = other.max_corner();

        // Check for non-overlap in each dimension
        let no_overlap_x =
            self.position.x >= other_max.x - 1e-9 || other.position.x >= self_max.x - 1e-9;
        let no_overlap_y =
            self.position.y >= other_max.y - 1e-9 || other.position.y >= self_max.y - 1e-9;
        let no_overlap_z =
            self.position.z >= other_max.z - 1e-9 || other.position.z >= self_max.z - 1e-9;

        !(no_overlap_x || no_overlap_y || no_overlap_z)
    }
}

/// Extreme Point Set manager.
pub struct ExtremePointSet {
    /// Priority queue of extreme points (min-heap by z, y, x).
    points: BinaryHeap<OrderedEP>,
    /// Container dimensions.
    container: Vector3<f64>,
    /// Placed boxes.
    placed: Vec<PlacedBox>,
    /// Spacing between boxes side by side.
    spacing: f64,
    /// Spacing between a box and the one above it: none where boxes must
    /// rest on each other.
    vertical_spacing: f64,
    /// The share of its base a box must have under it, where one is asked.
    base: Option<f64>,
    /// Margin from container walls.
    margin: f64,
}

impl ExtremePointSet {
    /// Creates a new extreme point set for a container.
    pub fn new(boundary: &Boundary3D, margin: f64, spacing: f64) -> Self {
        let container = Vector3::new(boundary.width(), boundary.depth(), boundary.height());

        let mut eps = Self {
            points: BinaryHeap::new(),
            container,
            placed: Vec::new(),
            spacing,
            vertical_spacing: vertical_spacing(boundary, spacing),
            base: required_base(boundary),
            margin,
        };

        // Initial extreme point at the back-bottom-left corner (with margin).
        eps.points
            .push(OrderedEP(ExtremePoint::new(margin, margin, margin)));

        eps
    }

    /// Returns the number of extreme points.
    pub fn len(&self) -> usize {
        self.points.len()
    }

    /// Returns true if empty.
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// Returns the number of placed boxes.
    pub fn placed_count(&self) -> usize {
        self.placed.len()
    }

    /// Returns total placed volume.
    pub fn total_volume(&self) -> f64 {
        self.placed
            .iter()
            .map(|b| b.dimensions.x * b.dimensions.y * b.dimensions.z)
            .sum()
    }

    /// Returns total placed mass.
    pub fn total_mass(&self) -> f64 {
        self.placed.iter().filter_map(|b| b.mass).sum()
    }

    /// Returns the placed boxes.
    pub fn placed_boxes(&self) -> &[PlacedBox] {
        &self.placed
    }

    /// Tries to place a box, returns the placement position if successful.
    pub fn try_place(
        &mut self,
        geom: &Geometry3D,
        instance: usize,
        orientation: usize,
    ) -> Option<Vector3<f64>> {
        let dims = geom.dimensions_for_orientation(orientation);

        // Collect all current EPs (popped in min z,y,x order — bottom-left-back first).
        let mut candidates: Vec<ExtremePoint> = Vec::new();
        while let Some(OrderedEP(ep)) = self.points.pop() {
            candidates.push(ep);
        }

        // Choose the first EP where the box fits exactly: inside the container (with
        // margin), at least `spacing` from every placed box, and carried if the container
        // asks for support. The orientation, and therefore `dims`, is fixed by the
        // caller's loop.
        let best_ep_idx = candidates
            .iter()
            .position(|ep| self.fits_at(ep.position, dims) && self.carries(ep.position, dims));

        // Restore non-used EPs
        let result = if let Some(idx) = best_ep_idx {
            let chosen_ep = candidates.remove(idx);

            // Place the box
            let placed_box = PlacedBox {
                id: geom.id().clone(),
                instance,
                position: chosen_ep.position,
                dimensions: dims,
                mass: geom.mass(),
            };

            // Generate new extreme points
            self.generate_new_eps(&placed_box);

            let position = chosen_ep.position;
            self.placed.push(placed_box);

            Some(position)
        } else {
            None
        };

        // Return remaining candidates to the heap
        for ep in candidates {
            self.points.push(OrderedEP(ep));
        }

        result
    }

    /// Generates new extreme points after placing a box.
    ///
    /// Each placed box exposes three new candidate corners — one `spacing` past each of
    /// its +X, +Y and +Z faces, anchored at the box's own min coordinates on the other two axes.
    /// `add_ep_if_valid` drops any that fall outside the container or land strictly
    /// inside an existing box; whether a future box actually fits is decided later by
    /// [`Self::fits_at`], so no per-axis free-space estimate is needed here.
    fn generate_new_eps(&mut self, placed: &PlacedBox) {
        // A neighbour must start `spacing` past a face, so that is where the new
        // corner goes; a corner flush with the face would always fail `fits_at`.
        let past =
            placed.max_corner() + Vector3::new(self.spacing, self.spacing, self.vertical_spacing);
        let container_max = self.container - Vector3::new(self.margin, self.margin, self.margin);

        if past.x < container_max.x - 1e-9 {
            self.add_ep_if_valid(ExtremePoint::new(
                past.x,
                placed.position.y,
                placed.position.z,
            ));
            self.add_lowered(past.x, placed.position.y, placed.position.z);
        }
        if past.y < container_max.y - 1e-9 {
            self.add_ep_if_valid(ExtremePoint::new(
                placed.position.x,
                past.y,
                placed.position.z,
            ));
            self.add_lowered(placed.position.x, past.y, placed.position.z);
        }
        if past.z < container_max.z - 1e-9 {
            self.add_ep_if_valid(ExtremePoint::new(
                placed.position.x,
                placed.position.y,
                past.z,
            ));
        }
    }

    /// Where boxes must rest, a corner beside a raised box hangs in the air:
    /// adds the point below it, on the highest top under `(x, y)` or the floor.
    fn add_lowered(&mut self, x: f64, y: f64, z: f64) {
        if self.base.is_none() {
            return;
        }
        let below = self
            .placed
            .iter()
            .filter(|b| {
                let max = b.max_corner();
                b.position.x <= x + 1e-9
                    && x < max.x - 1e-9
                    && b.position.y <= y + 1e-9
                    && y < max.y - 1e-9
                    && max.z <= z + 1e-9
            })
            .fold(self.margin, |low, b| low.max(b.max_corner().z));
        if below < z - 1e-9 {
            self.add_ep_if_valid(ExtremePoint::new(x, y, below));
        }
    }

    /// Whether a box of `dims` at `pos` is carried as the container asks.
    fn carries(&self, pos: Vector3<f64>, dims: Vector3<f64>) -> bool {
        self.base.is_none_or(|base| {
            is_supported(
                base,
                self.margin,
                pos.into(),
                dims.into(),
                self.placed.iter().map(PlacedBox::extent),
            )
        })
    }

    /// The points a finished packing leaves, for [`Self::only_unsupported`]:
    /// those where a box as small as `least` on every axis fits.
    pub(crate) fn of_packing(
        boundary: &Boundary3D,
        margin: f64,
        spacing: f64,
        mut boxes: Vec<PlacedBox>,
        least: Vector3<f64>,
    ) -> Self {
        boxes.sort_by(|a, b| a.position.z.total_cmp(&b.position.z));
        let mut set = Self::new(boundary, margin, spacing);
        for placed in boxes {
            set.generate_new_eps(&placed);
            set.placed.push(placed);
        }
        let mut points: Vec<[f64; 3]> = set.points.drain().map(|p| p.0.position.into()).collect();
        points.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
        points.dedup();
        for [x, y, z] in points {
            if set.fits_at(Vector3::new(x, y, z), least) {
                set.points.push(OrderedEP(ExtremePoint::new(x, y, z)));
            }
        }
        set
    }

    /// Whether `geom` still has a place among the points, but none that
    /// carries it.
    pub(crate) fn only_unsupported(&self, geom: &Geometry3D) -> bool {
        let mut room = false;
        for orientation in 0..geom.allowed_orientations().len() {
            let dims = geom.dimensions_for_orientation(orientation);
            for OrderedEP(ep) in &self.points {
                if self.fits_at(ep.position, dims) {
                    if self.carries(ep.position, dims) {
                        return false;
                    }
                    room = true;
                }
            }
        }
        room
    }

    /// Exact feasibility test for placing a box of `dims` with its min corner at `pos`.
    ///
    /// The box must lie within the container (respecting `margin`) and stay at least
    /// `spacing` away from every placed box. Two AABBs are `spacing` apart when they are
    /// separated along at least one axis by that gap, which for `spacing == 0` reduces to
    /// "may touch but not overlap". Where boxes must rest on each other the vertical gap
    /// is zero.
    fn fits_at(&self, pos: Vector3<f64>, dims: Vector3<f64>) -> bool {
        const EPS: f64 = 1e-9;
        let max = pos + dims;
        let m = self.margin;

        // Inside the container (with margin on every wall).
        if pos.x < m - EPS || pos.y < m - EPS || pos.z < m - EPS {
            return false;
        }
        if max.x > self.container.x - m + EPS
            || max.y > self.container.y - m + EPS
            || max.z > self.container.z - m + EPS
        {
            return false;
        }

        // At least `spacing` from every placed box (separated on at least one axis).
        let s = self.spacing;
        let sz = self.vertical_spacing;
        for b in &self.placed {
            let bmax = b.max_corner();
            let separated = pos.x >= bmax.x + s - EPS
                || max.x <= b.position.x - s + EPS
                || pos.y >= bmax.y + s - EPS
                || max.y <= b.position.y - s + EPS
                || pos.z >= bmax.z + sz - EPS
                || max.z <= b.position.z - sz + EPS;
            if !separated {
                return false;
            }
        }

        true
    }

    /// Adds an EP if it's valid and not dominated by existing EPs.
    fn add_ep_if_valid(&mut self, ep: ExtremePoint) {
        // Check bounds
        let container_max = self.container - Vector3::new(self.margin, self.margin, self.margin);
        if ep.position.x >= container_max.x - 1e-9
            || ep.position.y >= container_max.y - 1e-9
            || ep.position.z >= container_max.z - 1e-9
        {
            return;
        }

        // Reject only points STRICTLY inside a placed box. The tolerance signs must
        // exclude the faces and corners: an EP that lies exactly on a box face/corner
        // (e.g. the top-right corner of the box just placed) is a *valid* adjacent
        // placement position and must be kept. Using `> min - eps && < max + eps` here
        // treated such boundary points as "inside" and discarded them, starving the EP
        // set so packing stalled far below capacity (4/8 on a perfect-fit instance).
        for placed in &self.placed {
            let max = placed.max_corner();
            if ep.position.x > placed.position.x + 1e-9
                && ep.position.x < max.x - 1e-9
                && ep.position.y > placed.position.y + 1e-9
                && ep.position.y < max.y - 1e-9
                && ep.position.z > placed.position.z + 1e-9
                && ep.position.z < max.z - 1e-9
            {
                return;
            }
        }

        self.points.push(OrderedEP(ep));
    }
}

/// EP selection strategy.
#[derive(Debug, Clone, Copy, Default)]
pub enum EpSelectionStrategy {
    /// Select EP with lowest z, then y, then x (default).
    #[default]
    BottomLeftBack,
    /// Select EP that minimizes wasted space.
    BestFit,
    /// Select first fitting EP.
    FirstFit,
}

/// Result of EP packing: (geometry_id, instance, position, orientation).
pub type EpPlacement = (String, usize, Vector3<f64>, usize);

/// The orders in which a fill may try the orientations of a box: each ranks
/// them by the extent along one axis, then a second, then the third, longest
/// first.
const AXIS_ORDERS: [[usize; 3]; 6] = [
    [0, 1, 2],
    [0, 2, 1],
    [1, 0, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
];

/// The orientations of `geom` in the order `axes` ranks them, one per size.
fn ranked_orientations(geom: &Geometry3D, axes: [usize; 3]) -> Vec<usize> {
    let mut sizes: Vec<(usize, Vector3<f64>)> = Vec::new();
    for o in 0..geom.allowed_orientations().len() {
        let dims = geom.dimensions_for_orientation(o);
        if sizes.iter().all(|(_, d)| *d != dims) {
            sizes.push((o, dims));
        }
    }
    sizes.sort_by(|(_, a), (_, b)| {
        axes.iter()
            .map(|&k| b[k].total_cmp(&a[k]))
            .find(|o| o.is_ne())
            .unwrap_or(Ordering::Equal)
    });
    sizes.into_iter().map(|(o, _)| o).collect()
}

/// Runs EP-based packing, largest box first, and returns the placements and
/// the share of the container they fill. `stop` is asked before each box; once
/// it answers `true` the boxes placed so far are the result.
///
/// A box goes down in the first of its orientations that fits somewhere, so
/// which is tried first decides much of the packing. The container is filled
/// once per order of preference, six at most, and the fill with the most
/// boxes is kept, of those the fullest, of those the first. Boxes that may not
/// be turned are filled once.
pub fn run_ep_packing(
    geometries: &[Geometry3D],
    boundary: &Boundary3D,
    margin: f64,
    spacing: f64,
    max_mass: Option<f64>,
    mut stop: impl FnMut() -> bool,
) -> (Vec<EpPlacement>, f64) {
    let total: usize = geometries.iter().map(Geometry::quantity).sum();
    let mut tried: Vec<Vec<Vec<usize>>> = Vec::new();
    let mut best: (Vec<EpPlacement>, f64) = (Vec::new(), 0.0);
    for axes in AXIS_ORDERS {
        let order: Vec<Vec<usize>> = geometries
            .iter()
            .map(|g| ranked_orientations(g, axes))
            .collect();
        if tried.contains(&order) {
            continue;
        }
        let mut stopped = false;
        let fill = fill_once(
            geometries,
            &order,
            boundary,
            margin,
            spacing,
            max_mass,
            || {
                stopped = stop();
                stopped
            },
        );
        let (boxes, most) = (fill.0.len(), best.0.len());
        if boxes > most || (boxes == most && fill.1 > best.1 + 1e-9) {
            best = fill;
        }
        if stopped || best.0.len() == total {
            break;
        }
        tried.push(order);
    }
    best
}

/// One fill, trying the orientations of each geometry in its `order`.
fn fill_once(
    geometries: &[Geometry3D],
    order: &[Vec<usize>],
    boundary: &Boundary3D,
    margin: f64,
    spacing: f64,
    max_mass: Option<f64>,
    mut stop: impl FnMut() -> bool,
) -> (Vec<EpPlacement>, f64) {
    let mut eps = ExtremePointSet::new(boundary, margin, spacing);
    let mut placements = Vec::new();

    // Sort geometries by volume (largest first) for better packing
    let mut items: Vec<(usize, usize, f64)> = Vec::new();
    for (geom_idx, geom) in geometries.iter().enumerate() {
        for instance in 0..geom.quantity() {
            items.push((geom_idx, instance, geom.measure()));
        }
    }
    items.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(Ordering::Equal));

    for (geom_idx, instance, _) in items {
        // Checked before each box: a cancelled or timed-out run keeps the
        // boxes placed so far and reports the rest as unplaced.
        if stop() {
            break;
        }
        let geom = &geometries[geom_idx];

        // Check mass constraint
        if let (Some(max), Some(item_mass)) = (max_mass, geom.mass()) {
            if eps.total_mass() + item_mass > max {
                continue;
            }
        }

        for &orientation in &order[geom_idx] {
            if let Some(position) = eps.try_place(geom, instance, orientation) {
                placements.push((geom.id().clone(), instance, position, orientation));
                break;
            }
        }
    }

    let utilization = eps.total_volume() / boundary.measure();
    (placements, utilization)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_extreme_point_creation() {
        let ep = ExtremePoint::new(10.0, 20.0, 30.0);
        assert_eq!(ep.pos(), (10.0, 20.0, 30.0));
    }

    #[test]
    fn test_extreme_point_set_initial() {
        let boundary = Boundary3D::new(100.0, 100.0, 100.0);
        let eps = ExtremePointSet::new(&boundary, 0.0, 0.0);

        assert_eq!(eps.len(), 1);
        assert!(!eps.is_empty());
    }

    #[test]
    fn test_ep_packing_single_box() {
        let geometries = vec![Geometry3D::new("B1", 20.0, 20.0, 20.0)];
        let boundary = Boundary3D::new(100.0, 100.0, 100.0);

        let (placements, utilization) =
            run_ep_packing(&geometries, &boundary, 0.0, 0.0, None, || false);

        assert_eq!(placements.len(), 1);
        assert!(utilization > 0.0);
    }

    #[test]
    fn test_ep_packing_multiple_boxes() {
        let geometries = vec![Geometry3D::new("B1", 20.0, 20.0, 20.0).with_quantity(8)];
        let boundary = Boundary3D::new(100.0, 100.0, 100.0);

        let (placements, utilization) =
            run_ep_packing(&geometries, &boundary, 0.0, 0.0, None, || false);

        // Eight 20-cubes fit comfortably in 100^3; a correct EP set places all of them.
        assert_eq!(placements.len(), 8);
        assert!(utilization > 0.05);
    }

    #[test]
    fn a_stop_keeps_the_boxes_placed_so_far() {
        // The time limit and cancellation reach extreme point through `stop`:
        // asked before each box, it ends the run with what is placed.
        let geometries = vec![Geometry3D::new("B1", 20.0, 20.0, 20.0).with_quantity(8)];
        let boundary = Boundary3D::new(100.0, 100.0, 100.0);
        let mut asked = 0;
        let (placements, _) = run_ep_packing(&geometries, &boundary, 0.0, 0.0, None, || {
            asked += 1;
            asked > 3
        });
        assert_eq!(placements.len(), 3);
    }

    #[test]
    fn test_ep_packing_perfect_fill() {
        // Eight 50-cubes tile a 100^3 container exactly (2x2x2). The EP heuristic must
        // place all 8 for 100% utilization. Before the containment-tolerance fix, EPs
        // lying on a placed box's face/corner were discarded as "inside", so the EP set
        // starved and only 4/8 were placed (util 50%). Regression guard for that bug.
        let geometries = vec![Geometry3D::new("cube", 50.0, 50.0, 50.0).with_quantity(8)];
        let boundary = Boundary3D::new(100.0, 100.0, 100.0);

        let (placements, utilization) =
            run_ep_packing(&geometries, &boundary, 0.0, 0.0, None, || false);

        assert_eq!(
            placements.len(),
            8,
            "EP must place all 8 perfectly-fitting cubes"
        );
        assert!(
            (utilization - 1.0).abs() < 1e-6,
            "expected 100% utilization, got {utilization}"
        );

        // And every placement must be in-bounds and pairwise non-overlapping.
        let boxes: Vec<PlacedBox> = placements
            .iter()
            .map(|(id, instance, pos, _)| PlacedBox {
                id: id.clone(),
                instance: *instance,
                position: *pos,
                dimensions: Vector3::new(50.0, 50.0, 50.0),
                mass: None,
            })
            .collect();
        for (i, a) in boxes.iter().enumerate() {
            let m = a.max_corner();
            assert!(m.x <= 100.0 + 1e-6 && m.y <= 100.0 + 1e-6 && m.z <= 100.0 + 1e-6);
            for b in &boxes[i + 1..] {
                assert!(!a.overlaps(b), "perfect-fill placements must not overlap");
            }
        }
    }

    #[test]
    fn test_ep_packing_all_placements_in_bounds() {
        // Regression for the 0.3.3 EP out-of-bounds bug: `try_place` accepted an EP
        // via `fits(width, height, depth)` (depth/height swapped), then placed the box
        // with its real dims, overflowing the boundary. These configs each produced
        // out-of-bounds placements before the fix (y- and z-violations); every
        // placement must now lie fully inside the boundary for its chosen orientation.
        use crate::geometry::OrientationConstraint::Any;
        let boundary = Boundary3D::new(100.0, 100.0, 100.0);
        let configs = [
            ("flat-deep", 60.0, 70.0, 15.0, 4usize), // pre-fix: pos(0,70,0) -> y=140
            ("tall-thin", 40.0, 10.0, 40.0, 20usize), // pre-fix: pos(0,0,80) -> z=120
            ("issue-mid", 30.0, 20.0, 25.0, 6usize),
        ];

        for (label, w, d, h, qty) in configs {
            let geometries = vec![Geometry3D::new(label, w, d, h)
                .with_quantity(qty)
                .with_orientation(Any)];
            let (placements, _) = run_ep_packing(&geometries, &boundary, 0.0, 0.0, None, || false);

            for (id, instance, pos, orientation) in &placements {
                let dims = geometries[0].dimensions_for_orientation(*orientation);
                let eps = 1e-6;
                assert!(
                    pos.x + dims.x <= boundary.width() + eps
                        && pos.y + dims.y <= boundary.depth() + eps
                        && pos.z + dims.z <= boundary.height() + eps
                        && pos.x >= -eps
                        && pos.y >= -eps
                        && pos.z >= -eps,
                    "[{label}] {id}#{instance} out of bounds: pos({:.1},{:.1},{:.1}) \
                     dims({:.1},{:.1},{:.1}) orientation {orientation} exceeds 100x100x100",
                    pos.x,
                    pos.y,
                    pos.z,
                    dims.x,
                    dims.y,
                    dims.z,
                );
            }
        }
    }

    #[test]
    fn test_ep_packing_with_margin() {
        let geometries = vec![Geometry3D::new("B1", 20.0, 20.0, 20.0).with_quantity(4)];
        let boundary = Boundary3D::new(100.0, 100.0, 100.0);

        let (placements, _) = run_ep_packing(&geometries, &boundary, 5.0, 0.0, None, || false);

        // With margin, first box should start at (5, 5, 5)
        if !placements.is_empty() {
            let (_, _, pos, _) = &placements[0];
            assert!(pos.x >= 4.9);
            assert!(pos.y >= 4.9);
            assert!(pos.z >= 4.9);
        }
    }

    #[test]
    fn test_ep_packing_with_spacing() {
        let geometries = vec![Geometry3D::new("B1", 40.0, 40.0, 40.0).with_quantity(8)];
        let boundary = Boundary3D::new(100.0, 100.0, 100.0);

        let (placements_no_spacing, _) =
            run_ep_packing(&geometries, &boundary, 0.0, 0.0, None, || false);
        let (placements_with_spacing, _) =
            run_ep_packing(&geometries, &boundary, 0.0, 5.0, None, || false);

        // 40 + 5 + 40 = 85 fits 100 on every axis: the gap costs no boxes.
        assert_eq!(placements_no_spacing.len(), 8);
        assert_eq!(placements_with_spacing.len(), 8);
    }

    #[test]
    fn test_placed_box_overlap() {
        let box1 = PlacedBox {
            id: "A".to_string(),
            instance: 0,
            position: Vector3::new(0.0, 0.0, 0.0),
            dimensions: Vector3::new(10.0, 10.0, 10.0),
            mass: None,
        };

        let box2_overlap = PlacedBox {
            id: "B".to_string(),
            instance: 0,
            position: Vector3::new(5.0, 5.0, 5.0),
            dimensions: Vector3::new(10.0, 10.0, 10.0),
            mass: None,
        };

        let box2_no_overlap = PlacedBox {
            id: "C".to_string(),
            instance: 0,
            position: Vector3::new(15.0, 0.0, 0.0),
            dimensions: Vector3::new(10.0, 10.0, 10.0),
            mass: None,
        };

        assert!(box1.overlaps(&box2_overlap));
        assert!(!box1.overlaps(&box2_no_overlap));
    }

    #[test]
    fn test_ep_packing_orientations() {
        use crate::geometry::OrientationConstraint;

        // Long box that benefits from rotation
        let geometries = vec![Geometry3D::new("B1", 80.0, 10.0, 10.0)
            .with_quantity(2)
            .with_orientation(OrientationConstraint::Any)];
        let boundary = Boundary3D::new(100.0, 100.0, 100.0);

        let (placements, _) = run_ep_packing(&geometries, &boundary, 0.0, 0.0, None, || false);

        // With orientation flexibility, both should fit
        assert_eq!(placements.len(), 2);
    }
}
