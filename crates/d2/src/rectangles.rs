//! Rectangles on several sheets: as few sheets as a ruin-and-recreate search
//! finds.
//!
//! Every sheet keeps the maximal rectangles of its free area and a piece goes
//! into the one it leaves the least of (MaxRects). A layout on `k` sheets is
//! taken to `k - 1`: the emptiest sheet is cleared, its pieces wait, and the
//! search clears a few sheets at a time and fills them again from their own
//! pieces and the waiting ones, larger first with some noise. A piece that keeps
//! waiting gains priority. A refill that leaves more area waiting is undone.
//! When nothing waits the layout holds and the next sheet goes.
//!
//! # References
//! - Jylänki (2010), "A Thousand Ways to Pack the Bin -- A Practical Approach to
//!   Two-Dimensional Rectangle Bin Packing" (maximal rectangles, short side fit).
//! - Gardeyn & Wauters (2022), "A goal-driven ruin and recreate heuristic for the
//!   2D variable-sized bin packing problem with guillotine constraints", EJOR
//!   301(2) (the goal of one sheet fewer, pieces left waiting).
//!
//! # Complexity
//! Placing a piece costs O(f) over the f free rectangles of the sheets tried and
//! O(f²) to keep those of its sheet maximal.

use rand::prelude::*;
use rand::rngs::StdRng;
use u_nesting_core::geometry::{Boundary, Geometry};
use u_nesting_core::solver::Config;
use u_nesting_core::{Placement, StopReason};

use crate::boundary::Boundary2D;
use crate::geometry::Geometry2D;
use crate::separation::Limits;

/// Sheets cleared at a time, at most.
const CLEARED: usize = 3;
/// How far a piece's size is drawn from its own when a refill is ordered.
const NOISE: f64 = 0.25;
/// How much a waiting piece's priority grows with every refill that leaves it.
const PRIORITY: f64 = 1.02;

/// A rectangle's extent in one of the rotations that keep it upright, with the
/// spacing it needs.
#[derive(Debug, Clone, Copy)]
struct Turned {
    rotation: f64,
    /// The corner of its box nearest the origin before it is moved.
    corner: (f64, f64),
    size: (f64, f64),
}

#[derive(Debug, Clone, Copy)]
struct Free {
    x: f64,
    y: f64,
    w: f64,
    h: f64,
}

#[derive(Debug, Clone, Copy)]
struct Placed {
    piece: usize,
    turned: usize,
    at: (f64, f64),
}

#[derive(Debug, Clone)]
struct Sheet {
    free: Vec<Free>,
    placed: Vec<Placed>,
    area: f64,
}

struct Problem {
    /// Geometry and instance of each piece.
    pieces: Vec<(usize, usize)>,
    turned: Vec<Vec<Turned>>,
    /// Area of each piece with its spacing.
    area: Vec<f64>,
    size: (f64, f64),
    slack: f64,
}

/// How a free rectangle is chosen for a piece.
#[derive(Debug, Clone, Copy)]
enum Fit {
    /// The shorter leftover side is least.
    ShortSide,
    /// The leftover area is least.
    Area,
    /// Lowest, then leftmost.
    BottomLeft,
}

const FITS: [Fit; 3] = [Fit::ShortSide, Fit::Area, Fit::BottomLeft];

impl Problem {
    /// `None` when a piece is not a rectangle in an upright rotation, or the
    /// boundary is not one rectangle.
    fn new(geometries: &[Geometry2D], boundary: &Boundary2D, config: &Config) -> Option<Self> {
        if boundary.is_infinite() || !crate::separation::can_shorten(boundary) {
            return None;
        }
        let (min, max) = boundary.aabb();
        let room = 2.0 * config.margin - config.spacing;
        let size = (max[0] - min[0] - room, max[1] - min[1] - room);
        let slack = 1e-9 * size.0.max(size.1);
        let mut problem = Self {
            pieces: Vec::new(),
            turned: Vec::new(),
            area: Vec::new(),
            size,
            slack,
        };
        for (g, geometry) in geometries.iter().enumerate() {
            let area = u_nesting_core::geom::polygon::area(geometry.exterior()).abs();
            let mut turned: Vec<Turned> = Vec::new();
            for rotation in geometry.rotations() {
                let (lo, hi) = geometry.aabb_at_rotation(rotation);
                let (w, h) = (hi[0] - lo[0], hi[1] - lo[1]);
                if (w * h - area).abs() > 1e-9 * area {
                    continue;
                }
                let size = (w + config.spacing, h + config.spacing);
                let same = |t: &Turned| {
                    (t.size.0 - size.0).abs() <= slack && (t.size.1 - size.1).abs() <= slack
                };
                if !turned.iter().any(same) {
                    turned.push(Turned {
                        rotation,
                        corner: (lo[0], lo[1]),
                        size,
                    });
                }
            }
            let first = turned.first()?.size;
            for instance in 0..geometry.quantity() {
                problem.pieces.push((g, instance));
                problem.area.push(first.0 * first.1);
            }
            problem.turned.push(turned);
        }
        Some(problem)
    }

    fn turned(&self, piece: usize) -> &[Turned] {
        &self.turned[self.pieces[piece].0]
    }

    fn fits_a_sheet(&self, piece: usize) -> bool {
        self.turned(piece)
            .iter()
            .any(|t| t.size.0 <= self.size.0 + self.slack && t.size.1 <= self.size.1 + self.slack)
    }

    fn sheet(&self) -> Sheet {
        Sheet {
            free: vec![Free {
                x: 0.0,
                y: 0.0,
                w: self.size.0,
                h: self.size.1,
            }],
            placed: Vec::new(),
            area: 0.0,
        }
    }

    /// Sheets no layout of `pieces` can do without: their area, and the pieces
    /// of which no two fit on one sheet.
    fn least_sheets(&self, pieces: &[usize]) -> usize {
        let area: f64 = pieces.iter().map(|&p| self.area[p]).sum();
        let by_area = (area / (self.size.0 * self.size.1) - 1e-9).ceil() as usize;
        let half = (self.size.0 / 2.0 + self.slack).max(self.size.1 / 2.0 + self.slack);
        let alone = pieces
            .iter()
            .filter(|&&p| self.turned(p).iter().all(|t| t.size.0.min(t.size.1) > half))
            .count();
        by_area.max(alone).max(1)
    }

    /// Places `piece` where `fit` likes it best over `among`; `false` when it
    /// fits nowhere there.
    fn place(&self, sheets: &mut [Sheet], among: &[usize], piece: usize, fit: Fit) -> bool {
        let mut best: Option<((f64, f64), usize, Placed)> = None;
        for &s in among {
            for free in &sheets[s].free {
                for (turned, t) in self.turned(piece).iter().enumerate() {
                    let (dw, dh) = (free.w - t.size.0, free.h - t.size.1);
                    if dw < -self.slack || dh < -self.slack {
                        continue;
                    }
                    let score = match fit {
                        Fit::ShortSide => (dw.min(dh), dw.max(dh)),
                        Fit::Area => (free.w * free.h, dw.min(dh)),
                        Fit::BottomLeft => (free.y + t.size.1, free.x),
                    };
                    if best.as_ref().is_none_or(|(b, _, _)| score < *b) {
                        let at = (free.x, free.y);
                        best = Some((score, s, Placed { piece, turned, at }));
                    }
                }
            }
        }
        let Some((_, s, placed)) = best else {
            return false;
        };
        let size = self.turned(piece)[placed.turned].size;
        sheets[s].take(placed, size, self.slack);
        sheets[s].area += self.area[piece];
        true
    }
}

impl Sheet {
    /// Puts a piece down and cuts the free rectangles it meets around it.
    fn take(&mut self, placed: Placed, (w, h): (f64, f64), slack: f64) {
        let (x, y) = placed.at;
        self.placed.push(placed);
        let mut cut = Vec::new();
        self.free.retain(|f| {
            let apart = x + w <= f.x + slack
                || f.x + f.w <= x + slack
                || y + h <= f.y + slack
                || f.y + f.h <= y + slack;
            if apart {
                return true;
            }
            let mut add = |x: f64, y: f64, w: f64, h: f64| {
                if w > slack && h > slack {
                    cut.push(Free { x, y, w, h });
                }
            };
            add(f.x, f.y, x - f.x, f.h);
            add(x + w, f.y, f.x + f.w - (x + w), f.h);
            add(f.x, f.y, f.w, y - f.y);
            add(f.x, y + h, f.w, f.y + f.h - (y + h));
            false
        });
        let within = |a: &Free, b: &Free| {
            a.x >= b.x - slack
                && a.y >= b.y - slack
                && a.x + a.w <= b.x + b.w + slack
                && a.y + a.h <= b.y + b.h + slack
        };
        // Only the new ones can lie within another: the kept were maximal.
        for (i, new) in cut.iter().enumerate() {
            let inside = self.free.iter().any(|f| within(new, f))
                || cut.iter().enumerate().any(|(j, f)| j > i && within(new, f));
            if !inside {
                self.free.push(*new);
            }
        }
    }
}

/// A layout of rectangles on several sheets.
pub(crate) struct Layout {
    /// Each with its sheet in `boundary_index`, in that sheet's own frame.
    pub(crate) placements: Vec<Placement<f64>>,
    pub(crate) sheets: usize,
    /// No layout has fewer sheets.
    pub(crate) least: bool,
    pub(crate) iterations: u64,
    /// The limit that ended the search, if one did.
    pub(crate) stopped: Option<StopReason>,
}

/// Lays the pieces out on as few sheets as `iterations` refills, `limits` and
/// `enough` (called with the number of sheets) allow. `None` when the pieces or
/// the boundary are not rectangles. A piece larger than a sheet is left out.
pub(crate) fn pack(
    geometries: &[Geometry2D],
    boundary: &Boundary2D,
    config: &Config,
    limits: &Limits,
    iterations: u64,
    enough: impl Fn(usize) -> bool,
    rng: &mut StdRng,
) -> Option<Layout> {
    let problem = Problem::new(geometries, boundary, config)?;
    let mut order: Vec<usize> = (0..problem.pieces.len())
        .filter(|&p| problem.fits_a_sheet(p))
        .collect();
    let least = problem.least_sheets(&order);
    let mut best = problem.first_layout(&mut order);

    let mut done = 0;
    let mut stopped = None;
    let mut priority = vec![1.0; problem.pieces.len()];
    'fewer: while best.len() > least && !enough(best.len()) {
        // One sheet fewer: the emptiest goes and its pieces wait.
        let mut sheets = best.clone();
        let emptiest = (0..sheets.len())
            .min_by(|&a, &b| sheets[a].area.total_cmp(&sheets[b].area))
            .expect("more than one sheet");
        let mut waiting: Vec<usize> = sheets
            .swap_remove(emptiest)
            .placed
            .iter()
            .map(|p| p.piece)
            .collect();
        while !waiting.is_empty() {
            stopped = limits.interrupted();
            if stopped.is_some() || done >= iterations {
                break 'fewer;
            }
            done += 1;
            problem.refill(&mut sheets, &mut waiting, &mut priority, rng);
        }
        best = sheets;
    }

    let (min, _) = boundary.aabb();
    let origin = (min[0] + config.margin, min[1] + config.margin);
    let placements = best
        .iter()
        .enumerate()
        .flat_map(|(s, sheet)| sheet.placed.iter().map(move |p| (s, p)))
        .map(|(s, p)| {
            let (g, instance) = problem.pieces[p.piece];
            let t = problem.turned(p.piece)[p.turned];
            let mut placement = Placement::new_2d(
                geometries[g].id().to_string(),
                instance,
                origin.0 + p.at.0 - t.corner.0,
                origin.1 + p.at.1 - t.corner.1,
                t.rotation,
            );
            placement.boundary_index = s;
            placement
        })
        .collect();
    Some(Layout {
        placements,
        sheets: best.len(),
        least: best.len() <= least,
        iterations: done,
        stopped,
    })
}

impl Problem {
    /// The least sheets over the orders and fits tried once each.
    fn first_layout(&self, order: &mut [usize]) -> Vec<Sheet> {
        let sides = |p: usize| {
            let (w, h) = self.turned(p)[0].size;
            (w.max(h), w.min(h))
        };
        let keys: [&dyn Fn(usize) -> f64; 4] =
            [&|p| self.area[p], &|p| sides(p).0, &|p| sides(p).1, &|p| {
                sides(p).0 + sides(p).1
            }];
        let mut best: Option<Vec<Sheet>> = None;
        for key in keys {
            order.sort_by(|&a, &b| key(b).total_cmp(&key(a)));
            for fit in FITS {
                let mut sheets: Vec<Sheet> = Vec::new();
                for &piece in order.iter() {
                    let all: Vec<usize> = (0..sheets.len()).collect();
                    if !self.place(&mut sheets, &all, piece, fit) {
                        sheets.push(self.sheet());
                        let last = sheets.len() - 1;
                        self.place(&mut sheets, &[last], piece, fit);
                    }
                }
                if best.as_ref().is_none_or(|b| sheets.len() < b.len()) {
                    best = Some(sheets);
                }
            }
        }
        best.unwrap_or_default()
    }

    /// Clears a few sheets and fills them from their pieces and the waiting
    /// ones; undone when more area is left waiting than before, or as much with
    /// the sheets filled more evenly.
    fn refill(
        &self,
        sheets: &mut [Sheet],
        waiting: &mut Vec<usize>,
        priority: &mut [f64],
        rng: &mut StdRng,
    ) {
        let clear = rng.random_range(1..=CLEARED.min(sheets.len()));
        let among = rand::seq::index::sample(rng, sheets.len(), clear).into_vec();
        let total = |of: &[usize]| of.iter().map(|&p| self.area[p]).sum::<f64>();
        let uneven = |sheets: &[Sheet]| among.iter().map(|&s| sheets[s].area.powi(2)).sum::<f64>();
        let before = (total(waiting), uneven(sheets));
        let kept: Vec<Sheet> = among
            .iter()
            .map(|&s| std::mem::replace(&mut sheets[s], self.sheet()))
            .collect();

        let mut pool: Vec<(f64, usize)> = waiting
            .iter()
            .copied()
            .chain(kept.iter().flat_map(|s| s.placed.iter().map(|p| p.piece)))
            .map(|p| {
                let noise = rng.random_range(1.0 - NOISE..1.0 + NOISE);
                (self.area[p] * priority[p] * noise, p)
            })
            .collect();
        pool.sort_by(|a, b| b.0.total_cmp(&a.0));
        let fit = FITS[rng.random_range(0..FITS.len())];
        let mut left = Vec::new();
        for (_, piece) in pool {
            if !self.place(sheets, &among, piece, fit) {
                left.push(piece);
            }
        }
        let after = (total(&left), uneven(sheets));
        let slack = 1e-9 * self.size.0 * self.size.1;
        let worse = after.0 > before.0 + slack
            || ((after.0 - before.0).abs() <= slack && after.1 < before.1);
        if worse {
            for (&s, sheet) in among.iter().zip(kept) {
                sheets[s] = sheet;
            }
        } else {
            *waiting = left;
        }
        for &p in waiting.iter() {
            priority[p] *= PRIORITY;
        }
    }
}
