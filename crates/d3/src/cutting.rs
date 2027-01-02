//! Cutting patterns: one kind of box set down by cutting the room straight
//! through, again and again.
//!
//! # Algorithm
//!
//! A piece of room holds either one grid of boxes in one orientation, or is
//! cut in two by a plane, each part filled on its own. The best count of a
//! piece is found once and remembered. Only the extents that whole boxes add
//! up to matter: a piece is first taken down to the largest such extents
//! (*normal patterns*, Herz 1972), and cuts are made where a row of boxes of
//! one size ends.
//!
//! References: Herz (1972), "Recursive computational procedure for
//! two-dimensional stock cutting", IBM J. Res. Dev. 16(5); Gilmore & Gomory
//! (1966), "The theory and computation of knapsack functions", Operations
//! Research 14(6).
//!
//! # Complexity
//!
//! O(s·c) for `s` pieces examined, at most [`PIECES`], and `c` cuts of one.

use std::collections::HashMap;

/// The pieces a run examines; the ones it meets after that hold one grid.
/// It bounds the time where the room is many boxes long on every axis.
const PIECES: usize = 30_000;

/// The extents an axis is measured in; past this many it is left alone.
const EXTENTS: usize = 2_000;

/// A grid of boxes: the orientation, the boxes on each axis, and its corner.
pub(crate) type Grid = (usize, [usize; 3], [f64; 3]);

/// One axis of the room.
struct Axis {
    /// The extents whole boxes add up to, the least (0) first.
    extents: Vec<f64>,
    /// The ones at which a row of boxes of one size ends, without 0.
    cuts: Vec<u16>,
}

#[derive(Clone, Copy)]
enum Way {
    Grid(usize),
    Cut(usize, u16),
}

struct Cutter<'a> {
    cells: &'a [[f64; 3]],
    axes: [Axis; 3],
    eps: f64,
    seen: HashMap<[u16; 3], (usize, Way)>,
}

/// The grids of a cutting pattern of `room` with the most boxes, a box taking
/// one of `cells`. `None` when none fits, or the room is too many boxes long.
pub(crate) fn cutting_pattern(room: [f64; 3], cells: &[[f64; 3]], eps: f64) -> Option<Vec<Grid>> {
    let mut axes = Vec::with_capacity(3);
    for (k, &length) in room.iter().enumerate() {
        axes.push(Axis::new(length, cells.iter().map(|c| c[k]), eps)?);
    }
    let mut cutter = Cutter {
        cells,
        axes: axes.try_into().ok()?,
        eps,
        seen: HashMap::new(),
    };
    let whole = std::array::from_fn(|k| (cutter.axes[k].extents.len() - 1) as u16);
    if cutter.most(whole) == 0 {
        return None;
    }
    let mut grids = Vec::new();
    cutter.collect(whole, [0.0; 3], &mut grids);
    Some(grids)
}

impl Axis {
    fn new(length: f64, sizes: impl Iterator<Item = f64> + Clone, eps: f64) -> Option<Self> {
        let mut extents = vec![0.0];
        let mut next = 0;
        while next < extents.len() {
            let from: f64 = extents[next];
            next += 1;
            for size in sizes.clone() {
                let to = from + size;
                if to > length + eps {
                    continue;
                }
                let at = extents.partition_point(|&e| e < to - eps);
                if extents.get(at).is_none_or(|&e| e > to + eps) {
                    extents.insert(at, to);
                }
            }
            if extents.len() > EXTENTS {
                return None;
            }
        }
        let mut axis = Self {
            extents,
            cuts: Vec::new(),
        };
        for size in sizes {
            let mut n = 1.0;
            while n * size <= length + eps {
                axis.cuts.push(axis.down(n * size, eps));
                n += 1.0;
            }
        }
        axis.cuts.sort_unstable();
        axis.cuts.dedup();
        Some(axis)
    }

    /// The largest extent within `length`.
    fn down(&self, length: f64, eps: f64) -> u16 {
        (self.extents.partition_point(|&e| e <= length + eps) - 1) as u16
    }
}

impl Cutter<'_> {
    fn extent(&self, piece: [u16; 3]) -> [f64; 3] {
        std::array::from_fn(|k| self.axes[k].extents[piece[k] as usize])
    }

    fn grid(&self, room: [f64; 3], cell: [f64; 3]) -> [usize; 3] {
        std::array::from_fn(|k| ((room[k] + self.eps) / cell[k]) as usize)
    }

    /// The two parts of `piece` cut across `axis` at the extent `at`.
    fn parts(&self, piece: [u16; 3], axis: usize, at: u16) -> [[u16; 3]; 2] {
        let a = &self.axes[axis];
        let rest = a.extents[piece[axis] as usize] - a.extents[at as usize];
        let (mut near, mut far) = (piece, piece);
        near[axis] = at;
        far[axis] = a.down(rest, self.eps);
        [near, far]
    }

    /// The most boxes `piece` holds.
    fn most(&mut self, piece: [u16; 3]) -> usize {
        if piece.contains(&0) {
            return 0;
        }
        if let Some(&(boxes, _)) = self.seen.get(&piece) {
            return boxes;
        }
        let room = self.extent(piece);
        let (mut best, mut way) = (0, Way::Grid(0));
        for (turn, &cell) in self.cells.iter().enumerate() {
            let boxes = self.grid(room, cell).iter().product();
            if boxes > best {
                (best, way) = (boxes, Way::Grid(turn));
            }
        }
        // What the volume alone allows: reached, no cut can do better.
        let volume = |v: [f64; 3]| v.iter().product::<f64>();
        let bound = (volume(room) / volume(self.cells[0]) * (1.0 + 1e-9)) as usize;
        if self.seen.len() < PIECES {
            // Taken before its parts are, so that the count bounds the depth
            // of the work as well.
            self.seen.insert(piece, (best, way));
            'cuts: for axis in 0..3 {
                for i in 0..self.axes[axis].cuts.len() {
                    if best >= bound {
                        break 'cuts;
                    }
                    let at = self.axes[axis].cuts[i];
                    if at >= piece[axis] {
                        break;
                    }
                    let [near, far] = self.parts(piece, axis, at);
                    let boxes = self.most(near) + self.most(far);
                    if boxes > best {
                        (best, way) = (boxes, Way::Cut(axis, at));
                    }
                }
            }
        }
        self.seen.insert(piece, (best, way));
        best
    }

    /// The grids of `piece`, its corner at `corner`.
    fn collect(&self, piece: [u16; 3], corner: [f64; 3], grids: &mut Vec<Grid>) {
        // A piece never counted holds nothing.
        let Some(&(boxes, way)) = self.seen.get(&piece) else {
            return;
        };
        if boxes == 0 {
            return;
        }
        match way {
            Way::Grid(turn) => {
                let count = self.grid(self.extent(piece), self.cells[turn]);
                grids.push((turn, count, corner));
            }
            Way::Cut(axis, at) => {
                let [near, far] = self.parts(piece, axis, at);
                self.collect(near, corner, grids);
                let mut beyond = corner;
                beyond[axis] += self.axes[axis].extents[at as usize];
                self.collect(far, beyond, grids);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn turns([a, b, c]: [f64; 3]) -> Vec<[f64; 3]> {
        vec![
            [a, b, c],
            [a, c, b],
            [b, a, c],
            [b, c, a],
            [c, a, b],
            [c, b, a],
        ]
    }

    fn boxes(room: [f64; 3], cells: &[[f64; 3]]) -> usize {
        cutting_pattern(room, cells, 1e-9).map_or(0, |grids| {
            for (turn, count, at) in &grids {
                for k in 0..3 {
                    let end = at[k] + count[k] as f64 * cells[*turn][k];
                    assert!(at[k] >= 0.0 && end <= room[k] + 1e-9);
                }
            }
            grids
                .iter()
                .map(|(_, count, _)| count.iter().product::<usize>())
                .sum()
        })
    }

    #[test]
    fn one_cut_makes_room_for_a_third_box() {
        assert_eq!(boxes([5.0, 4.0, 3.0], &turns([3.0, 3.0, 2.0])), 3);
    }

    #[test]
    fn a_known_case() {
        // 102 by a full enumeration of straight cuts.
        assert_eq!(
            boxes([405.0, 265.0, 190.0], &turns([93.0, 38.0, 54.0])),
            102
        );
    }

    #[test]
    fn a_box_that_may_not_be_turned_is_one_grid() {
        assert_eq!(boxes([5.0, 4.0, 3.0], &[[3.0, 3.0, 2.0]]), 1);
        assert_eq!(boxes([2.0, 4.0, 3.0], &[[3.0, 3.0, 2.0]]), 0);
    }

    #[test]
    fn a_room_many_boxes_long_is_answered() {
        let n = boxes([1200.0, 1000.0, 1500.0], &turns([31.0, 23.0, 17.0]));
        assert!(n >= 1200 / 31 * (1000 / 23) * (1500 / 17), "{n}");
    }
}
