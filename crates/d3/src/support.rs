//! What a box rests on, asked while it is being placed.
//!
//! A container with gravity or stability takes only boxes that stand on the
//! floor or on boxes below. The fills ask it of every spot before they use it,
//! so a packing keeps the rule as it grows and a search scores what the caller
//! will get. [`crate::check::check_packing`] judges the finished packing with
//! [`crate::stability::StabilityAnalyzer`], not with this module.

use crate::boundary::Boundary3D;

/// The share of its base a box must have under it where stability is asked.
const STABILITY_BASE: f64 = 0.7;

/// The share plain gravity asks for: any contact at all.
const GRAVITY_BASE: f64 = 1e-6;

/// Two heights this close are in contact ([`crate::stability::StabilityAnalyzer`]'s tolerance).
const CONTACT: f64 = 1e-6;

const EPS: f64 = 1e-9;

/// A placed box: its minimum and maximum corner.
pub(crate) type Extent = ([f64; 3], [f64; 3]);

/// The share of its base a box in `boundary` must have under it; `None` when
/// boxes may float.
pub(crate) fn required_base(boundary: &Boundary3D) -> Option<f64> {
    if boundary.has_stability() {
        Some(STABILITY_BASE)
    } else if boundary.has_gravity() {
        Some(GRAVITY_BASE)
    } else {
        None
    }
}

/// The gap kept between a box and the one above it: `spacing`, or none where
/// boxes must rest on each other -- a box held off the one below by a gap
/// would float.
pub(crate) fn vertical_spacing(boundary: &Boundary3D, spacing: f64) -> f64 {
    if required_base(boundary).is_some() {
        0.0
    } else {
        spacing
    }
}

/// The height a box comes to rest at when it is lowered at `(x, y)` with a
/// `w` by `d` base: the highest top of the boxes nearer than `clearance` on
/// both horizontal axes, or `floor`.
pub(crate) fn rest_height(
    floor: f64,
    [x, y]: [f64; 2],
    [w, d]: [f64; 2],
    clearance: f64,
    boxes: &[Extent],
) -> f64 {
    boxes
        .iter()
        .filter(|(min, max)| {
            x < max[0] + clearance - EPS
                && min[0] < x + w + clearance - EPS
                && y < max[1] + clearance - EPS
                && min[1] < y + d + clearance - EPS
        })
        .fold(floor, |z, (_, max)| z.max(max[2]))
}

/// Whether at least `base` of the bottom of a box with its minimum corner at
/// `pos` and size `dims` touches the floor or the tops of `boxes`.
pub(crate) fn is_supported(
    base: f64,
    floor: f64,
    pos: [f64; 3],
    dims: [f64; 3],
    boxes: impl Iterator<Item = Extent>,
) -> bool {
    if (pos[2] - floor).abs() <= CONTACT {
        return true;
    }
    let overlap = |axis: usize, min: &[f64; 3], max: &[f64; 3]| {
        ((pos[axis] + dims[axis]).min(max[axis]) - pos[axis].max(min[axis])).max(0.0)
    };
    let area: f64 = boxes
        .filter(|(_, max)| (max[2] - pos[2]).abs() <= CONTACT)
        .map(|(min, max)| overlap(0, &min, &max) * overlap(1, &min, &max))
        .sum();
    // A hair more than the share, so a sum in another order still reaches it.
    area >= base * (1.0 + 1e-12) * dims[0] * dims[1]
}

#[cfg(test)]
mod tests {
    use super::*;

    const SLAB: Extent = ([0.0, 0.0, 0.0], [10.0, 10.0, 4.0]);

    #[test]
    fn a_box_comes_to_rest_on_the_highest_top_within_the_clearance() {
        let tall = ([12.0, 0.0, 0.0], [20.0, 10.0, 9.0]);
        let boxes = [SLAB, tall];
        assert_eq!(rest_height(0.0, [0.0, 0.0], [10.0, 5.0], 0.0, &boxes), 4.0);
        assert_eq!(rest_height(0.0, [0.0, 0.0], [10.0, 5.0], 2.0, &boxes), 4.0);
        assert_eq!(rest_height(0.0, [0.0, 0.0], [10.0, 5.0], 3.0, &boxes), 9.0);
        assert_eq!(rest_height(1.0, [30.0, 0.0], [5.0, 5.0], 3.0, &boxes), 1.0);
    }

    #[test]
    fn support_is_the_share_of_the_base_in_contact() {
        let at = |base, x, z| {
            is_supported(
                base,
                0.0,
                [x, 0.0, z],
                [10.0, 10.0, 1.0],
                [SLAB].into_iter(),
            )
        };
        assert!(at(0.7, 2.9, 4.0));
        assert!(!at(0.7, 3.1, 4.0));
        assert!(at(GRAVITY_BASE, 9.0, 4.0));
        assert!(!at(GRAVITY_BASE, 10.0, 4.0));
        assert!(!at(GRAVITY_BASE, 0.0, 4.5), "held off by a gap");
        assert!(at(0.7, 50.0, 0.0), "the floor carries the whole base");
    }
}
