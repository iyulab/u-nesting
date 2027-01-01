//! Lead-in and lead-out path generation.
//!
//! Generates entry and exit paths at pierce points to ensure smooth tool
//! engagement and disengagement with the cut contour.
//!
//! # Lead-In Types
//!
//! - **Line**: Straight approach at a configurable angle to the contour edge
//! - **Arc**: Circular arc approach tangent to the contour at the pierce point
//!
//! # Placement Rules
//!
//! - Exterior contours: lead-in positioned **outside** the part boundary
//! - Interior contours (holes): lead-in positioned **inside** the hole
//!   (i.e., in the waste material that will be removed)
//!
//! # References
//!
//! - Industry standard: lead-in length ~2x kerf width, 45-degree angle

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::contour::{ContourType, CutContour};
use crate::pierce::PierceSelection;
use crate::result::CutDirection;

/// Configuration for lead-in/lead-out generation.
#[derive(Debug, Clone, Copy)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct LeadInConfig {
    /// Type of lead-in path.
    pub lead_in_type: LeadInType,
    /// Lead-in length (distance from start of lead-in to pierce point).
    pub lead_in_length: f64,
    /// Lead-out length (distance from contour close point to end of lead-out).
    pub lead_out_length: f64,
    /// Angle in radians for line lead-in (relative to the contour tangent at pierce).
    /// Default: PI/4 (45 degrees).
    pub lead_in_angle: f64,
    /// Number of arc segments for arc-type lead-in.
    pub arc_segments: usize,
}

/// Type of lead-in/lead-out path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub enum LeadInType {
    /// No lead-in (pierce directly at contour).
    None,
    /// Straight line approach at an angle.
    Line,
    /// Circular arc tangent to the contour.
    Arc,
}

impl Default for LeadInConfig {
    fn default() -> Self {
        Self {
            lead_in_type: LeadInType::None,
            lead_in_length: 2.0,
            lead_out_length: 1.0,
            lead_in_angle: std::f64::consts::FRAC_PI_4, // 45 degrees
            arc_segments: 8,
        }
    }
}

/// Generated lead-in/lead-out paths for a pierce point.
#[derive(Debug, Clone)]
pub struct LeadInOut {
    /// Points forming the lead-in path (from start to pierce point).
    /// Empty if no lead-in.
    pub lead_in: Vec<(f64, f64)>,
    /// Points forming the lead-out path (from contour close to end).
    /// Empty if no lead-out.
    pub lead_out: Vec<(f64, f64)>,
}

/// Generates lead-in/lead-out paths for a pierce point on a contour.
///
/// The lead-in starts outside the part (for exterior contours) or inside the
/// hole (for interior contours) and ends at the pierce point. The lead-out
/// starts where the contour cut closes and extends away.
pub fn generate_lead_in_out(
    contour: &CutContour,
    pierce: &PierceSelection,
    config: &LeadInConfig,
) -> LeadInOut {
    if config.lead_in_type == LeadInType::None {
        return LeadInOut {
            lead_in: Vec::new(),
            lead_out: Vec::new(),
        };
    }

    // The two differ only at a vertex: the cut arrives along one edge and leaves
    // along the next.
    let arriving = compute_travel_direction(contour, pierce, Side::Arriving);
    let leaving = compute_travel_direction(contour, pierce, Side::Leaving);
    let normal = |travel| compute_outward_normal(travel, contour.contour_type, pierce.direction);

    let lead_in = match config.lead_in_type {
        LeadInType::None => Vec::new(),
        LeadInType::Line => generate_line_lead_in(
            pierce.point,
            arriving,
            normal(arriving),
            config.lead_in_length,
            config.lead_in_angle,
        ),
        LeadInType::Arc => generate_arc_lead_in(
            pierce.point,
            arriving,
            normal(arriving),
            config.lead_in_length,
            config.arc_segments,
        ),
    };

    let lead_out = if config.lead_out_length > 0.0 {
        generate_line_lead_out(
            pierce.end_point,
            leaving,
            normal(leaving),
            config.lead_out_length,
        )
    } else {
        Vec::new()
    };

    LeadInOut { lead_in, lead_out }
}

/// Which edge gives the direction of travel when the pierce is at a vertex.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Side {
    Arriving,
    Leaving,
}

/// Computes the direction the tool travels in at the pierce point.
///
/// The vertices may be stored in either order, so an edge is followed backward
/// when the stored order is not the cut direction.
fn compute_travel_direction(
    contour: &CutContour,
    pierce: &PierceSelection,
    side: Side,
) -> (f64, f64) {
    let vertices = &contour.vertices;
    let n = vertices.len();
    if n < 2 {
        return (1.0, 0.0); // Default direction
    }

    let stored_ccw = u_nesting_core::geom::polygon::signed_area(vertices) >= 0.0;
    let forward = stored_ccw == (pierce.direction == CutDirection::Ccw);

    // In stored order, the edge before a vertex is the one the cut arrives on
    // when it goes forward and the one it leaves on when it goes backward.
    let edge_before = (side == Side::Arriving) == forward;
    let mut i = pierce.vertex_index % n;
    if edge_before && pierce.point == vertices[i] {
        i = (i + n - 1) % n;
    } else if !edge_before && pierce.point == vertices[(i + 1) % n] {
        i = (i + 1) % n;
    }

    let (ax, ay) = vertices[i];
    let (bx, by) = vertices[(i + 1) % n];
    let (dx, dy) = if forward {
        (bx - ax, by - ay)
    } else {
        (ax - bx, ay - by)
    };
    let len = dx.hypot(dy);

    if len <= 0.0 {
        (1.0, 0.0)
    } else {
        (dx / len, dy / len)
    }
}

/// Computes the normal that points into the waste, for lead-in placement.
///
/// `travel` is the direction the tool moves in. Going CCW the inside of the
/// contour is on the left, going CW on the right. The waste is outside an
/// exterior contour and inside a hole.
fn compute_outward_normal(
    travel: (f64, f64),
    contour_type: ContourType,
    direction: CutDirection,
) -> (f64, f64) {
    let (tx, ty) = travel;
    match (contour_type, direction) {
        // The waste is on the right
        (ContourType::Exterior, CutDirection::Ccw) | (ContourType::Interior, CutDirection::Cw) => {
            (ty, -tx)
        }
        // The waste is on the left
        (ContourType::Exterior, CutDirection::Cw) | (ContourType::Interior, CutDirection::Ccw) => {
            (-ty, tx)
        }
    }
}

/// Generates a straight-line lead-in path.
///
/// The lead-in starts at a point offset from the pierce point along a direction
/// that combines the outward normal and the negative tangent (approaching the
/// contour at an angle).
fn generate_line_lead_in(
    pierce: (f64, f64),
    tangent: (f64, f64),
    outward: (f64, f64),
    length: f64,
    angle: f64,
) -> Vec<(f64, f64)> {
    // Direction: rotate outward normal by -angle toward the approach direction
    // Approach = outward * cos(angle) + (-tangent) * sin(angle)
    let (cos_a, sin_a) = (angle.cos(), angle.sin());
    let approach_dx = outward.0 * cos_a - tangent.0 * sin_a;
    let approach_dy = outward.1 * cos_a - tangent.1 * sin_a;

    let start = (
        pierce.0 + approach_dx * length,
        pierce.1 + approach_dy * length,
    );

    vec![start, pierce]
}

/// Generates an arc lead-in path (quarter circle tangent to contour).
///
/// The arc ends at the pierce point, moving in the direction of travel.
fn generate_arc_lead_in(
    pierce: (f64, f64),
    tangent: (f64, f64),
    outward: (f64, f64),
    radius: f64,
    segments: usize,
) -> Vec<(f64, f64)> {
    let segments = segments.max(2);
    let center = (pierce.0 + outward.0 * radius, pierce.1 + outward.1 * radius);

    let mut points = Vec::with_capacity(segments + 1);
    for i in 0..segments {
        // Angle left to the pierce point: a quarter turn at the start.
        let angle = std::f64::consts::FRAC_PI_2 * (1.0 - i as f64 / segments as f64);
        let (sin_a, cos_a) = angle.sin_cos();
        points.push((
            center.0 - (outward.0 * cos_a + tangent.0 * sin_a) * radius,
            center.1 - (outward.1 * cos_a + tangent.1 * sin_a) * radius,
        ));
    }
    points.push(pierce);

    points
}

/// Generates a straight-line lead-out path.
fn generate_line_lead_out(
    end_point: (f64, f64),
    tangent: (f64, f64),
    outward: (f64, f64),
    length: f64,
) -> Vec<(f64, f64)> {
    // Lead-out continues along the tangent then moves outward
    let exit = (
        end_point.0 + (tangent.0 + outward.0) * 0.5 * length,
        end_point.1 + (tangent.1 + outward.1) * 0.5 * length,
    );

    vec![end_point, exit]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contour::ContourType;

    fn make_square_contour(id: usize, size: f64, ct: ContourType) -> CutContour {
        let half = size / 2.0;
        CutContour {
            id,
            geometry_id: format!("part{}", id),
            instance: 0,
            contour_type: ct,
            vertices: vec![(-half, -half), (half, -half), (half, half), (-half, half)],
            perimeter: 4.0 * size,
            centroid: (0.0, 0.0),
        }
    }

    fn make_pierce(
        point: (f64, f64),
        vertex_index: usize,
        direction: CutDirection,
    ) -> PierceSelection {
        PierceSelection {
            point,
            vertex_index,
            direction,
            end_point: point,
        }
    }

    #[test]
    fn test_no_lead_in() {
        let contour = make_square_contour(0, 10.0, ContourType::Exterior);
        let pierce = make_pierce((-5.0, -5.0), 0, CutDirection::Ccw);
        let config = LeadInConfig {
            lead_in_type: LeadInType::None,
            ..Default::default()
        };

        let result = generate_lead_in_out(&contour, &pierce, &config);
        assert!(result.lead_in.is_empty());
        assert!(result.lead_out.is_empty());
    }

    #[test]
    fn test_line_lead_in_exterior() {
        let contour = make_square_contour(0, 10.0, ContourType::Exterior);
        let pierce = make_pierce((-5.0, -5.0), 0, CutDirection::Ccw);
        let config = LeadInConfig {
            lead_in_type: LeadInType::Line,
            lead_in_length: 3.0,
            lead_out_length: 1.5,
            ..Default::default()
        };

        let result = generate_lead_in_out(&contour, &pierce, &config);

        // Lead-in should have 2 points (start + pierce)
        assert_eq!(result.lead_in.len(), 2);
        // Last point should be the pierce point
        let last = result.lead_in.last().expect("has points");
        assert!((last.0 - (-5.0)).abs() < 1e-10);
        assert!((last.1 - (-5.0)).abs() < 1e-10);

        // Start point should be further away from the contour
        let start = result.lead_in[0];
        let dist_start = ((start.0 - (-5.0)).powi(2) + (start.1 - (-5.0)).powi(2)).sqrt();
        assert!(
            dist_start > 2.0,
            "Lead-in start should be offset from pierce: dist={}",
            dist_start
        );
    }

    #[test]
    fn test_line_lead_out() {
        let contour = make_square_contour(0, 10.0, ContourType::Exterior);
        let pierce = make_pierce((-5.0, -5.0), 0, CutDirection::Ccw);
        let config = LeadInConfig {
            lead_in_type: LeadInType::Line,
            lead_in_length: 3.0,
            lead_out_length: 2.0,
            ..Default::default()
        };

        let result = generate_lead_in_out(&contour, &pierce, &config);

        // Lead-out should have 2 points
        assert_eq!(result.lead_out.len(), 2);
        // First point is the end point (same as pierce for closed contour)
        let first = result.lead_out[0];
        assert!((first.0 - (-5.0)).abs() < 1e-10);
        assert!((first.1 - (-5.0)).abs() < 1e-10);
    }

    #[test]
    fn test_arc_lead_in() {
        let contour = make_square_contour(0, 10.0, ContourType::Exterior);
        let pierce = make_pierce((-5.0, -5.0), 0, CutDirection::Ccw);
        let config = LeadInConfig {
            lead_in_type: LeadInType::Arc,
            lead_in_length: 3.0,
            arc_segments: 8,
            ..Default::default()
        };

        let result = generate_lead_in_out(&contour, &pierce, &config);

        // Arc should have segments+1 points
        assert_eq!(result.lead_in.len(), 9);
        // Last point should be the pierce point
        let last = result.lead_in.last().expect("has points");
        assert!((last.0 - (-5.0)).abs() < 1e-10);
        assert!((last.1 - (-5.0)).abs() < 1e-10);
    }

    #[test]
    fn test_interior_lead_in_direction() {
        // Interior hole: lead-in should go into the waste (inside the hole)
        let contour = make_square_contour(0, 10.0, ContourType::Interior);
        let pierce = make_pierce((5.0, 0.0), 1, CutDirection::Cw);
        let config = LeadInConfig {
            lead_in_type: LeadInType::Line,
            lead_in_length: 3.0,
            lead_out_length: 0.0,
            ..Default::default()
        };

        let result = generate_lead_in_out(&contour, &pierce, &config);
        assert_eq!(result.lead_in.len(), 2);

        // For interior CW on the right edge going up,
        // outward (into waste) should be to the left (toward center)
        let start = result.lead_in[0];
        // Start should be to the left of the pierce (toward interior)
        assert!(
            start.0 < 5.0,
            "Interior lead-in start should be inside hole: x={}",
            start.0
        );
    }

    fn lead_config(lead_in_type: LeadInType) -> LeadInConfig {
        LeadInConfig {
            lead_in_type,
            lead_in_length: 2.0,
            lead_out_length: 1.0,
            ..Default::default()
        }
    }

    /// Even-odd test, for points that are not on the boundary.
    fn is_inside(polygon: &[(f64, f64)], (x, y): (f64, f64)) -> bool {
        let n = polygon.len();
        (0..n).fold(false, |inside, i| {
            let ((ax, ay), (bx, by)) = (polygon[i], polygon[(i + 1) % n]);
            let crosses = (ay > y) != (by > y) && x < ax + (y - ay) / (by - ay) * (bx - ax);
            inside != crosses
        })
    }

    /// The leads are in the waste: outside a part and inside a hole, for both
    /// cut directions, both vertex orders, and pierces on edges and corners
    /// (the one at (10, 10) is concave).
    #[test]
    fn leads_are_in_the_waste() {
        let ccw = vec![
            (0.0, 0.0),
            (20.0, 0.0),
            (20.0, 10.0),
            (10.0, 10.0),
            (10.0, 20.0),
            (0.0, 20.0),
        ];
        let cw: Vec<_> = ccw.iter().rev().copied().collect();

        for vertices in [ccw, cw] {
            for contour_type in [ContourType::Exterior, ContourType::Interior] {
                let mut contour = make_square_contour(0, 1.0, contour_type);
                contour.vertices = vertices.clone();
                let n = vertices.len();
                for edge in 0..n {
                    let (a, b) = (vertices[edge], vertices[(edge + 1) % n]);
                    let middle = ((a.0 + b.0) / 2.0, (a.1 + b.1) / 2.0);
                    for point in [a, middle, b] {
                        for direction in [CutDirection::Ccw, CutDirection::Cw] {
                            for lead_in_type in [LeadInType::Line, LeadInType::Arc] {
                                let pierce = make_pierce(point, edge, direction);
                                let leads = generate_lead_in_out(
                                    &contour,
                                    &pierce,
                                    &lead_config(lead_in_type),
                                );
                                for p in [leads.lead_in[0], leads.lead_out[1]] {
                                    assert_eq!(
                                        is_inside(&vertices, p),
                                        contour_type == ContourType::Interior,
                                        "{contour_type:?} {direction:?} {lead_in_type:?} \
                                         pierced at {point:?}: {p:?}"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// The arc arrives at the pierce point along the contour, in the direction
    /// of the cut, and has no jump in it.
    #[test]
    fn arc_lead_in_is_tangent_to_the_contour() {
        let contour = make_square_contour(0, 10.0, ContourType::Exterior);
        let pierce = make_pierce((0.0, -5.0), 0, CutDirection::Ccw);
        let config = LeadInConfig {
            arc_segments: 90,
            ..lead_config(LeadInType::Arc)
        };
        let arc = generate_lead_in_out(&contour, &pierce, &config).lead_in;

        // A quarter circle of radius 2 below the bottom edge, cut toward +x.
        assert!((arc[0].0 - (-2.0)).abs() < 1e-10 && (arc[0].1 - (-7.0)).abs() < 1e-10);
        let step = std::f64::consts::PI / 90.0;
        for pair in arc.windows(2) {
            let length = (pair[1].0 - pair[0].0).hypot(pair[1].1 - pair[0].1);
            assert!((length - step).abs() < 1e-4, "step of {length}");
        }
        let (from, to) = (arc[89], arc[90]);
        assert!(to.0 > from.0 && (to.1 - from.1).abs() < 0.01 * (to.0 - from.0));
    }

    #[test]
    fn test_zero_lead_out_length() {
        let contour = make_square_contour(0, 10.0, ContourType::Exterior);
        let pierce = make_pierce((-5.0, -5.0), 0, CutDirection::Ccw);
        let config = LeadInConfig {
            lead_in_type: LeadInType::Line,
            lead_in_length: 3.0,
            lead_out_length: 0.0,
            ..Default::default()
        };

        let result = generate_lead_in_out(&contour, &pierce, &config);
        assert_eq!(result.lead_in.len(), 2);
        assert!(result.lead_out.is_empty());
    }

    #[test]
    fn test_default_config() {
        let config = LeadInConfig::default();
        assert_eq!(config.lead_in_type, LeadInType::None);
        assert!((config.lead_in_length - 2.0).abs() < 1e-10);
        assert!((config.lead_out_length - 1.0).abs() < 1e-10);
        assert!((config.lead_in_angle - std::f64::consts::FRAC_PI_4).abs() < 1e-10);
    }
}
