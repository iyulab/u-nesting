//! The overlap-separation strategy: what it answers always keeps the layout
//! rules -- judged by the independent checker, which decides overlap by the
//! area of the intersection rather than by the search's own test -- and is
//! never longer than the layout it starts from.

use rand::prelude::*;
use rand::rngs::StdRng;
use u_nesting_d2::check::{check_layout, LayoutRules};
use u_nesting_d2::placement_utils::layout_density;
use u_nesting_d2::{
    Boundary2D, Config, Geometry2D, Nester2D, SolveResult, Solver, StopReason, Strategy,
};

fn config(strategy: Strategy) -> Config {
    Config::new()
        .with_strategy(strategy)
        .with_seed(1)
        .with_time_limit(0)
}

/// A star-shaped polygon around the origin: simple, usually not convex.
fn blob(rng: &mut StdRng, id: &str, radius: f64) -> Geometry2D {
    let n = rng.random_range(3..9);
    let ring = (0..n)
        .map(|k| {
            let angle = std::f64::consts::TAU * f64::from(k) / f64::from(n);
            let r = radius * rng.random_range(0.35..1.0);
            (r * angle.cos(), r * angle.sin())
        })
        .collect();
    Geometry2D::new(id).with_polygon(ring)
}

fn assert_keeps_the_rules(
    pieces: &[Geometry2D],
    boundary: &Boundary2D,
    config: &Config,
    result: &SolveResult<f64>,
    case: &str,
) {
    let rules = LayoutRules {
        spacing: config.spacing,
        margin: config.margin,
        multi_sheet: false,
    };
    let broken = check_layout(
        pieces,
        boundary,
        &rules,
        &result.placements,
        &result.unplaced,
    );
    assert!(broken.is_empty(), "{case}: {broken:?}");
}

#[test]
fn every_layout_keeps_the_rules_and_is_no_longer_than_the_greedy_one() {
    let mut rng = StdRng::seed_from_u64(11);
    let mut shorter = 0;
    for case in 0..24 {
        let pieces: Vec<Geometry2D> = (0..3)
            .map(|k| {
                let radius = rng.random_range(8.0..20.0);
                blob(&mut rng, &format!("p{k}"), radius)
                    .with_quantity(rng.random_range(1..4))
                    .with_rotations_deg(vec![0.0, 90.0, 180.0, 270.0])
                    .with_flip(rng.random_bool(0.5))
            })
            .collect();
        // Both length axes, and a strip without an end.
        let boundary = match case % 3 {
            0 => Boundary2D::rectangle(400.0, 60.0),
            1 => Boundary2D::rectangle(60.0, 400.0),
            _ => Boundary2D::strip(60.0),
        };
        let settings = |strategy| {
            config(strategy)
                .with_spacing([0.0, 1.5][case % 2])
                .with_margin([0.0, 2.0][case / 2 % 2])
        };
        let greedy = Nester2D::new(settings(Strategy::NfpGuided))
            .solve(&pieces, &boundary)
            .expect("greedy");
        let config = settings(Strategy::Separation).with_max_iterations(150);
        let result = Nester2D::new(config.clone())
            .solve(&pieces, &boundary)
            .expect("separation");
        let name = format!("case {case}");
        assert_eq!(result.placements.len(), greedy.placements.len(), "{name}");
        assert_keeps_the_rules(&pieces, &boundary, &config, &result, &name);
        let density = |r: &SolveResult<f64>| layout_density(&pieces, &r.placements, &boundary);
        assert!(
            density(&result) >= density(&greedy) - 1e-6,
            "{name}: {} < {}",
            density(&result),
            density(&greedy)
        );
        shorter += usize::from(density(&result) > density(&greedy) + 1e-3);
    }
    // It shortens layouts, rather than handing the greedy one back.
    assert!(shorter >= 12, "{shorter} of 24 shorter");
}

fn triangles() -> (Vec<Geometry2D>, Boundary2D) {
    let mut rng = StdRng::seed_from_u64(3);
    let pieces = (0..4)
        .map(|k| {
            blob(&mut rng, &format!("p{k}"), 15.0)
                .with_quantity(2)
                .with_rotations_deg(vec![0.0, 180.0])
        })
        .collect();
    (pieces, Boundary2D::rectangle(400.0, 50.0))
}

#[test]
fn the_same_seed_and_rounds_give_the_same_layout() {
    let (pieces, boundary) = triangles();
    let solve = || {
        let config = config(Strategy::Separation).with_max_iterations(120);
        let r = Nester2D::new(config)
            .solve(&pieces, &boundary)
            .expect("solved");
        let placed: Vec<_> = r
            .placements
            .iter()
            .map(|p| (p.geometry_id.clone(), p.instance, p.position.clone()))
            .collect();
        (placed, r.iterations)
    };
    assert_eq!(solve(), solve());
}

#[test]
fn a_run_says_why_it_stopped() {
    let (pieces, boundary) = triangles();
    let stop = |config: Config| {
        Nester2D::new(config)
            .solve(&pieces, &boundary)
            .expect("solved")
    };
    let base = || config(Strategy::Separation);

    let rounds = stop(base().with_max_iterations(5));
    assert_eq!(rounds.stop_reason, StopReason::IterationLimit);
    assert_eq!(rounds.iterations, Some(5));

    // The start already reaches a low target: nothing to search for.
    let target = stop(base().with_target_utilization(0.01));
    assert_eq!(target.stop_reason, StopReason::TargetReached);
    assert_eq!(target.iterations, Some(0));

    let stall = stop(base().with_stagnation_limit(3));
    assert_eq!(stall.stop_reason, StopReason::NoImprovement);

    let time = stop(base().with_stagnation_limit(0).with_time_limit(300));
    assert_eq!(time.stop_reason, StopReason::TimeLimit);
    assert!(
        time.computation_time_ms < 1_500,
        "{}",
        time.computation_time_ms
    );
}

#[test]
fn a_boundary_it_cannot_shorten_is_refused() {
    let pieces = [Geometry2D::rectangle("r", 10.0, 5.0)];
    let slanted = Boundary2D::new(vec![(0.0, 0.0), (100.0, 0.0), (80.0, 50.0), (0.0, 50.0)]);
    let holed = Boundary2D::rectangle(100.0, 50.0).with_hole(vec![
        (40.0, 20.0),
        (50.0, 20.0),
        (50.0, 30.0),
        (40.0, 30.0),
    ]);
    for boundary in [slanted, holed] {
        let error = Nester2D::new(config(Strategy::Separation))
            .solve(&pieces, &boundary)
            .expect_err("refused");
        assert!(error.to_string().contains("separation"), "{error}");
    }
    // A rectangle given as a polygon is a rectangle.
    let ring = Boundary2D::new(vec![(0.0, 0.0), (100.0, 0.0), (100.0, 50.0), (0.0, 50.0)]);
    let config = config(Strategy::Separation).with_max_iterations(20);
    assert!(Nester2D::new(config).solve(&pieces, &ring).is_ok());
}

#[test]
fn pieces_in_holes_are_refused() {
    let boundary = Boundary2D::rectangle(100.0, 50.0);
    let nester = Nester2D::new(config(Strategy::Separation));
    let nested = [Geometry2D::rectangle("r", 10.0, 5.0).with_part_in_part(true)];
    assert!(nester.solve(&nested, &boundary).is_err());
}

#[test]
fn a_layout_that_leaves_a_piece_out_is_the_greedy_one() {
    let pieces = [Geometry2D::rectangle("r", 30.0, 30.0).with_quantity(4)];
    let boundary = Boundary2D::rectangle(70.0, 40.0);
    let result = Nester2D::new(config(Strategy::Separation))
        .solve(&pieces, &boundary)
        .expect("solved");
    assert_eq!(result.placements.len(), 2);
    assert_eq!(result.unplaced.len(), 1);
}

/// Solves over sheets and returns the layout with every placement in its own
/// sheet's frame, judged by the checker.
fn over_sheets(
    pieces: &[Geometry2D],
    boundary: &Boundary2D,
    config: &Config,
    case: &str,
) -> SolveResult<f64> {
    use u_nesting_core::geometry::Boundary;
    let mut result = Nester2D::new(config.clone())
        .solve_multi_strip(pieces, boundary)
        .expect("solved");
    let (min, max) = boundary.aabb();
    for placement in &mut result.placements {
        placement.position[0] -= placement.boundary_index as f64 * (max[0] - min[0]);
    }
    let rules = LayoutRules {
        spacing: config.spacing,
        margin: config.margin,
        multi_sheet: true,
    };
    let broken = check_layout(
        pieces,
        boundary,
        &rules,
        &result.placements,
        &result.unplaced,
    );
    assert!(broken.is_empty(), "{case}: {broken:?}");
    let last = result.placements.iter().map(|p| p.boundary_index).max();
    assert_eq!(result.boundaries_used, last.map_or(0, |s| s + 1), "{case}");
    result
}

#[test]
fn shapes_take_no_more_sheets_than_the_greedy_fill_and_keep_the_rules() {
    let mut rng = StdRng::seed_from_u64(5);
    let (mut searched, mut greedy) = (0, 0);
    for case in 0..4 {
        let pieces: Vec<Geometry2D> = (0..4)
            .map(|k| {
                let radius = rng.random_range(10.0..24.0);
                blob(&mut rng, &format!("p{k}"), radius)
                    .with_quantity(rng.random_range(2..5))
                    .with_rotations_deg(vec![0.0, 90.0, 180.0, 270.0])
                    .with_flip(rng.random_bool(0.5))
            })
            .collect();
        let boundary = Boundary2D::new(vec![(5.0, 7.0), (65.0, 7.0), (65.0, 57.0), (5.0, 57.0)]);
        let settings = |strategy| {
            config(strategy)
                .with_spacing([0.0, 1.0][case % 2])
                .with_margin([0.0, 1.5][case / 2 % 2])
        };
        let name = format!("case {case}");
        let found = over_sheets(
            &pieces,
            &boundary,
            &settings(Strategy::Separation).with_max_iterations(100),
            &name,
        );
        let fill = over_sheets(&pieces, &boundary, &settings(Strategy::NfpGuided), &name);
        assert!(found.unplaced.is_empty(), "{name}");
        assert!(found.boundaries_used <= fill.boundaries_used, "{name}");
        searched += found.boundaries_used;
        greedy += fill.boundaries_used;
    }
    assert!(searched < greedy, "{searched} sheets against {greedy}");
}

fn rectangles(rng: &mut StdRng, n: usize) -> Vec<Geometry2D> {
    (0..n)
        .map(|k| {
            let (w, h) = (rng.random_range(1..=100), rng.random_range(1..=100));
            Geometry2D::rectangle(format!("r{k}"), f64::from(w), f64::from(h))
                .with_rotations_deg(vec![0.0, 90.0])
        })
        .collect()
}

#[test]
fn rectangles_take_fewer_sheets_than_the_greedy_fill_and_keep_the_rules() {
    let mut rng = StdRng::seed_from_u64(3);
    let (mut searched, mut greedy) = (0, 0);
    for case in 0..4 {
        let pieces = rectangles(&mut rng, 24);
        let (spacing, margin) = ([0.0, 2.0][case % 2], [0.0, 3.0][case / 2 % 2]);
        let room = 2.0 * margin;
        let boundary = Boundary2D::rectangle(100.0 + room, 120.0 + room);
        let settings = |strategy| config(strategy).with_spacing(spacing).with_margin(margin);
        let name = format!("case {case}");
        let base = settings(Strategy::Separation).with_max_iterations(60);
        let found = over_sheets(&pieces, &boundary, &base, &name);
        assert!(found.unplaced.is_empty(), "{name}");
        let again = over_sheets(&pieces, &boundary, &base, &name);
        let places = |r: &SolveResult<f64>| format!("{:?}", r.placements);
        assert_eq!(places(&found), places(&again), "{name}: same seed");
        searched += found.boundaries_used;
        greedy +=
            over_sheets(&pieces, &boundary, &settings(Strategy::NfpGuided), &name).boundaries_used;
    }
    assert!(searched < greedy, "{searched} sheets against {greedy}");
}

/// Pieces of which no two share a sheet need one each, however small their
/// area: the search does not look for less.
#[test]
fn pieces_that_cannot_share_a_sheet_end_the_search() {
    let pieces = [Geometry2D::rectangle("r", 51.0, 52.0)
        .with_quantity(5)
        .with_rotations_deg(vec![0.0, 90.0])];
    let boundary = Boundary2D::rectangle(100.0, 100.0);
    let result = over_sheets(&pieces, &boundary, &config(Strategy::Separation), "alone");
    assert_eq!(result.boundaries_used, 5);
    assert_eq!(result.iterations, Some(0));
    assert_eq!(result.stop_reason, StopReason::NoImprovement);
}

#[test]
fn a_piece_larger_than_a_sheet_is_left_out_and_the_rest_laid_out() {
    let boundary = Boundary2D::rectangle(100.0, 100.0);
    let triangle = Geometry2D::new("t").with_polygon(vec![(0.0, 0.0), (60.0, 0.0), (0.0, 60.0)]);
    for other in [Geometry2D::rectangle("s", 60.0, 60.0), triangle] {
        let pieces = [
            Geometry2D::rectangle("large", 150.0, 10.0),
            other.with_quantity(3),
        ];
        let config = config(Strategy::Separation).with_max_iterations(50);
        let result = over_sheets(&pieces, &boundary, &config, "too large");
        assert_eq!(result.placements.len(), 3);
        assert_eq!(result.unplaced, ["large"]);
    }
}

/// What goes on one sheet is shortened there, as without several sheets.
#[test]
fn what_fits_one_sheet_is_shortened() {
    let mut rng = StdRng::seed_from_u64(8);
    let pieces: Vec<Geometry2D> = (0..6)
        .map(|k| blob(&mut rng, &format!("p{k}"), 12.0))
        .collect();
    let boundary = Boundary2D::rectangle(300.0, 40.0);
    let density = |strategy| {
        let config = config(strategy);
        let config = match strategy {
            Strategy::Separation => config.with_max_iterations(60),
            _ => config,
        };
        let result = over_sheets(&pieces, &boundary, &config, "one sheet");
        assert_eq!(result.boundaries_used, 1);
        layout_density(&pieces, &result.placements, &boundary)
    };
    assert!(density(Strategy::Separation) > density(Strategy::NfpGuided));
}

#[test]
fn over_sheets_the_limits_are_kept() {
    let mut rng = StdRng::seed_from_u64(2);
    let boundary = Boundary2D::rectangle(100.0, 100.0);
    let shapes: Vec<Geometry2D> = (0..40)
        .map(|k| blob(&mut rng, &format!("p{k}"), 30.0))
        .collect();
    for pieces in [rectangles(&mut rng, 60), shapes] {
        let nester = Nester2D::new(
            config(Strategy::Separation)
                .with_time_limit(400)
                .with_max_iterations(u64::MAX / 100),
        );
        let started = std::time::Instant::now();
        let result = nester
            .solve_multi_strip(&pieces, &boundary)
            .expect("solved");
        assert_eq!(result.stop_reason, StopReason::TimeLimit);
        let took = started.elapsed();
        assert!(took.as_millis() < 3_000, "{took:?}");
        assert_eq!(result.placements.len(), pieces.len());
    }
}
