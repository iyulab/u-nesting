//! Gravity and stability are conditions of where a box may go, not a filter
//! on a finished packing: every strategy stacks, with or without a spacing,
//! and says when a box was left out for want of support.

use u_nesting_core::solver::{Config, Dimension, Solver, Strategy};
use u_nesting_core::UnplacedReason;
use u_nesting_d3::check::{check_packing, PackingRules};
use u_nesting_d3::{Boundary3D, Geometry3D, OrientationConstraint, Packer3D};

fn config(strategy: Strategy) -> Config {
    let mut config = Config::default().with_strategy(strategy);
    if strategy.reads_setting(Dimension::ThreeD, "population_size") {
        config = config.with_population_size(8).with_max_generations(5);
    }
    if strategy.reads_setting(Dimension::ThreeD, "max_iterations") {
        config = config.with_max_iterations(200);
    }
    if strategy.reads_setting(Dimension::ThreeD, "seed") {
        config = config.with_seed(3);
    }
    config
}

#[test]
fn boxes_stack_under_gravity_and_stability_with_a_spacing() {
    // Two layers of four: 10 + 0.5 + 10 across, 10 + 10 up.
    let cubes = [Geometry3D::new("cube", 10.0, 10.0, 10.0).with_quantity(8)];
    let size = || Boundary3D::new(20.5, 20.5, 20.0);
    for boundary in [size().with_gravity(true), size().with_stability(true)] {
        for strategy in Strategy::offered(Dimension::ThreeD) {
            let result = Packer3D::new(config(strategy).with_spacing(0.5))
                .solve(&cubes, &boundary)
                .expect("packed");
            assert_eq!(result.placements.len(), 8, "{strategy:?}");
            assert!(result.unplaced.is_empty(), "{strategy:?}");
        }
    }
    // Without them the spacing is kept above a box too: one layer.
    let result = Packer3D::new(config(Strategy::ExtremePoint).with_spacing(0.5))
        .solve(&cubes, &size())
        .expect("packed");
    assert_eq!(result.placements.len(), 4);
}

/// Boxes of uneven heights, so a flat second layer would float above the low
/// ones: every packing passes the checker, which judges support on its own.
#[test]
fn packings_of_uneven_boxes_keep_every_rule() {
    let mut state = 11u64;
    let mut next = |lo: u64, hi: u64| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (lo + (state >> 33) % (hi - lo + 1)) as f64
    };
    for round in 0..12 {
        let geometries: Vec<_> = (0..7)
            .map(|i| {
                Geometry3D::new(format!("g{i}"), next(8, 30), next(8, 30), next(5, 25))
                    .with_quantity(3)
            })
            .collect();
        let size = Boundary3D::new(60.0, 50.0, 60.0);
        let boundary = if round % 2 == 0 {
            size.with_gravity(true)
        } else {
            size.with_stability(true)
        };
        let (spacing, margin) = ([0.0, 0.7, 2.0][round % 3], [0.0, 1.3][round % 2]);
        for strategy in Strategy::offered(Dimension::ThreeD) {
            let result = Packer3D::new(config(strategy).with_spacing(spacing).with_margin(margin))
                .solve(&geometries, &boundary)
                .expect("packed");
            let violations = check_packing(
                &geometries,
                &boundary,
                &PackingRules { spacing, margin },
                &result.placements,
                &result.unplaced,
            );
            assert!(
                violations.is_empty(),
                "{round} {strategy:?}: {violations:?}"
            );
            assert!(
                result.placements.iter().any(|p| p.position[2] > margin),
                "{round} {strategy:?} stacked nothing"
            );
        }
    }
}

#[test]
fn a_box_nothing_carries_is_unsupported_and_a_full_container_has_no_room() {
    // A post fills the middle of the floor; the lid is wider than the room
    // beside it and rests on a quarter of its base at most.
    let boxes = [
        Geometry3D::new("post", 10.0, 20.0, 10.0).with_orientation(OrientationConstraint::Fixed),
        Geometry3D::new("lid", 20.0, 20.0, 5.0).with_orientation(OrientationConstraint::Fixed),
    ];
    let reasons = |boundary: Boundary3D| {
        Packer3D::new(config(Strategy::BottomLeftFill))
            .solve(&boxes, &boundary)
            .expect("packed")
            .unplaced_reasons
    };
    let lid = |reason| vec![("lid".to_string(), reason)];
    let size = |height| Boundary3D::new(20.0, 20.0, height);
    assert_eq!(
        reasons(size(15.0).with_stability(true)),
        lid(UnplacedReason::Unsupported)
    );
    assert_eq!(
        reasons(size(12.0).with_stability(true)),
        lid(UnplacedReason::NoRoom)
    );
    assert!(reasons(size(15.0).with_gravity(true)).is_empty());
}
