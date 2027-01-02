//! Block building: what it packs for, how it ends, and that every packing
//! keeps the rules of its container.

use proptest::prelude::*;
use u_nesting_d3::check::{check_packing, PackingRules};
use u_nesting_d3::{
    Boundary3D, Config, Geometry3D, OrientationConstraint, Packer3D, SolveResult, Solver,
    StopReason, Strategy,
};

fn config() -> Config {
    Config::default()
        .with_strategy(Strategy::BlockBuilding)
        .with_time_limit(0)
        .with_max_iterations(50)
        .with_seed(1)
}

fn pack(config: Config, boxes: &[Geometry3D], container: &Boundary3D) -> SolveResult<f64> {
    Packer3D::new(config)
        .solve(boxes, container)
        .expect("solved")
}

/// More boxes than the container holds, of sizes that do not tile it.
fn crowded() -> (Vec<Geometry3D>, Boundary3D) {
    let boxes = [(31.0, 22.0, 13.0), (27.0, 17.0, 15.0), (41.0, 11.0, 9.0)]
        .iter()
        .enumerate()
        .map(|(i, &(w, d, h))| Geometry3D::new(format!("b{i}"), w, d, h).with_quantity(40))
        .collect();
    (boxes, Boundary3D::new(100.0, 70.0, 60.0))
}

#[test]
fn equal_boxes_that_tile_the_container_fill_it() {
    // 4 x 3 x 5 of one, and a slab of the other on what is left of the length.
    let boxes = [
        Geometry3D::new("a", 20.0, 20.0, 10.0).with_quantity(60),
        Geometry3D::new("b", 5.0, 30.0, 25.0).with_quantity(4),
    ];
    let result = pack(config(), &boxes, &Boundary3D::new(85.0, 60.0, 50.0));
    assert!(result.all_placed(), "{:?}", result.unplaced);
    assert!((result.utilization - 1.0).abs() < 1e-9);
    assert_eq!(result.stop_reason, StopReason::Completed);
}

#[test]
fn copies_of_one_box_are_cut_from_the_room() {
    let container = Boundary3D::new(405.0, 265.0, 190.0);
    let of = |n: usize, mass: f64| {
        [Geometry3D::new("a", 93.0, 38.0, 54.0)
            .with_quantity(n)
            .with_mass(mass)]
    };
    let one = || config().with_max_iterations(1);
    let full = pack(one(), &of(200, 1.0), &container);
    assert!(full.placements.len() >= 102, "{}", full.placements.len());

    // As many as were asked for, or as the mass limit lets in, and no more.
    for n in 95..=102 {
        assert!(pack(one(), &of(n, 1.0), &container).all_placed(), "{n}");
    }
    let limited = container.clone().with_max_mass(300.0);
    assert_eq!(pack(one(), &of(200, 3.0), &limited).placements.len(), 100);

    // Spacing and margin are kept: the same room, and a gap after each box.
    let apart = one().with_spacing(2.0).with_margin(3.0);
    let boxes = of(200, 1.0);
    let result = pack(apart, &boxes, &container);
    let rules = PackingRules {
        spacing: 2.0,
        margin: 3.0,
    };
    let violations = check_packing(
        &boxes,
        &container,
        &rules,
        &result.placements,
        &result.unplaced,
    );
    assert!(violations.is_empty(), "{violations:?}");
}

#[test]
fn it_packs_for_volume_where_the_other_searches_count_boxes() {
    let boxes = [
        Geometry3D::new("small", 3.0, 3.0, 3.0).with_quantity(27),
        Geometry3D::new("large", 10.0, 10.0, 10.0),
    ];
    let container = Boundary3D::new(10.0, 10.0, 10.0);
    let result = pack(config(), &boxes, &container);
    assert_eq!(result.placements.len(), 1);
    assert_eq!(result.placements[0].geometry_id, "large");
    let counted = pack(
        config().with_strategy(Strategy::SimulatedAnnealing),
        &boxes,
        &container,
    );
    assert_eq!(counted.placements.len(), 27);
}

#[test]
fn a_run_ends_on_its_budget_or_on_a_stall() {
    let (boxes, container) = crowded();
    let result = pack(config(), &boxes, &container);
    assert_eq!(result.stop_reason, StopReason::IterationLimit);
    assert_eq!(result.iterations, Some(50));

    let mut stalled = config().with_max_iterations(1_000_000);
    stalled.stagnation_limit = Some(20);
    let result = pack(stalled, &boxes, &container);
    assert_eq!(result.stop_reason, StopReason::NoImprovement);
}

#[test]
fn more_fills_never_pack_less_and_a_seed_repeats_its_packing() {
    let (boxes, container) = crowded();
    let run = |fills| pack(config().with_max_iterations(fills), &boxes, &container);
    let (one, many) = (run(1), run(300));
    assert!(
        many.utilization > one.utilization,
        "{} fills nothing better",
        300
    );
    let again = run(300);
    assert_eq!(many.placements.len(), again.placements.len());
    for (a, b) in many.placements.iter().zip(&again.placements) {
        assert_eq!(
            (&a.geometry_id, a.instance, &a.position, a.rotation_index),
            (&b.geometry_id, b.instance, &b.position, b.rotation_index)
        );
    }
}

/// Where the mass runs out before the room, the light boxes are worth more.
#[test]
fn a_mass_limit_is_kept_and_spent_on_the_lighter_volume() {
    let boxes = [
        Geometry3D::new("lead", 10.0, 10.0, 10.0)
            .with_quantity(8)
            .with_mass(50.0),
        Geometry3D::new("foam", 9.0, 9.0, 9.0)
            .with_quantity(8)
            .with_mass(1.0),
    ];
    let container = Boundary3D::new(20.0, 20.0, 20.0).with_max_mass(60.0);
    let result = pack(config(), &boxes, &container);
    let mass: f64 = result
        .placements
        .iter()
        .map(|p| if p.geometry_id == "lead" { 50.0 } else { 1.0 })
        .sum();
    assert!(mass <= 60.0, "{mass}");
    assert_eq!(result.placements.len(), 8, "one of lead, seven of foam");
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(150))]

    #[test]
    fn every_packing_keeps_every_rule(
        sizes in prop::collection::vec((3.0..40.0f64, 3.0..40.0f64, 3.0..40.0f64, 1usize..12, 0usize..3, 0.1..9.0f64), 1..7),
        (w, d, h) in (30.0..90.0f64, 30.0..90.0f64, 30.0..90.0f64),
        spacing in prop_oneof![Just(0.0), 0.1..3.0f64],
        margin in prop_oneof![Just(0.0), 0.1..4.0f64],
        support in 0usize..3,
        limit in proptest::option::of(5.0..200.0f64),
        seed in 0u64..1000,
    ) {
        let turns = [OrientationConstraint::Any, OrientationConstraint::Upright, OrientationConstraint::Fixed];
        let boxes: Vec<Geometry3D> = sizes
            .iter()
            .enumerate()
            .map(|(i, &(x, y, z, n, t, m))| {
                Geometry3D::new(format!("b{i}"), x, y, z)
                    .with_quantity(n)
                    .with_orientation(turns[t])
                    .with_mass(m)
            })
            .collect();
        let mut container = Boundary3D::new(w, d, h)
            .with_gravity(support == 1)
            .with_stability(support == 2);
        if let Some(limit) = limit {
            container = container.with_max_mass(limit);
        }
        let config = config()
            .with_max_iterations(8)
            .with_seed(seed)
            .with_spacing(spacing)
            .with_margin(margin);
        let result = pack(config, &boxes, &container);
        let violations = check_packing(
            &boxes,
            &container,
            &PackingRules { spacing, margin },
            &result.placements,
            &result.unplaced,
        );
        prop_assert!(violations.is_empty(), "{violations:?}");
    }
}
