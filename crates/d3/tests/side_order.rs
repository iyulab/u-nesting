//! The order in which the sides of a box are written is not part of the
//! problem: it changes no strategy's packing.

use u_nesting_core::geometry::Geometry;
use u_nesting_d3::check::{check_packing, PackingRules};
use u_nesting_d3::{
    Boundary3D, Config, Geometry3D, OrientationConstraint, Packer3D, Solver, Strategy,
};

const STRATEGIES: [Strategy; 6] = [
    Strategy::BottomLeftFill,
    Strategy::ExtremePoint,
    Strategy::BlockBuilding,
    Strategy::GeneticAlgorithm,
    Strategy::Brkga,
    Strategy::SimulatedAnnealing,
];

const ORDERS: [[usize; 3]; 6] = [
    [0, 1, 2],
    [0, 2, 1],
    [1, 0, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
];

fn config(strategy: Strategy) -> Config {
    Config::default()
        .with_strategy(strategy)
        .with_time_limit(0)
        .with_max_iterations(100)
        .with_max_generations(5)
        .with_population_size(10)
        .with_seed(3)
}

/// The corner and the size of every box packed.
fn packed(config: &Config, boxes: &[Geometry3D], container: &Boundary3D) -> Vec<[f64; 6]> {
    let result = Packer3D::new(config.clone())
        .solve(boxes, container)
        .expect("solved");
    let rules = PackingRules {
        spacing: 0.0,
        margin: 0.0,
    };
    let violations = check_packing(
        boxes,
        container,
        &rules,
        &result.placements,
        &result.unplaced,
    );
    assert!(violations.is_empty(), "{violations:?}");
    result
        .placements
        .iter()
        .map(|p| {
            let geometry = boxes
                .iter()
                .find(|g| *g.id() == p.geometry_id)
                .expect("known");
            let size = geometry.dimensions_for_orientation(p.rotation_index.expect("turned"));
            let at = &p.position;
            [at[0], at[1], at[2], size.x, size.y, size.z]
        })
        .collect()
}

#[test]
fn the_order_of_the_sides_changes_no_packing() {
    let container = Boundary3D::new(81.0, 53.0, 38.0);
    for strategy in STRATEGIES {
        let config = config(strategy);
        let write = |order: [usize; 3]| {
            [([19.0, 8.0, 11.0], 30), ([14.0, 14.0, 6.0], 20)]
                .iter()
                .enumerate()
                .map(|(i, &(s, n))| {
                    Geometry3D::new(format!("b{i}"), s[order[0]], s[order[1]], s[order[2]])
                        .with_quantity(n)
                })
                .collect::<Vec<_>>()
        };
        let first = packed(&config, &write(ORDERS[0]), &container);
        for order in ORDERS {
            assert_eq!(
                first,
                packed(&config, &write(order), &container),
                "{strategy:?} {order:?}"
            );
        }
    }
}

#[test]
fn an_upright_box_may_trade_its_width_and_depth_only() {
    let container = Boundary3D::new(81.0, 53.0, 38.0);
    for strategy in STRATEGIES {
        let config = config(strategy);
        let of = |w: f64, d: f64| {
            [Geometry3D::new("b", w, d, 11.0)
                .with_quantity(60)
                .with_orientation(OrientationConstraint::Upright)]
        };
        let first = packed(&config, &of(19.0, 8.0), &container);
        assert_eq!(
            first,
            packed(&config, &of(8.0, 19.0), &container),
            "{strategy:?}"
        );
        assert!(first.iter().all(|b| b[5] == 11.0));
    }
}

#[test]
fn three_boxes_that_fit_are_found_by_every_search() {
    let container = Boundary3D::new(5.0, 4.0, 3.0);
    let boxes = [Geometry3D::new("b", 3.0, 3.0, 2.0).with_quantity(3)];
    for strategy in &STRATEGIES[1..] {
        assert_eq!(
            packed(&config(*strategy), &boxes, &container).len(),
            3,
            "{strategy:?}"
        );
    }
}
