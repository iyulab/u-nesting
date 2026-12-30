//! Packs the OR-Library container loading problems (`thpack1` to `thpack7`,
//! Bischoff & Ratcliff 1995): one container, as much volume as possible.
//!
//! `<file> <strategy> <none|stability> <first> <last> <ms>` runs problems
//! `first` to `last` of a file (from 1) and prints one line each: the problem,
//! the volume filled in percent, boxes packed, seconds, fills or iterations,
//! and the checker's violations.
//!
//! The files say of each dimension whether it may stand upright. The packer
//! knows any, upright or fixed, so a box with some but not all allowed is held
//! upright: a narrower choice, and the packing stays valid for the problem.
use std::time::Instant;
use u_nesting_core::solver::{Config, Dimension, Solver, Strategy};
use u_nesting_d3::check::{check_packing, PackingRules};
use u_nesting_d3::geometry::OrientationConstraint;
use u_nesting_d3::{Boundary3D, Geometry3D, Packer3D};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let text = std::fs::read_to_string(&args[1]).expect("file");
    let mut numbers = text
        .split_whitespace()
        .map(|w| w.parse::<f64>().expect("number"));
    let mut next = || numbers.next().expect("a number");
    let strategy = Strategy::parse(&args[2]).expect("strategy");
    let number = |i: usize| args[i].parse::<usize>().expect("number");
    let (first, last) = (number(4), number(5));
    let problems = next() as usize;
    for problem in 1..=problems {
        next();
        next();
        let boundary =
            Boundary3D::new(next(), next(), next()).with_stability(args[3] == "stability");
        let boxes: Vec<Geometry3D> = (0..next() as usize)
            .map(|_| {
                let v: [f64; 8] = std::array::from_fn(|_| next());
                let orientation = if v[2] + v[4] + v[6] == 3.0 {
                    OrientationConstraint::Any
                } else {
                    OrientationConstraint::Upright
                };
                Geometry3D::new((v[0] as usize).to_string(), v[1], v[3], v[5])
                    .with_quantity(v[7] as usize)
                    .with_orientation(orientation)
            })
            .collect();
        if !(first..=last).contains(&problem) {
            continue;
        }
        let mut config = Config::default()
            .with_strategy(strategy)
            .with_time_limit(number(6) as u64);
        if strategy.reads_setting(Dimension::ThreeD, "seed") {
            config = config.with_seed(1);
        }
        if strategy.reads_setting(Dimension::ThreeD, "stagnation_limit") {
            // The clock ends the run, not a budget.
            config.stagnation_limit = Some(0);
        }
        if strategy.reads_setting(Dimension::ThreeD, "max_iterations") {
            config.max_iterations = Some(u64::MAX);
        }
        if strategy.reads_setting(Dimension::ThreeD, "max_generations") {
            config.max_generations = Some(u32::MAX);
        }
        let started = Instant::now();
        let result = Packer3D::new(config)
            .solve(&boxes, &boundary)
            .expect("solve");
        let violations = check_packing(
            &boxes,
            &boundary,
            &PackingRules::default(),
            &result.placements,
            &result.unplaced,
        );
        println!(
            "{problem} {:.2} {} {:.1} {} {}",
            100.0 * result.utilization,
            result.placements.len(),
            started.elapsed().as_secs_f64(),
            result
                .iterations
                .or(result.generations.map(u64::from))
                .unwrap_or(0),
            violations.len()
        );
    }
}
