//! Packs the literature's 3D bin packing instances into as few bins as the
//! packer needs when it fills one container at a time and carries on with the
//! boxes left over -- it packs one container per call.
//!
//! `<strategy> <none|gravity|stability> <class> <boxes> <first> <last> <ms>`
//! runs instances `first` to `last`, `ms` for a whole instance, and prints a
//! JSON line per instance with every placement, for a checker of its own.
use std::time::Instant;
use u_nesting_benchmark::{Dataset3D, InstanceClass};
use u_nesting_core::geometry::Geometry;
use u_nesting_core::solver::{Config, Solver, Strategy};
use u_nesting_d3::geometry::OrientationConstraint;
use u_nesting_d3::{Boundary3D, Geometry3D, Packer3D};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let strategy = match args[1].as_str() {
        "blf" => Strategy::BottomLeftFill,
        "ep" => Strategy::ExtremePoint,
        "block" => Strategy::BlockBuilding,
        "ga" => Strategy::GeneticAlgorithm,
        "brkga" => Strategy::Brkga,
        "sa" => Strategy::SimulatedAnnealing,
        other => panic!("unknown strategy {other}"),
    };
    let class = InstanceClass::all()
        .into_iter()
        .find(|c| c.id() == args[3])
        .expect("class");
    let number = |i: usize| args[i].parse::<u64>().expect("number");
    let budget = number(7);

    for instance in number(5)..=number(6) {
        let dataset = Dataset3D::generate(class, number(4) as usize, instance as u32);
        let (width, depth, height) = dataset.engine_bin();
        let boundary = Boundary3D::new(width, depth, height)
            .with_gravity(args[2] == "gravity")
            .with_stability(args[2] == "stability");
        let mut left: Vec<Geometry3D> = dataset
            .items
            .iter()
            .map(|item| {
                let (w, d, h) = item.engine_dimensions();
                Geometry3D::new(item.id.to_string(), w, d, h)
                    .with_orientation(OrientationConstraint::Fixed)
            })
            .collect();
        let volume: f64 = dataset.total_item_volume();
        let mut volume_left = volume;
        let started = Instant::now();
        let mut bins = Vec::new();
        while !left.is_empty() {
            // The time left, shared over the bins the volume left asks for at
            // a filling of 60 %.
            let expected = (volume_left / dataset.bin_volume() / 0.6).ceil().max(1.0);
            let remaining = (budget as f64 - started.elapsed().as_millis() as f64).max(1.0);
            let config = Config {
                strategy,
                time_limit_ms: (remaining / expected).ceil() as u64,
                seed: Some(instance),
                ..Config::default()
            };
            let result = Packer3D::new(config)
                .solve(&left, &boundary)
                .expect("solve");
            assert!(!result.placements.is_empty(), "an empty bin");
            let placed: Vec<(usize, f64, f64, f64)> = result
                .placements
                .iter()
                .map(|p| {
                    let id = p.geometry_id.parse().expect("id");
                    (id, p.position[0], p.position[1], p.position[2])
                })
                .collect();
            left.retain(|g| !placed.iter().any(|(id, ..)| g.id() == &id.to_string()));
            volume_left -= placed
                .iter()
                .map(|(id, ..)| dataset.items[*id].volume())
                .sum::<f64>();
            bins.push(placed);
        }
        println!(
            "{}",
            serde_json::json!({
                "strategy": args[1], "condition": args[2], "class": class.id(),
                "n": dataset.items.len(), "instance": instance,
                "ms": started.elapsed().as_millis() as u64,
                "bins": bins.len(), "side": width, "packing": bins,
            })
        );
    }
}
