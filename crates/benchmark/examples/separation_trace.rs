//! Runs the separation strategy for a fixed number of rounds and prints what
//! came out and how long it took: `<file> <seed> <rounds>`. The hash covers
//! every placement bit for bit, so two builds that search alike print the same.
use std::hash::{DefaultHasher, Hash, Hasher};
use u_nesting_benchmark::{DatasetParser, Shape};
use u_nesting_core::solver::{Config, Solver, Strategy};
use u_nesting_d2::{Boundary2D, Geometry2D, Nester2D};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (file, seed, rounds) = (
        &args[1],
        args[2].parse().expect("seed"),
        args[3].parse().expect("rounds"),
    );
    let dataset = DatasetParser::new().parse_file(file).expect("dataset");
    let pieces: Vec<Geometry2D> = dataset
        .expand_items()
        .iter()
        .map(|item| {
            let ring = match &item.shape {
                Shape::SimplePolygon(p) => p,
                Shape::PolygonWithHoles { outer, .. } => outer,
                Shape::MultiPolygon(p) => &p[0],
            };
            Geometry2D::new(format!("piece_{}", item.piece_id))
                .with_polygon(ring.iter().map(|[x, y]| (*x, *y)).collect())
                .with_rotations_deg(item.allowed_orientations.clone())
        })
        .collect();
    let area: f64 = pieces
        .iter()
        .map(u_nesting_core::geometry::Geometry::measure)
        .sum();
    let height = dataset.strip_height;
    let boundary = Boundary2D::rectangle((area / height * 5.0).max(height * 2.0), height);
    let config = Config {
        strategy: Strategy::Separation,
        time_limit_ms: 0,
        max_iterations: Some(rounds),
        seed: Some(seed),
        ..Config::default()
    };
    let started = std::time::Instant::now();
    let result = Nester2D::new(config)
        .solve(&pieces, &boundary)
        .expect("solve");
    let mut hash = DefaultHasher::new();
    for p in &result.placements {
        p.geometry_id.hash(&mut hash);
        for v in p.position.iter().chain(&p.rotation) {
            v.to_bits().hash(&mut hash);
        }
    }
    println!(
        "{},{seed},{:?},total {:?},search {} ms,empty {:?},{:016x}",
        dataset.name,
        result.iterations,
        started.elapsed(),
        result.computation_time_ms,
        result.best_fitness,
        hash.finish()
    );
}
