//! # U-Nesting Core
//!
//! Core traits and abstractions for the U-Nesting spatial optimization engine.
//!
//! This crate provides the foundational types and traits that are shared between
//! the 2D nesting and 3D bin packing modules.
//!
//! ## Core Components
//!
//! - **Geometry traits**: [`Geometry`], [`Geometry2DExt`], [`Geometry3DExt`]
//! - **Boundary traits**: [`Boundary`], [`Boundary2DExt`], [`Boundary3DExt`]
//! - **Solver trait**: [`Solver`] - Common interface for all optimization algorithms
//! - **GA framework**: [`GaRunner`], [`GaProblem`] - Genetic algorithm infrastructure
//! - **BRKGA framework**: [`BrkgaRunner`], [`BrkgaProblem`] - Biased Random-Key GA
//! - **SA framework**: [`SaRunner`], [`SaProblem`] - Simulated Annealing
//! - **Transform types**: [`Transform2D`], [`Transform3D`], [`AABB2D`], [`AABB3D`]
//!
//! ## Optimization Strategies
//!
//! The [`Strategy`] enum defines available optimization algorithms:
//!
//! | Strategy | Speed | Quality | Description |
//! |----------|-------|---------|-------------|
//! | `BottomLeftFill` | Fast | Basic | Greedy bottom-left placement |
//! | `NfpGuided` | Medium | Good | NFP-based optimal positioning (2D) |
//! | `GeneticAlgorithm` | Slow | High | GA with permutation encoding |
//! | `Brkga` | Medium | High | Biased Random-Key GA |
//! | `SimulatedAnnealing` | Medium | High | Temperature-based optimization |
//! | `ExtremePoint` | Fast | Good | EP heuristic (3D only) |
//! | `BlockBuilding` | Medium | High | Grids of equal boxes in the largest empty spaces (3D only) |
//!
//! ## Configuration
//!
//! Use [`Config`] to configure solver behavior:
//!
//! ```rust
//! use u_nesting_core::{Config, Strategy};
//!
//! let config = Config::new()
//!     .with_strategy(Strategy::GeneticAlgorithm)
//!     .with_spacing(2.0)
//!     .with_margin(5.0)
//!     .with_time_limit(30000);
//! ```
//!
//! ## Feature Flags
//!
//! - `serde`: Enable serialization/deserialization support

pub mod alns;
#[cfg(feature = "serde")]
pub mod api_types;

pub mod brkga;
#[cfg(all(test, feature = "serde"))]
mod engine_card;
pub mod error;
pub mod exact;
pub mod ga;
pub mod gdrr;
pub mod geometry;
pub mod memory;
#[cfg(feature = "serde")]
mod objects_only;
pub mod placement;
pub mod result;
pub mod robust;
pub mod sa;
pub mod solver;
pub mod timing;
pub mod transform;

// Re-exports
pub use alns::{
    AlnsConfig, AlnsProblem, AlnsProgress, AlnsResult, AlnsRunner, AlnsSolution, DestroyOperatorId,
    DestroyResult, OperatorStats, RepairOperatorId, RepairResult,
};
pub use brkga::{
    BrkgaConfig, BrkgaProblem, BrkgaProgress, BrkgaResult, BrkgaRunner, RandomKeyChromosome,
};
pub use error::{Error, Result};
pub use exact::{ExactConfig, ExactResult, SolutionStatus};
pub use ga::{GaConfig, GaProblem, GaProgress, GaResult, GaRunner, Individual};
pub use gdrr::{
    GdrrConfig, GdrrProblem, GdrrProgress, GdrrResult, GdrrRunner, GdrrSolution, RecreateResult,
    RuinResult, RuinType, RuinedItem,
};
pub use geometry::{
    check_quantity, Boundary, Boundary2DExt, Boundary3DExt, Geometry, Geometry2DExt, Geometry3DExt,
    GeometryId, RotationConstraint,
};
pub use placement::Placement;
pub use result::{SolveResult, SolveSummary, StopReason, UnplacedReason};
pub use sa::{
    CoolingSchedule, NeighborhoodOperator, PermutationSolution, SaConfig, SaProblem, SaProgress,
    SaResult, SaRunner, SaSolution,
};
pub use solver::{Config, ProgressCallback, ProgressInfo, Solver, Strategy};
pub use transform::{Transform2D, Transform3D, AABB2D, AABB3D};

/// Re-exports from `u-metaheur` for direct access to generic optimization frameworks.
///
/// Consumers can use these to access the generic (domain-agnostic) metaheuristic
/// frameworks from u-metaheur, while the nesting-specific implementations in
/// this crate's `ga`, `sa`, `brkga`, `alns` modules provide nesting-tailored
/// abstractions.
pub mod metaheur {
    pub use u_metaheur::alns as generic_alns;
    pub use u_metaheur::brkga as generic_brkga;
    pub use u_metaheur::ga as generic_ga;
    pub use u_metaheur::sa as generic_sa;
}

/// Re-exports from `u-geometry` for direct access to generic computational geometry.
///
/// Consumers can use these to access domain-agnostic geometry primitives,
/// robust predicates, collision detection, and spatial indexing from u-geometry.
///
/// The nesting-specific geometry types in this crate's `geometry`, `transform`,
/// and `robust` modules are generic over `RealField` and include serde support,
/// while u-geometry provides `f64`-specialized implementations with richer
/// operations (Minkowski sum, NFP, SAT collision, spatial indexing).
///
/// ## Usage
///
/// ```rust,ignore
/// use u_nesting_core::geom;
///
/// // Access u-geometry primitives
/// let p = geom::primitives::Point2::new(1.0, 2.0);
///
/// // Access u-geometry polygon operations
/// let area = geom::polygon::signed_area(&[(0.0,0.0), (10.0,0.0), (10.0,10.0)]);
///
/// // Access u-geometry collision detection
/// let overlap = geom::collision::aabb2_overlap(&aabb_a, &aabb_b);
/// ```
pub mod geom {
    pub use u_geometry::collision;
    pub use u_geometry::inscribed;
    pub use u_geometry::minkowski;
    pub use u_geometry::nalgebra_types;
    pub use u_geometry::offset;
    pub use u_geometry::polygon;
    pub use u_geometry::primitives;
    pub use u_geometry::robust as generic_robust;
    pub use u_geometry::spatial_index;
    pub use u_geometry::transform as generic_transform;
}
