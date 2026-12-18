//! Shared JSON-to-engine service used by HTTP and language bindings.

use u_nesting_core::api_types::{
    Check2DRequest, CheckResponse, CuttingRequest, CuttingResponse, Pack3DResponse,
    PlacementResponse, Request2D, Request3D, SolveResponse, API_VERSION,
};
use u_nesting_core::geometry::Boundary;
use u_nesting_core::solver::{Config, Solver};
use u_nesting_core::{Error, SolveResult};
use u_nesting_d2::{Boundary2D, Geometry2D, Nester2D};
use u_nesting_d3::{Boundary3D, Geometry3D, Packer3D};

const WASM_BLOCKED_STRATEGIES: &[&str] = &["milp", "milpexact", "hybrid", "hybridexact"];

/// Runtime environment for strategy validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionTarget {
    /// Native execution, including HTTP and C FFI callers.
    Native,
    /// WebAssembly execution, which does not include native-only solvers.
    Wasm,
}

/// Returns the strategy lists used by the web UI.
pub fn available_strategies() -> serde_json::Value {
    serde_json::json!({
        "2d": ["blf", "nfp", "ga", "brkga", "sa", "gdrr", "alns"],
        "3d": ["blf", "ep", "ga", "brkga", "sa"]
    })
}

/// Returns API metadata consumed during web application startup.
pub fn metadata() -> serde_json::Value {
    serde_json::json!({
        "version": API_VERSION,
        "strategies": available_strategies()
    })
}

/// Parses and solves a 2D request, returning the stable JSON API response type.
pub fn solve_2d_json(json_str: &str, target: ExecutionTarget) -> SolveResponse {
    let request: Request2D = match serde_json::from_str(json_str) {
        Ok(request) => request,
        Err(error) => {
            return SolveResponse::refused(&Error::malformed(
                None,
                format!("Invalid JSON: {error}"),
            ));
        }
    };

    if target == ExecutionTarget::Wasm {
        if let Some(strategy) = request
            .config
            .as_ref()
            .and_then(|config| config.strategy.as_ref())
        {
            if WASM_BLOCKED_STRATEGIES
                .iter()
                .any(|blocked| strategy.eq_ignore_ascii_case(blocked))
            {
                return SolveResponse::refused(&Error::invalid_option(
                    "strategy",
                    format!(
                        "Strategy '{strategy}' is not available in WASM builds. Use 'blf', 'nfp', 'ga', 'brkga', 'sa', 'gdrr', or 'alns'."
                    ),
                ));
            }
        }
    }

    if let Err(error) = request.validate_sheets() {
        return SolveResponse::refused(&error);
    }
    let geometries = match Geometry2D::from_requests(request.geometries) {
        Ok(geometries) => geometries,
        Err(error) => return SolveResponse::refused(&error),
    };

    let boundary = match (
        request.boundary.width,
        request.boundary.height,
        request.boundary.polygon,
    ) {
        (Some(width), Some(height), None) => Boundary2D::rectangle(width, height),
        (None, None, Some(polygon)) => Boundary2D::new(
            polygon
                .into_iter()
                .map(|point| (point[0], point[1]))
                .collect(),
        ),
        _ => {
            return SolveResponse::refused(&Error::invalid_boundary(
                Some("boundary"),
                "give either width and height, or polygon -- not both, not one half".to_string(),
            ));
        }
    };

    let multi_sheet = request
        .config
        .as_ref()
        .and_then(|config| config.multi_sheet)
        .unwrap_or(false);
    let config = match request
        .config
        .as_ref()
        .map_or_else(|| Ok(Config::default()), |config| config.to_config())
    {
        Ok(config) => config,
        Err(error) => return SolveResponse::refused(&error),
    };

    let nester = Nester2D::new(config);
    if !request.additional_sheets.is_empty() {
        return nester
            .solve_sheet_inventory(&geometries, &boundary, &request.additional_sheets, None)
            .unwrap_or_else(|error| SolveResponse::refused(&error));
    }
    let solved = if multi_sheet {
        nester.solve_multi_strip(&geometries, &boundary)
    } else {
        nester.solve(&geometries, &boundary)
    };

    match solved {
        Ok(mut result) => {
            if multi_sheet {
                let (boundary_min, boundary_max) = boundary.aabb();
                result.to_boundary_local(boundary_max[0] - boundary_min[0]);
            }

            build_solve_response(result)
        }
        Err(error) => SolveResponse::refused(&error),
    }
}

/// Checks a layout using the same boundary and inventory rules as solving.
pub fn check_2d(request: Check2DRequest) -> CheckResponse {
    u_nesting_d2::check::check_2d(request)
}

/// Parses and solves a 3D request, returning the stable JSON API response type.
pub fn solve_3d_json(json_str: &str, target: ExecutionTarget) -> Pack3DResponse {
    let request: Request3D = match serde_json::from_str(json_str) {
        Ok(request) => request,
        Err(error) => {
            return Pack3DResponse::refused(&Error::malformed(
                None,
                format!("Invalid JSON: {error}"),
            ));
        }
    };

    if target == ExecutionTarget::Wasm {
        if let Some(strategy) = request
            .config
            .as_ref()
            .and_then(|config| config.strategy.as_ref())
        {
            if WASM_BLOCKED_STRATEGIES
                .iter()
                .any(|blocked| strategy.eq_ignore_ascii_case(blocked))
            {
                return Pack3DResponse::refused(&Error::invalid_option(
                    "strategy",
                    format!(
                        "Strategy '{strategy}' is not available in WASM builds. Use 'blf', 'ep', 'ga', 'brkga', or 'sa'."
                    ),
                ));
            }
        }
    }

    let geometries = match Geometry3D::from_requests(request.geometries) {
        Ok(geometries) => geometries,
        Err(error) => return Pack3DResponse::refused(&error),
    };

    let mut boundary = Boundary3D::new(
        request.boundary.dimensions[0],
        request.boundary.dimensions[1],
        request.boundary.dimensions[2],
    );
    if let Some(max_mass) = request.boundary.max_mass {
        boundary = boundary.with_max_mass(max_mass);
    }
    boundary = boundary
        .with_gravity(request.boundary.gravity)
        .with_stability(request.boundary.stability);

    let config = match request
        .config
        .as_ref()
        .map_or_else(|| Ok(Config::default()), |config| config.to_config())
    {
        Ok(config) => config,
        Err(error) => return Pack3DResponse::refused(&error),
    };

    match Packer3D::new(config).solve(&geometries, &boundary) {
        Ok(result) => u_nesting_d3::build_pack3d_response(&result, &geometries),
        Err(error) => Pack3DResponse::refused(&error),
    }
}

/// Parses and optimizes a cutting-path request.
pub fn optimize_cutting_path_json(json_str: &str) -> CuttingResponse {
    let request: CuttingRequest = match serde_json::from_str(json_str) {
        Ok(request) => request,
        Err(error) => {
            return CuttingResponse::refused(&Error::malformed(
                None,
                format!("Invalid JSON: {error}"),
            ));
        }
    };

    if !request.solve_result.success {
        return CuttingResponse::refused(&Error::invalid_option(
            "solve_result",
            "the solve result is a refusal (success: false); give a successful one to cut"
                .to_string(),
        ));
    }

    let geometries = match Geometry2D::from_requests(request.geometries) {
        Ok(geometries) => geometries,
        Err(error) => return CuttingResponse::refused(&error),
    };

    let mut solve_result = SolveResult::<f64>::new();
    for placement in &request.solve_result.placements {
        solve_result.placements.push(u_nesting_core::Placement {
            geometry_id: placement.geometry_id.clone(),
            instance: placement.instance,
            position: vec![placement.x, placement.y],
            rotation: vec![placement.rotation.to_radians()],
            boundary_index: placement.sheet_index,
            mirrored: placement.flipped,
            rotation_index: None,
        });
    }
    solve_result.boundaries_used = request.solve_result.sheets_used;
    solve_result.utilization = request.solve_result.utilization;

    let config =
        match u_nesting_cutting::CuttingConfig::from_request(request.cutting_config.as_ref()) {
            Ok(config) => config,
            Err(error) => return CuttingResponse::refused(&error),
        };
    match u_nesting_cutting::optimize_cutting_path(&solve_result, &geometries, &config) {
        Ok(result) => result.to_response(),
        Err(error) => CuttingResponse::refused(&error),
    }
}

pub fn build_solve_response(result: SolveResult<f64>) -> SolveResponse {
    let placements = result
        .placements
        .iter()
        .cloned()
        .map(PlacementResponse::from)
        .collect();
    let mut response: SolveResponse = result.into();
    response.placements = placements;
    response
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solves_a_2d_request() {
        let request = r#"{"geometries":[{"id":"part","polygon":[[0,0],[10,0],[10,10],[0,10]]}],"boundary":{"width":20,"height":20},"config":{"strategy":"blf"}}"#;
        let response = solve_2d_json(request, ExecutionTarget::Native);
        assert!(response.success, "{:?}", response.error);
        assert_eq!(response.placements.len(), 1);
    }

    #[test]
    fn solves_a_3d_request() {
        let request = r#"{"geometries":[{"id":"box","dimensions":[2,3,4]}],"boundary":{"dimensions":[10,10,10]},"config":{"strategy":"ep"}}"#;
        let response = solve_3d_json(request, ExecutionTarget::Native);
        assert!(response.success, "{:?}", response.error);
        assert_eq!(response.placements.len(), 1);
    }

    #[test]
    fn rejects_unknown_request_fields() {
        let request = r#"{"geometries":[],"boundary":{"width":10,"height":10},"unexpected":true}"#;
        let response = solve_2d_json(request, ExecutionTarget::Native);
        assert!(!response.success);
        assert!(response.error.unwrap().contains("unexpected"));
    }

    #[test]
    fn wasm_refuses_native_only_strategies() {
        let request = r#"{"geometries":[],"boundary":{"width":10,"height":10},"config":{"strategy":"hybridexact"}}"#;
        let response = solve_2d_json(request, ExecutionTarget::Wasm);
        assert!(!response.success);
        assert!(response.error.unwrap().contains("not available in WASM"));
    }

    #[test]
    fn metadata_contains_version_and_strategy_lists() {
        let metadata = metadata();
        assert_eq!(metadata["version"], API_VERSION);
        assert!(metadata["strategies"]["2d"].as_array().is_some());
        assert!(metadata["strategies"]["3d"].as_array().is_some());
    }

    /// Three 40 x 30 parts do not fit the 50 x 35 default sheet together, so the
    /// solve takes the larger additional sheet for the rest.
    fn inventory_request(extra: &str) -> String {
        let part = |id: &str| format!(r#"{{"id":"{id}","polygon":[[0,0],[40,0],[40,30],[0,30]]}}"#);
        format!(
            r#"{{"geometries":[{},{},{}],"boundary":{{"width":50,"height":35}},{extra}"config":{{"strategy":"blf","multi_sheet":true}}}}"#,
            part("a"),
            part("b"),
            part("c")
        )
    }

    #[test]
    fn solves_with_additional_sheets_and_reports_each_sheet() {
        let request = inventory_request(r#""additional_sheets":[{"id":"big","width":90,"height":35}],"#);
        let response = solve_2d_json(&request, ExecutionTarget::Native);
        assert!(response.success, "{:?}", response.error);
        assert_eq!(response.placements.len(), 3);
        assert_eq!(response.sheets.len(), response.sheets_used);
        assert!(response.sheets.iter().any(|s| s.source_id.as_deref() == Some("big")));
        // Every sheet names its real size; the default copy is 50 x 35.
        for s in &response.sheets {
            let expected = if s.source_id.is_some() { (90.0, 35.0) } else { (50.0, 35.0) };
            assert_eq!((s.width, s.height), expected);
        }
    }

    #[test]
    fn a_mixed_sheet_result_passes_the_layout_check() {
        let request = inventory_request(r#""additional_sheets":[{"id":"big","width":90,"height":35}],"#);
        let response = solve_2d_json(&request, ExecutionTarget::Native);
        assert!(response.success, "{:?}", response.error);
        let check = serde_json::json!({
            "problem": serde_json::from_str::<serde_json::Value>(&request).unwrap(),
            "solve_result": serde_json::to_value(&response).unwrap(),
        });
        let verdict = check_2d(serde_json::from_value(check).expect("check request"));
        assert!(verdict.success, "{:?}", verdict.error);
        assert!(verdict.violations.is_empty(), "{:?}", verdict.violations);
    }

    #[test]
    fn refuses_bad_inventories() {
        for extra in [
            r#""additional_sheets":[{"id":"x","width":0,"height":10}],"#,
            r#""additional_sheets":[{"id":"x","width":10,"height":10},{"id":"x","width":20,"height":20}],"#,
            r#""additional_sheets":[{"id":" ","width":10,"height":10}],"#,
        ] {
            let response = solve_2d_json(&inventory_request(extra), ExecutionTarget::Native);
            assert!(!response.success, "{extra} should be refused");
        }
        // Additional sheets need multi_sheet.
        let request = r#"{"geometries":[{"id":"a","polygon":[[0,0],[5,0],[5,5],[0,5]]}],"boundary":{"width":10,"height":10},"additional_sheets":[{"id":"x","width":10,"height":10}]}"#;
        assert!(!solve_2d_json(request, ExecutionTarget::Native).success);
    }
}
