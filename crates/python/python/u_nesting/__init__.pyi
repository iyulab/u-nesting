"""Type stubs for u_nesting module."""

from typing import Any, Dict, List, Literal, Optional, TypedDict

class Geometry2D(TypedDict, total=False):
    """2D geometry input."""
    id: str
    polygon: List[List[float]]
    holes: Optional[List[List[List[float]]]]
    quantity: int
    rotations: Optional[List[float]]
    allow_flip: bool

class Boundary2D(TypedDict, total=False):
    """2D boundary input."""
    width: Optional[float]
    height: Optional[float]
    polygon: Optional[List[List[float]]]

class Geometry3D(TypedDict, total=False):
    """3D geometry input."""
    id: str
    dimensions: List[float]
    quantity: int
    mass: Optional[float]
    orientation: Optional[str]

class Boundary3D(TypedDict, total=False):
    """3D boundary input."""
    dimensions: List[float]
    max_mass: Optional[float]
    gravity: bool
    stability: bool

class Config(TypedDict, total=False):
    """Solver configuration."""
    strategy: Optional[str]
    spacing: Optional[float]
    margin: Optional[float]
    time_limit_ms: Optional[int]
    target_utilization: Optional[float]
    population_size: Optional[int]
    max_generations: Optional[int]
    max_iterations: Optional[int]
    crossover_rate: Optional[float]
    mutation_rate: Optional[float]
    seed: Optional[int]
    multi_sheet: Optional[bool]

class Placement(TypedDict):
    """One placed 2D instance."""
    id: str
    instance: int
    x: float
    y: float
    rotation: float
    """Degrees."""
    sheet_index: int
    flipped: bool

class Placement3D(TypedDict):
    """One placed 3D instance."""
    id: str
    instance: int
    bin_index: int
    x: float
    y: float
    z: float
    orientation: str
    """An axis permutation, ``"xyz"``, ``"xzy"``, ..."""

class UnplacedReason(TypedDict):
    """Why one geometry is unplaced: ``exceeds_boundary`` (no allowed rotation fits the
    sheet -- more sheets will not help), ``no_room`` (it fits; the layout was full) or, in 3D,
    ``unsupported`` (there is room, but nothing that carries it as gravity or stability asks)."""
    id: str
    reason: Literal["exceeds_boundary", "no_room", "unsupported"]

class SolveResult(TypedDict):
    """The 2D solve result, as the C ABI and WebAssembly bindings answer it.
    Every refusal is reported here, never raised."""
    version: str
    success: bool
    placements: List[Placement]
    sheets_used: int
    utilization: float
    total_requested: int
    unplaced: List[str]
    unplaced_reasons: List["UnplacedReason"]
    """Why each of ``unplaced`` is unplaced, in the same order."""
    unplaced_count: int
    all_placed: bool
    used_bounding_box: Optional[List[float]]
    """``[width, height]`` of the placed pieces' footprint; ``None`` where it is
    not defined (multi-sheet, nothing placed, a refusal) -- never ``[0, 0]``."""
    used_utilization: Optional[float]
    """Placed area over ``used_bounding_box``'s area; ``None`` exactly where it is."""
    stop_reason: Optional[
        Literal[
            "completed",
            "optimal",
            "target_reached",
            "iteration_limit",
            "no_improvement",
            "time_limit",
            "cancelled",
        ]
    ]
    """Why the run stopped; ``None`` on a refusal. ``time_limit`` means the layout
    is the best found when ``time_limit_ms`` ran out."""
    elapsed_ms: int
    error: Optional[str]
    code: Optional[str]
    """Stable reason a solve was refused (``malformed_input``, ``value_not_finite``,
    ``parameter_out_of_range``, ``invalid_geometry``, ``duplicate_id``, ...)."""
    details: Optional[Dict[str, Any]]
    """The values behind ``code``: ``parameter``, ``id``, ``index``, ``min``, ``max``, ``got``, ..."""

class PackResult(TypedDict):
    """The 3D solve result: ``SolveResult``'s keys with ``bins_used`` for
    ``sheets_used``, ``Placement3D`` placements, and no footprint fields."""
    version: str
    success: bool
    placements: List[Placement3D]
    bins_used: int
    utilization: float
    total_requested: int
    unplaced: List[str]
    unplaced_reasons: List["UnplacedReason"]
    unplaced_count: int
    all_placed: bool
    stop_reason: Optional[str]
    elapsed_ms: int
    error: Optional[str]
    code: Optional[str]
    details: Optional[Dict[str, Any]]

class Violation(TypedDict, total=False):
    """A rule the layout breaks: its stable ``code`` and the values behind it
    (``id``, ``instance``, ``other``, ``got``, ...); ``codes()["violations"]`` lists them."""
    code: str

class CheckResult(TypedDict):
    """The answer to ``check_2d`` / ``check_3d``. A layout that breaks its problem is a
    result (``feasible`` False, ``violations`` filled), not a refusal; a refused problem
    or solve result is ``success`` False with ``error`` / ``code`` / ``details``."""
    version: str
    success: bool
    error: Optional[str]
    code: Optional[str]
    details: Optional[Dict[str, Any]]
    feasible: bool
    violations: List[Violation]

def solve_2d(
    geometries: List[Geometry2D],
    boundary: Boundary2D,
    config: Optional[Config] = None,
) -> SolveResult:
    """
    Solve a 2D nesting problem.

    Args:
        geometries: List of geometry dictionaries.
        boundary: Boundary specification.
        config: Optional solver configuration.

    Returns:
        Dictionary containing solve results.
    """
    ...

def solve_3d(
    geometries: List[Geometry3D],
    boundary: Boundary3D,
    config: Optional[Config] = None,
) -> PackResult:
    """
    Solve a 3D bin packing problem.

    Args:
        geometries: List of geometry dictionaries.
        boundary: Boundary specification.
        config: Optional solver configuration.

    Returns:
        Dictionary containing solve results.
    """
    ...

class CuttingConfig(TypedDict, total=False):
    """Cutting path configuration."""
    kerf_width: float
    pierce_weight: float
    max_2opt_iterations: int
    time_limit_ms: int
    """Budget of the improvement phase; ``0`` = unlimited, default 5000."""
    rapid_speed: float
    cut_speed: float
    exterior_direction: Literal["ccw", "cw", "auto"]
    interior_direction: Literal["ccw", "cw", "auto"]
    home_position: List[float]
    pierce_candidates: int
    tolerance: float

class CuttingResult(TypedDict):
    """The answer to ``optimize_cutting_path``. Every refusal is reported here, never raised."""
    version: str
    success: bool
    error: Optional[str]
    code: Optional[str]
    details: Optional[Dict[str, Any]]
    sequence: List[Dict[str, Any]]
    """The ordered cut steps."""
    total_cut_distance: float
    total_rapid_distance: float
    total_pierces: int
    estimated_time_seconds: float
    efficiency: float
    computation_time_ms: int
    skipped_contours: List[Dict[str, Any]]
    """Contours of placed parts the plan cannot cut, and why."""

def optimize_cutting_path(
    geometries: List[Geometry2D],
    solve_result: SolveResult,
    cutting_config: Optional[CuttingConfig] = None,
) -> CuttingResult:
    """
    Optimize the cutting path of a 2D layout: the order to cut the contours of the
    placed parts, where to pierce each, and how far the head travels.

    Args:
        geometries: The geometries of the problem, as ``solve_2d`` takes them.
        solve_result: A successful ``solve_2d`` result for that problem.
        cutting_config: Optional cutting settings.
    """
    ...

def check_2d(
    geometries: List[Geometry2D],
    boundary: Boundary2D,
    solve_result: SolveResult,
    config: Optional[Config] = None,
) -> CheckResult:
    """
    Check a 2D layout against the problem it answers.

    Args:
        geometries, boundary, config: The problem, as ``solve_2d`` takes it.
        solve_result: A successful ``solve_2d`` result for that problem.

    Returns:
        ``feasible`` and every rule the layout breaks (a piece outside the sheet
        or its margin, an overlap, a spacing breach, a rotation or flip that
        was not allowed, a copy count, a piece reported unplaced that was placed).
    """
    ...

def check_3d(
    geometries: List[Geometry3D],
    boundary: Boundary3D,
    solve_result: PackResult,
    config: Optional[Config] = None,
) -> CheckResult:
    """
    Check a 3D packing against the problem it answers, as ``check_2d`` does:
    every box inside the container and its margin, no overlap or spacing breach,
    allowed orientations, one container, copies, ``max_mass``, support under
    ``gravity`` / ``stability``.
    """
    ...

def version() -> str:
    """Get the library version."""
    ...

class StrategyInfo(TypedDict):
    """One strategy of ``available_strategies()``."""
    name: str
    reads: List[str]

StrategyCatalog = TypedDict("StrategyCatalog", {"2d": List[StrategyInfo], "3d": List[StrategyInfo]})

def available_strategies() -> StrategyCatalog:
    """The strategies each dimension offers and the settings each reads.

    ``{"2d": [{"name": "blf", "reads": ["spacing", ...]}, ...], "3d": [...]}``
    -- the table a solve's refusal of a setting the strategy does not read
    (``invalid_option``) comes from, so a caller can offer only the settings
    that change the chosen strategy's run.
    """
    ...

class RefusalCode(TypedDict):
    """A refusal ``code`` and the ``details`` fields that can come with it."""
    code: str
    fields: List[str]

class ViolationCode(TypedDict):
    """A checker violation ``code``, its fields, and the checkers reporting it."""
    code: str
    fields: List[str]
    checkers: List[str]

class Codes(TypedDict):
    """One shape for every engine package's vocabulary."""
    refusals: List[RefusalCode]
    violations: List[ViolationCode]

def codes() -> Codes:
    """Every refusal ``code`` (with its ``details`` fields) and every checker violation ``code``.

    ``{"refusals": [{"code", "fields"}], "violations": [{"code", "fields", "checkers"}]}``
    -- read off the engine's own refusal and violation types, so a caller that
    translates codes can check its list against the package's.
    """
    ...
