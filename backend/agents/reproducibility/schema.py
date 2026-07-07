"""ARE schema — all dataclasses for the Automated Reproducibility Engine pipeline."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional


def _new_id() -> str:
    return str(uuid.uuid4())[:12]


# ── enumerations ──────────────────────────────────────────────────────────────


class SimType(str, Enum):
    ODE                = "ode"
    PDE                = "pde"
    MONTE_CARLO        = "monte_carlo"
    MOLECULAR_DYNAMICS = "molecular_dynamics"
    FEM                = "fem"
    FDTD               = "fdtd"
    N_BODY             = "n_body"
    QUANTUM            = "quantum"
    STATISTICAL        = "statistical"
    OPTIMIZATION       = "optimization"
    AGENT_BASED        = "agent_based"
    OTHER              = "other"


class ParameterType(str, Enum):
    PHYSICAL_CONSTANT  = "physical_constant"
    MODEL_PARAMETER    = "model_parameter"
    INITIAL_CONDITION  = "initial_condition"
    BOUNDARY_CONDITION = "boundary_condition"
    SOLVER_SETTING     = "solver_setting"
    GRID_PARAMETER     = "grid_parameter"
    HYPERPARAMETER     = "hyperparameter"
    OTHER              = "other"


class AREStage(str, Enum):
    PENDING              = "pending"
    PAPER_ANALYSIS       = "paper_analysis"
    EQUATION_EXTRACTION  = "equation_extraction"
    PARAMETER_EXTRACTION = "parameter_extraction"
    SIMULATION_PLANNING  = "simulation_planning"
    CONFIG_GENERATION    = "config_generation"
    SIMULATION_EXECUTION = "simulation_execution"
    RESULT_EXTRACTION    = "result_extraction"
    COMPARISON           = "comparison"
    DISCREPANCY_ANALYSIS = "discrepancy_analysis"
    REPORT_GENERATION    = "report_generation"
    COMPLETED            = "completed"
    FAILED               = "failed"


# ── Stage 1 ───────────────────────────────────────────────────────────────────


@dataclass
class PaperAnalysis:
    paper_id: str
    title: str
    authors: List[str]                 = field(default_factory=list)
    year: Optional[int]                = None
    journal: str                       = ""
    physics_field: str                 = ""
    keywords: List[str]                = field(default_factory=list)
    abstract: str                      = ""
    methodology_text: str              = ""
    results_text: str                  = ""
    computational_sections: List[Dict] = field(default_factory=list)
    full_text: str                     = ""
    page_count: int                    = 0
    missing_sections: List[str]        = field(default_factory=list)


# ── Stage 2 ───────────────────────────────────────────────────────────────────


@dataclass
class ExtractedEquation:
    equation_id: str          = field(default_factory=_new_id)
    latex: str                = ""
    equation_number: str      = ""
    equation_type: str        = "other"
    variables: Dict[str, str] = field(default_factory=dict)
    units: Dict[str, str]     = field(default_factory=dict)
    dependencies: List[str]   = field(default_factory=list)
    domain: str               = ""
    location: str             = ""
    context: str              = ""
    provenance: str           = ""


# ── Stage 3 ───────────────────────────────────────────────────────────────────


@dataclass
class Parameter:
    param_id: str             = field(default_factory=_new_id)
    name: str                 = ""
    symbol: str               = ""
    value: Optional[Any]      = None
    units: str                = ""
    confidence: float         = 0.0
    location: str             = ""
    context: str              = ""
    param_type: ParameterType = ParameterType.OTHER
    is_missing: bool          = False
    missing_reason: str       = ""
    ambiguous: bool           = False
    ambiguity_note: str       = ""


# ── Stage 4 ───────────────────────────────────────────────────────────────────


@dataclass
class SimulationPlan:
    sim_type: SimType               = SimType.OTHER
    backend_function: Optional[str] = None
    confidence: float               = 0.0
    is_supported: bool              = False
    unsupported_reason: str         = ""
    required_parameters: List[str]  = field(default_factory=list)
    missing_parameters: List[str]   = field(default_factory=list)
    routing_keywords: List[str]     = field(default_factory=list)


# ── Stage 5 ───────────────────────────────────────────────────────────────────


@dataclass
class SimConfig:
    solver: str                         = ""
    parameters: Dict[str, Dict]         = field(default_factory=dict)
    initial_conditions: Dict[str, Any]  = field(default_factory=dict)
    boundary_conditions: Dict[str, Any] = field(default_factory=dict)
    time_config: Dict[str, Any]         = field(default_factory=dict)
    grid_config: Dict[str, Any]         = field(default_factory=dict)
    precision: str                      = "float64"
    query_string: str                   = ""
    provenance_notes: List[str]         = field(default_factory=list)


# ── Stage 6 ───────────────────────────────────────────────────────────────────


@dataclass
class SimResult:
    success: bool                    = False
    function_called: str             = ""
    numerical_result: Optional[Any]  = None
    outputs: Dict[str, Any]          = field(default_factory=dict)
    execution_time_s: float          = 0.0
    warnings: List[str]              = field(default_factory=list)
    error: Optional[str]             = None
    convergence_info: Dict[str, Any] = field(default_factory=dict)
    plot_path: Optional[str]         = None
    csv_path: Optional[str]          = None


# ── Stage 7 ───────────────────────────────────────────────────────────────────


@dataclass
class PublishedResult:
    result_id: str               = field(default_factory=_new_id)
    result_type: str             = "value"
    identifier: str              = ""
    description: str             = ""
    values: List[float]          = field(default_factory=list)
    units: str                   = ""
    error_bars: List[float]      = field(default_factory=list)
    location: str                = ""
    context: str                 = ""
    extraction_confidence: float = 0.0


# ── Stage 8 ───────────────────────────────────────────────────────────────────


@dataclass
class Comparison:
    comparison_id: str                    = field(default_factory=_new_id)
    sim_output_key: str                   = ""
    published_result_id: str              = ""
    published_identifier: str             = ""
    absolute_error: Optional[float]       = None
    relative_error: Optional[float]       = None
    rmse: Optional[float]                 = None
    mae: Optional[float]                  = None
    correlation: Optional[float]          = None
    percentage_deviation: Optional[float] = None
    within_tolerance: bool                = False
    tolerance_used: float                 = 0.05
    match_quality: str                    = "no_match"


# ── Stage 9 ───────────────────────────────────────────────────────────────────


@dataclass
class Discrepancy:
    discrepancy_id: str   = field(default_factory=_new_id)
    comparison_id: str    = ""
    cause_type: str       = "other"
    description: str      = ""
    evidence: str         = ""
    severity: str         = "minor"
    suggested_action: str = ""


# ── Stage 10 — final report ───────────────────────────────────────────────────


@dataclass
class ReproducibilityReport:
    run_id: str                          = field(default_factory=_new_id)
    paper_id: str                        = ""
    paper_title: str                     = ""
    overall_status: str                  = "Insufficient Data"
    confidence: float                    = 0.0
    score: float                         = 0.0
    score_breakdown: Dict[str, float]    = field(default_factory=dict)
    simulation_success: bool             = False
    equations_extracted: int             = 0
    parameters_extracted: int            = 0
    parameters_missing: int              = 0
    figures_matched: int                 = 0
    figures_total: int                   = 0
    tables_matched: int                  = 0
    tables_total: int                    = 0
    avg_numerical_error: Optional[float] = None
    largest_discrepancy_identifier: str  = ""
    discrepancies: List[Discrepancy]     = field(default_factory=list)
    missing_information: List[str]       = field(default_factory=list)
    recommendations: List[str]           = field(default_factory=list)
    diagnostic_message: str              = ""
    created_at: str                      = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
