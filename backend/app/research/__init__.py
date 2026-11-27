"""Reproducible research experiment layer for FedMed-AI."""

from backend.app.research.agent_validation import (
    AgentValidationReport,
    ValidationCheck,
    validate_agent_output,
)
from backend.app.research.datasets import (
    PIMA_FEATURE_BOUNDS,
    PIMA_FEATURE_NAMES,
    PIMA_VERSION,
    DatasetKind,
    PreparedResearchDataset,
    ResearchDataset,
    feature_matrix,
    labels,
    load_pima_csv,
    load_synthetic_research_dataset,
    prepare_research_dataset,
    rows_hash,
)
from backend.app.research.design import EXPERIMENT_SPECS, VALID_COMPARISONS, ExperimentSpec
from backend.app.research.runner import run_research_experiments
from backend.app.research.schemas import (
    ExperimentResult,
    ResearchExperimentConfig,
    ResearchRunResult,
)

__all__ = [
    "AgentValidationReport",
    "EXPERIMENT_SPECS",
    "ExperimentResult",
    "ExperimentSpec",
    "DatasetKind",
    "PIMA_FEATURE_BOUNDS",
    "PIMA_FEATURE_NAMES",
    "PIMA_VERSION",
    "PreparedResearchDataset",
    "ResearchDataset",
    "ResearchExperimentConfig",
    "ResearchRunResult",
    "VALID_COMPARISONS",
    "ValidationCheck",
    "feature_matrix",
    "labels",
    "load_pima_csv",
    "load_synthetic_research_dataset",
    "prepare_research_dataset",
    "rows_hash",
    "run_research_experiments",
    "validate_agent_output",
]
