"""Run reproducible E1-E6 research experiments from the command line."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from typing import Any, get_args

from backend.app.research.datasets import DatasetKind
from backend.app.research.runner import run_research_experiments
from backend.app.research.schemas import (
    ResearchExperimentConfig,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-kind", choices=list(get_args(DatasetKind)), default="synthetic"
    )
    parser.add_argument("--pima-csv")
    parser.add_argument("--row-count", type=int, default=600)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument(
        "--experiments",
        nargs="+",
        choices=["E1", "E2", "E3", "E4", "E5", "E6"],
        default=["E1", "E2", "E3", "E4", "E5", "E6"],
    )
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--hidden-dims", type=int, nargs="+", default=[16])
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--centralized-epochs", type=int, default=30)
    parser.add_argument("--n-estimators", type=int, default=10)
    parser.add_argument("--max-depth", type=int, default=5)
    parser.add_argument("--backend", choices=["stdlib", "flower", "auto"], default="stdlib")
    parser.add_argument("--output-dir", default="./research_results")
    parser.add_argument("--mlflow", action=argparse.BooleanOptionalAction, default=True)
    return parser


def config_from_args(namespace: argparse.Namespace) -> ResearchExperimentConfig:
    payload: dict[str, Any] = {
        "dataset_kind": namespace.dataset_kind,
        "pima_csv": namespace.pima_csv,
        "row_count": namespace.row_count,
        "test_size": namespace.test_size,
        "seeds": namespace.seeds,
        "experiments": namespace.experiments,
        "rounds": namespace.rounds,
        "local_epochs": namespace.local_epochs,
        "batch_size": namespace.batch_size,
        "learning_rate": namespace.learning_rate,
        "hidden_dims": namespace.hidden_dims,
        "dropout": namespace.dropout,
        "centralized_epochs": namespace.centralized_epochs,
        "n_estimators": namespace.n_estimators,
        "max_depth": namespace.max_depth,
        "backend": namespace.backend,
        "use_mlflow": namespace.mlflow,
        "output_dir": namespace.output_dir,
    }
    return ResearchExperimentConfig.model_validate(payload)


def main(argv: Sequence[str] | None = None) -> int:
    namespace = build_parser().parse_args(argv)
    config: ResearchExperimentConfig = config_from_args(namespace)
    result = run_research_experiments(config)
    print(
        json.dumps(
            {
                "config_hash": result.config["config_hash"],
                "runs": len(result.results),
                "summary": result.summary,
                "output_dir": config.output_dir,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
