from pathlib import Path

from backend.app.config import Settings
from backend.app.federated.flower import FlowerSupport
from backend.app.research import runner
from backend.app.research.schemas import ResearchExperimentConfig
from backend.app.utils.enums import ClientId
from backend.scripts.run_research_experiment import build_parser, config_from_args


def _settings(tmp_path) -> Settings:
    return Settings(mlflow_tracking_uri=f"file://{tmp_path}/tracking")


def test_research_runner_runs_all_experiments_with_multi_seed_summary(tmp_path):
    config = ResearchExperimentConfig(
        row_count=90,
        seeds=[11, 12],
        rounds=1,
        local_epochs=1,
        centralized_epochs=1,
        n_estimators=2,
        max_depth=3,
        backend="stdlib",
        use_mlflow=False,
        output_dir=str(tmp_path / "results"),
    )

    result = runner.run_research_experiments(config, settings=_settings(tmp_path))

    assert len(result.results) == 12
    assert {item.experiment_id for item in result.results} == {
        "E1",
        "E2",
        "E3",
        "E4",
        "E5",
        "E6",
    }
    assert len({item.id for item in result.results}) == 12
    assert set(result.summary) == {"E1", "E2", "E3", "E4", "E5", "E6"}
    assert all(
        "mean" in values and "std" in values
        for metric in result.summary.values()
        for values in metric.values()
    )
    assert all(
        item.tracking_path and Path(item.tracking_path).exists() for item in result.results
    )

    federated = [
        item for item in result.results if item.experiment_id in {"E5", "E6"}
    ]
    assert all(len(item.round_history) == 1 for item in federated)
    assert all(len(item.client_metrics) == len(ClientId) for item in federated)
    assert all(item.backend_used == "stdlib" for item in federated)
    assert all(item.fallback_reason is None for item in federated)
    assert (tmp_path / "results" / "research_run.json").exists()
    assert (tmp_path / "results" / "comparison_report.json").exists()


def test_research_runner_records_auto_fallback(monkeypatch, tmp_path):
    monkeypatch.setattr(
        runner,
        "flower_support",
        lambda: FlowerSupport(available=False, reason="ray missing"),
    )
    config = ResearchExperimentConfig(
        row_count=60,
        seeds=[11],
        experiments=["E5"],
        rounds=1,
        local_epochs=1,
        centralized_epochs=1,
        backend="auto",
        use_mlflow=False,
        output_dir=str(tmp_path / "results"),
    )

    result = runner.run_research_experiments(config, settings=_settings(tmp_path))
    experiment = result.results[0]

    assert experiment.execution_mode == "stdlib_fedavg_fallback"
    assert experiment.backend_used == "stdlib"
    assert experiment.fallback_reason and "ray missing" in experiment.fallback_reason
    assert experiment.flower_version is None


def test_research_runner_requires_csv_for_pima(tmp_path):
    config = ResearchExperimentConfig(dataset_kind="pima", output_dir=str(tmp_path / "results"))

    try:
        runner.run_research_experiments(config, settings=_settings(tmp_path))
    except ValueError as exc:
        assert "pima_csv" in str(exc)
    else:
        raise AssertionError("pima dataset without a CSV path should fail")


def test_cli_builds_validated_config():
    namespace = build_parser().parse_args(
        [
            "--dataset-kind",
            "synthetic",
            "--seeds",
            "7",
            "8",
            "--experiments",
            "E5",
            "E6",
            "--backend",
            "auto",
            "--no-mlflow",
            "--output-dir",
            "/tmp/research-cli-test",
        ]
    )

    config = config_from_args(namespace)

    assert config.seeds == [7, 8]
    assert config.experiments == ["E5", "E6"]
    assert config.backend == "auto"
    assert config.use_mlflow is False
