"""Tests for the optional Flower 1.x adapter and its compatibility guards."""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from backend.app.config import Settings
from backend.app.data import generate_dataset_artifacts
from backend.app.federated import FlowerUnavailable, flower_support, run_federated_experiment
from backend.app.federated.flower import _client_index
from backend.app.schemas.training import TrainingConfiguration


def test_flower_support_rejects_wrong_major(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(sys.modules, "flwr", SimpleNamespace(__version__="2.1.0"))
    support = flower_support()
    assert support.available is False
    assert support.version == "2.1.0"
    assert "only 1.x" in (support.reason or "")


def test_flower_support_accepts_one_x(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(sys.modules, "flwr", SimpleNamespace(__version__="1.13.0"))
    support = flower_support()
    assert support.available is True
    assert support.version == "1.13.0"


def test_explicit_flower_backend_requires_flower_1x(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    data_dir = generate_dataset_artifacts(tmp_path / "data", seed=5, row_count=120, test_size=0.2)
    from backend.app.federated import simulation

    def unavailable(*args: object, **kwargs: object):
        raise FlowerUnavailable("flwr is not installed")

    monkeypatch.setattr(simulation, "run_flower_simulation", unavailable)
    configuration = TrainingConfiguration(
        rounds=1, local_epochs=1, hidden_dims=[4], dropout=0.0, seed=5
    )
    with pytest.raises(FlowerUnavailable, match="flwr is not installed"):
        run_federated_experiment(
            experiment_name="explicit_flower",
            datasets_dir=data_dir.root,
            configuration=configuration,
            settings=Settings(
                mlflow_tracking_uri=str(tmp_path / "mlruns"),
                artifacts_dir=tmp_path / "artifacts",
            ),
            backend="flower",
            use_mlflow=False,
        )


def test_client_index_maps_flower_identifiers():
    assert _client_index("1") == 0
    assert _client_index("3") == 2
    assert _client_index(SimpleNamespace(node_config={"partition-id": 2})) == 2
    assert _client_index(SimpleNamespace(node_config={}, cid="2")) == 1


class _FakeArray:
    def __init__(self, values: Any) -> None:
        self.values = [float(value) for value in values]

    def tolist(self) -> list[float]:
        return list(self.values)


class _FakeParameters:
    def __init__(self, arrays: list[_FakeArray]) -> None:
        self.arrays = arrays


class _FakeFitResult:
    def __init__(self, num_examples: int, parameters: _FakeParameters, metrics: dict) -> None:
        self.num_examples = num_examples
        self.parameters = parameters
        self.metrics = metrics


class _FakeNumPyClient:
    def to_client(self) -> _FakeNumPyClient:
        return self


class _FakeFedAvg:
    def __init__(self, **kwargs: Any) -> None:
        self.parameters = kwargs["initial_parameters"]
        self.on_fit_config_fn = kwargs["on_fit_config_fn"]

    def aggregate_fit(self, server_round: int, results: list, failures: list) -> tuple:
        total = sum(result[1].num_examples for result in results)
        width = len(self.parameters.arrays[0].tolist())
        averaged = [
            sum(
                result[1].num_examples * result[1].parameters.arrays[0].tolist()[index]
                for result in results
            )
            / total
            for index in range(width)
        ]
        self.parameters = _FakeParameters([_FakeArray(averaged)])
        return self.parameters, {}


def _fake_start_simulation(
    *,
    client_fn: Any,
    num_clients: int,
    config: Any,
    strategy: _FakeFedAvg,
) -> None:
    for server_round in range(1, config.num_rounds + 1):
        results = []
        for client_index in range(1, num_clients + 1):
            client = client_fn(str(client_index))
            fit = client.fit(client.get_parameters(), strategy.on_fit_config_fn(server_round))
            results.append(
                (str(client_index), _FakeFitResult(fit[1], _FakeParameters(fit[0]), fit[2]))
            )
        strategy.aggregate_fit(server_round, results, [])


def _install_fake_flower(monkeypatch: pytest.MonkeyPatch) -> None:
    """Install a minimal legacy Flower 1.x API double for adapter coverage."""
    flwr = ModuleType("flwr")
    flwr.__version__ = "1.13.0"
    client_module = ModuleType("flwr.client")
    client_module.NumPyClient = _FakeNumPyClient
    common = ModuleType("flwr.common")
    common.ndarrays_to_parameters = lambda arrays: _FakeParameters(list(arrays))
    common.parameters_to_ndarrays = lambda parameters: parameters.arrays
    server_module = ModuleType("flwr.server")
    server_module.ServerConfig = lambda num_rounds: SimpleNamespace(num_rounds=num_rounds)
    strategy_module = ModuleType("flwr.server.strategy")
    strategy_module.FedAvg = _FakeFedAvg
    simulation_module = ModuleType("flwr.simulation")
    simulation_module.start_simulation = _fake_start_simulation

    for name, module in {
        "flwr": flwr,
        "flwr.client": client_module,
        "flwr.common": common,
        "flwr.server": server_module,
        "flwr.server.strategy": strategy_module,
        "flwr.simulation": simulation_module,
        "numpy": SimpleNamespace(
            asarray=lambda values, dtype=None: _FakeArray(values), float64=float
        ),
    }.items():
        monkeypatch.setitem(sys.modules, name, module)


def test_flower_engine_path_records_rounds_via_fake_1x_api(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    _install_fake_flower(monkeypatch)
    data_dir = generate_dataset_artifacts(tmp_path / "data", seed=5, row_count=120, test_size=0.2)
    configuration = TrainingConfiguration(
        rounds=2, local_epochs=1, hidden_dims=[4], dropout=0.0, seed=5
    )

    result = run_federated_experiment(
        experiment_name="fake_flower",
        datasets_dir=data_dir.root,
        configuration=configuration,
        settings=Settings(
            mlflow_tracking_uri=str(tmp_path / "mlruns"),
            artifacts_dir=tmp_path / "artifacts",
        ),
        backend="auto",
        use_mlflow=False,
    )

    assert result.backend == "flower"
    assert result.flower_version == "1.13.0"
    assert result.fallback_reason is None
    assert [item.round_number for item in result.rounds] == [1, 2]
    assert len(result.rounds[0].client_metrics) == 3
