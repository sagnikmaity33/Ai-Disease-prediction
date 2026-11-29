from backend.app.data import FEATURE_NAMES


def test_openapi_includes_phase_six_routes(client):
    paths = client.get("/openapi.json").json()["paths"]
    for path in (
        "/api/v1/datasets",
        "/api/v1/experiments",
        "/api/v1/predictions",
        "/api/v1/reports",
        "/api/v1/monitoring",
        "/api/v1/agents/analyze",
    ):
        assert path in paths


def test_openapi_includes_prediction_list_method(client):
    methods = client.get("/openapi.json").json()["paths"]["/api/v1/predictions"]
    assert "get" in methods


def test_dataset_generate_and_quality(client):
    created = client.post("/api/v1/datasets/generate")
    assert created.status_code == 200
    dataset_id = created.json()["id"]
    quality = client.get(f"/api/v1/datasets/{dataset_id}/quality")
    assert quality.status_code == 200
    assert quality.json()["schema_valid"] is True


def test_experiment_create_and_agent_analysis(client):
    datasets = client.get("/api/v1/datasets").json()
    payload = {
        "name": "api smoke experiment",
        "dataset_id": datasets[0]["id"],
        "description": "created by API test",
        "partition_strategy": "iid",
        "configuration": {"rounds": 1, "local_epochs": 1},
    }
    created = client.post("/api/v1/experiments", json=payload)
    assert created.status_code == 201
    experiment = created.json()
    assert experiment["status"] == "pending"

    analyzed = client.post(
        "/api/v1/agents/analyze",
        json={"experiment_id": experiment["id"], "max_retries": 0},
    )
    assert analyzed.status_code == 200
    assert analyzed.json()["status"] == "completed"

    reports = client.get("/api/v1/reports", params={"experiment_id": experiment["id"]})
    assert reports.status_code == 200
    assert len(reports.json()) >= 1


def test_prediction_and_monitoring(client):
    features = {name: 1.0 for name in FEATURE_NAMES}
    predicted = client.post("/api/v1/predictions", json={"features": features})
    assert predicted.status_code == 200
    body = predicted.json()
    assert body["experimental"] is True
    assert 0.0 <= body["risk_probability"] <= 1.0

    stored = client.get(f"/api/v1/predictions/{body['prediction_id']}")
    assert stored.status_code == 200
    assert "features" not in stored.json()

    history = client.get("/api/v1/predictions")
    assert history.status_code == 200
    entries = history.json()
    assert isinstance(entries, list)
    assert body["prediction_id"] in [entry["id"] for entry in entries]
    assert all("features" not in entry for entry in entries)

    monitoring = client.get("/api/v1/monitoring")
    assert monitoring.status_code == 200
    assert monitoring.json()["limitations"]
