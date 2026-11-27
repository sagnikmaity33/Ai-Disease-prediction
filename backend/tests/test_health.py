from backend.app.main import app


def test_health_returns_ok(client):
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["app_name"] == "FedMed-AI"
    assert body["version"] == "0.1.0"
    assert body["database"] == "ok"
    assert "timestamp" in body


def test_root_lists_health_route(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["health"] == "/api/v1/health"


def test_openapi_includes_health(client):
    schema = app.openapi()
    assert "/api/v1/health" in schema["paths"]
