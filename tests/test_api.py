from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import create_app


def test_homepage_serves_ui(sample_csv_path):
    client = TestClient(create_app(sample_csv_path))
    response = client.get("/")
    assert response.status_code == 200
    assert "Employee Intelligence Dashboard" in response.text
    assert "Visual insights, not raw JSON." in response.text
    assert "Views" in response.text
    assert "Dashboard status" in response.text


def test_health_endpoint(sample_csv_path):
    client = TestClient(create_app(sample_csv_path))
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_insights_endpoint_returns_sections(sample_csv_path):
    client = TestClient(create_app(sample_csv_path))
    response = client.get("/insights")
    assert response.status_code == 200
    payload = response.json()
    assert payload["dataset"]["row_count"] == 4
    assert "performance_skills" in payload["sections"]


def test_single_section_endpoint(sample_csv_path):
    client = TestClient(create_app(sample_csv_path))
    response = client.get("/insights/attrition")
    assert response.status_code == 200
    payload = response.json()
    assert payload["section"] == "attrition"
    assert "top_risk_employees" in payload["report"]
