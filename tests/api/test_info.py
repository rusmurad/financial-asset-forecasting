from fastapi.testclient import TestClient

from app.main import app


def test_info_reports_public_classification_settings() -> None:
    with TestClient(app) as client:
        response = client.get("/info")

    assert response.status_code == 200
    info = response.json()
    assert "return" in info["description"].lower()
    assert "class" in info["description"].lower()
    assert info["classifier"] == "LogisticRegression"
    assert info["classification_horizon"] == 21
    assert info["threshold"] == 0.03


def test_swagger_documents_info_response() -> None:
    with TestClient(app) as client:
        docs = client.get("/docs")
        schema = client.get("/openapi.json")

    assert docs.status_code == 200
    assert "SwaggerUIBundle" in docs.text
    assert schema.status_code == 200
    response = schema.json()["paths"]["/info"]["get"]["responses"]["200"]
    response_schema = response["content"]["application/json"]["schema"]
    assert response_schema["$ref"] == "#/components/schemas/ServiceInfo"
