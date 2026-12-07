from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_sentiment_endpoint():
    response = client.post(
        "/predict/sentiment",
        json={"text": "I absolutely loved this movie!"},
    )
    assert response.status_code == 200
    assert response.json()["prediction"] in {"Positive", "Negative"}


def test_spam_endpoint():
    response = client.post(
        "/predict/spam",
        json={"text": "Congratulations! You won a free prize. Call now!"},
    )
    assert response.status_code == 200
    assert response.json()["prediction"] in {"SPAM", "HAM"}


def test_empty_text_is_rejected():
    response = client.post("/predict/sentiment", json={"text": ""})
    assert response.status_code == 422


def test_missing_model_does_not_expose_server_path():
    with patch("app.main.predict_sentiment", side_effect=FileNotFoundError("/private/server/path/model.joblib")):
        response = client.post(
            "/predict/sentiment",
            json={"text": "A valid review"},
        )

    assert response.status_code == 500
    assert response.json()["detail"] == "Required model artifacts are unavailable."
    assert "/private/server/path" not in response.text
