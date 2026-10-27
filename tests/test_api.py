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
