from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_readiness_endpoint_when_all_artifacts_exist():
    with (
        patch("app.main.SENTIMENT_MODEL_PATH", Path(__file__)),
        patch("app.main.SENTIMENT_VECTORIZER_PATH", Path(__file__)),
        patch("app.main.SPAM_MODEL_PATH", Path(__file__)),
        patch("app.main.SPAM_VECTORIZER_PATH", Path(__file__)),
    ):
        response = client.get("/ready")

    assert response.status_code == 200
    assert response.json()["status"] == "ready"


def test_readiness_endpoint_returns_503_when_an_artifact_is_missing():
    with (
        patch("app.main.SENTIMENT_MODEL_PATH", Path("/missing/sentiment-model.joblib")),
        patch("app.main.SENTIMENT_VECTORIZER_PATH", Path(__file__)),
        patch("app.main.SPAM_MODEL_PATH", Path(__file__)),
        patch("app.main.SPAM_VECTORIZER_PATH", Path(__file__)),
    ):
        response = client.get("/ready")

    assert response.status_code == 503
    assert response.json()["detail"] == "Required model artifacts are unavailable."
    assert "/missing/" not in response.text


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


def test_whitespace_only_text_is_rejected():
    response = client.post("/predict/spam", json={"text": "   \n\t "})
    assert response.status_code == 422


def test_oversized_text_is_rejected_before_inference():
    response = client.post("/predict/sentiment", json={"text": "x" * 10_001})
    assert response.status_code == 422


def test_outer_whitespace_is_normalized():
    with patch("app.main.predict_sentiment", return_value="Positive") as predict:
        response = client.post(
            "/predict/sentiment",
            json={"text": "  A valid review  "},
        )

    assert response.status_code == 200
    assert response.json()["input"] == "A valid review"
    predict.assert_called_once_with("A valid review")


def test_missing_model_does_not_expose_server_path():
    with patch("app.main.predict_sentiment", side_effect=FileNotFoundError("/private/server/path/model.joblib")):
        response = client.post(
            "/predict/sentiment",
            json={"text": "A valid review"},
        )

    assert response.status_code == 500
    assert response.json()["detail"] == "Required model artifacts are unavailable."
    assert "/private/server/path" not in response.text


@pytest.mark.parametrize(
    ("endpoint", "predictor"),
    [
        ("/predict/sentiment", "app.main.predict_sentiment"),
        ("/predict/spam", "app.main.predict_spam"),
    ],
)
def test_unexpected_prediction_failure_returns_safe_error(endpoint, predictor):
    sensitive_error = "database password=do-not-leak /private/model/path"

    with patch(predictor, side_effect=RuntimeError(sensitive_error)):
        response = client.post(endpoint, json={"text": "A valid input"})

    assert response.status_code == 500
    assert response.json()["detail"] == "Prediction service failed."
    assert sensitive_error not in response.text
    assert "/private/model/path" not in response.text
