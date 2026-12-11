import logging

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from src.predict import (
    SENTIMENT_MODEL_PATH,
    SENTIMENT_VECTORIZER_PATH,
    SPAM_MODEL_PATH,
    SPAM_VECTORIZER_PATH,
    predict_sentiment,
    predict_spam,
)


logger = logging.getLogger(__name__)

app = FastAPI(
    title="NLP Intelligence Platform API",
    description="Sentiment analysis and spam detection API",
    version="1.0.0",
)


class PredictionRequest(BaseModel):
    # Keep request size bounded before it reaches vectorization/model inference.
    text: str = Field(..., min_length=1, max_length=10_000, description="Text to analyze")

    @field_validator("text")
    @classmethod
    def text_must_not_be_blank(cls, value: str) -> str:
        # Reject whitespace-only requests and normalize outer whitespace.
        value = value.strip()
        if not value:
            raise ValueError("Text must not be blank.")
        return value


@app.get("/health")
def health_check():
    """Liveness probe: confirms that the API process is responding."""
    return {"status": "healthy", "service": "NLP Intelligence Platform"}


@app.get("/ready")
def readiness_check():
    """Readiness probe: verify that all model and vectorizer files are present."""
    required_artifacts = {
        "sentiment_model": SENTIMENT_MODEL_PATH,
        "sentiment_vectorizer": SENTIMENT_VECTORIZER_PATH,
        "spam_model": SPAM_MODEL_PATH,
        "spam_vectorizer": SPAM_VECTORIZER_PATH,
    }
    missing = [
        artifact_name
        for artifact_name, artifact_path in required_artifacts.items()
        if not artifact_path.is_file()
    ]

    if missing:
        logger.error("Model readiness check failed; missing artifacts: %s", missing)
        raise HTTPException(
            status_code=503,
            detail="Required model artifacts are unavailable.",
        )

    return {"status": "ready", "service": "NLP Intelligence Platform"}


@app.post("/predict/sentiment")
def sentiment_prediction(request: PredictionRequest):
    try:
        result = predict_sentiment(request.text)
        return {"input": request.text, "prediction": result}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=500,
            detail="Required model artifacts are unavailable.",
        ) from exc
    except Exception as exc:
        # Keep internal model/runtime details in server logs, not API responses.
        logger.exception("Sentiment prediction failed.")
        raise HTTPException(
            status_code=500,
            detail="Prediction service failed.",
        ) from exc


@app.post("/predict/spam")
def spam_prediction(request: PredictionRequest):
    try:
        result = predict_spam(request.text)
        return {"input": request.text, "prediction": result}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=500,
            detail="Required model artifacts are unavailable.",
        ) from exc
    except Exception as exc:
        # Keep internal model/runtime details in server logs, not API responses.
        logger.exception("Spam prediction failed.")
        raise HTTPException(
            status_code=500,
            detail="Prediction service failed.",
        ) from exc
