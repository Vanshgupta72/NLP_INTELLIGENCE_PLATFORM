from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from src.predict import predict_sentiment, predict_spam

app = FastAPI(
    title="NLP Intelligence Platform API",
    description="Sentiment analysis and spam detection API",
    version="1.0.0",
)


class PredictionRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Text to analyze")


@app.get("/health")
def health_check():
    return {"status": "healthy", "service": "NLP Intelligence Platform"}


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
