# NLP Intelligence Platform

Python NLP project for sentiment analysis, SMS spam detection, and REST API inference.

## Features
- Sentiment prediction
- SMS spam detection
- FastAPI REST endpoints
- Pydantic input validation
- Automated pytest tests

## Setup
Activate environment: `.\nlp_env\Scripts\Activate.ps1`
Install dependencies: `python -m pip install -r requirements.txt`.

## Run API
`python -m uvicorn app.main:app --reload`

## API Documentation
- Swagger UI: http://127.0.0.1:8000/docs
- ReDoc: http://127.0.0.1:8000/redoc
- Health: http://127.0.0.1:8000/health

## Endpoints
- POST `/predict/sentiment` with JSON `{"text": "I loved this movie!"}`
- POST `/predict/spam` with JSON `{"text": "You won a free prize!"}`

## Run Tests
`python -m pytest -v`
