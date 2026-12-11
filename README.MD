# NLP Intelligence Platform

[![NLP Platform CI](https://github.com/Vanshgupta72/NLP_INTELLIGENCE_PLATFORM/actions/workflows/python-ci.yml/badge.svg)](https://github.com/Vanshgupta72/NLP_INTELLIGENCE_PLATFORM/actions/workflows/python-ci.yml)

A Python-based NLP project that combines **sentiment classification**, **SMS spam detection**, and a **FastAPI inference API**. It demonstrates a practical classical-NLP workflow: preprocessing, TF-IDF feature extraction, saved scikit-learn estimators, inference, and API-level validation.

## Implemented capabilities

### Sentiment analysis
- Binary IMDb review sentiment classification: Positive / Negative.
- Text preprocessing through the project's NLTK-based preprocessing module.
- TF-IDF feature transformation and a saved Logistic Regression model/vectorizer.

### SMS spam detection
- Binary SMS classification: SPAM / HAM.
- Dedicated TF-IDF vectorizer and saved classifier artifacts.
- The inference path transforms the submitted message and returns the predicted class.

### REST API

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Liveness: confirms the API process responds |
| GET | `/ready` | Readiness: verifies all required model/vectorizer files exist |
| POST | `/predict/sentiment` | Predict sentiment from text |
| POST | `/predict/spam` | Classify a message as spam or ham |

Example request:

```json
{
  "text": "I really enjoyed this product."
}
```

Example response shape:

```json
{
  "input": "I really enjoyed this product.",
  "prediction": "Positive"
}
```

The API validates that text is non-empty, rejects whitespace-only input, and limits request text to 10,000 characters. Interactive Swagger and ReDoc documentation are available at `/docs` and `/redoc` while the API is running.

## Architecture

The current inference flow is:

```mermaid
flowchart TD
    A[Client request] --> B[FastAPI endpoint]
    B --> C[Pydantic input validation]
    C --> D{Task}
    D -->|Sentiment| E[Sentiment preprocessing]
    D -->|Spam detection| F[SMS message text]
    E --> G[Cached TF-IDF vectorizer]
    F --> H[Cached spam TF-IDF vectorizer]
    G --> I[Sentiment classifier]
    H --> J[Spam classifier]
    I --> K[JSON prediction response]
    J --> K
```

Model and vectorizer artifacts are loaded from the repository's `models/` directory and cached in-process to avoid repeatedly deserializing them for each request.

## Repository structure

```text
.
├── app/
│   └── main.py                 # FastAPI application and request validation
├── src/
│   ├── data_loader.py          # IMDb archive loader
│   ├── preprocessing.py        # Sentiment text preprocessing
│   ├── feature_extraction.py   # TF-IDF feature extraction
│   ├── sentiment_*.py          # Sentiment experiments and evaluation
│   ├── spam_*.py               # Spam experiments and evaluation
│   └── predict.py              # Cached artifact loading and inference
├── models/
│   ├── sentiment_*.joblib
│   └── spam/
├── tests/
├── docs/
├── .github/workflows/
├── requirements.txt
└── README.MD
```

## Setup

Python 3.10+ is recommended. The CI workflow currently runs on Python 3.11.

**Windows PowerShell**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Download NLTK resources

The sentiment preprocessing module uses NLTK resources. Download them in the active environment:

```bash
python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt'); nltk.download('punkt_tab')"
```

### Dataset notes

The IMDb loader expects the archive at:

```text
data/aclImdb_v1.tar.gz
```

Place the appropriately obtained IMDb archive there before running sentiment-training or preprocessing scripts that use the dataset loader. Dataset archives and processed data are excluded from Git; observe the dataset's original terms and license.

The checked-in spam model artifacts are available under `models/spam/`. The source SMS archive is not included in the repository, so retraining that model requires obtaining an appropriately licensed dataset.

## Run the API

From the repository root:

```bash
python -m uvicorn app.main:app --reload
```

Then open:
- Swagger UI: http://127.0.0.1:8000/docs
- ReDoc: http://127.0.0.1:8000/redoc
- Liveness: http://127.0.0.1:8000/health
- Readiness: http://127.0.0.1:8000/ready

Use `/health` for process liveness and `/ready` as a deployment readiness probe. Readiness checks that all four model/vectorizer artifacts exist; it does not load or validate their internal serialized contents.

## Run tests

```bash
python -m pytest -v
```

The GitHub Actions workflow installs dependencies, downloads the NLTK resources, and runs the API and prediction test suite on pushes and pull requests targeting `main`.

## Engineering and security notes

- Request text is bounded and whitespace-only input is rejected before inference.
- Missing model artifacts produce a generic API error rather than exposing server filesystem paths.
- Joblib files use Python deserialization. Only load artifacts from trusted sources; untrusted serialized files can execute code.
- The liveness endpoint confirms that the API process responds; the readiness endpoint checks required artifact file presence.
- Passing automated tests does not establish production readiness, model fairness, or real-world accuracy.

## Current scope and limitations

- Implemented API tasks: sentiment analysis and SMS spam detection.
- Intent classification and FAQ matching are future extensions, not completed API features.
- The README does not claim a production deployment, load test, security certification, or independently reproduced benchmark.
- Model quality depends on the training data, labels, preprocessing consistency, and evaluation methodology. Consult the experiment/evaluation scripts and dataset provenance before interpreting model performance.

## Maintainer

[Vansh Gupta](https://github.com/Vanshgupta72)
