# NLP Intelligence Platform

A Python-based NLP project that combines **sentiment classification**, **SMS spam detection**, and a **FastAPI inference layer**.

The repository separates text preparation, model artifacts, API routes, tests, and project documentation.

## Implemented capabilities

### 1. Sentiment analysis
- IMDb review sentiment classification (Positive / Negative).
- Text cleaning, tokenization, and stopword filtering.
- Negation terms such as `not`, `no`, and `never` are preserved during preprocessing.
- TF-IDF features with saved scikit-learn model and vectorizer artifacts.

### 2. SMS spam detection
- Binary spam/ham classification for SMS text.
- A separate TF-IDF vectorizer and trained model artifacts.
- The prediction API returns the predicted class label.

### 3. REST API
The FastAPI application exposes the following endpoints:

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Basic service health response |
| POST | `/predict/sentiment` | Predict sentiment from text |
| POST | `/predict/spam` | Classify a message as spam or ham |

Example request body:

```json
{
  "text": "I really enjoyed this product."
}
```

Interactive API documentation is served at `/docs` and `/redoc` after the API starts.

## Repository structure

```text
.
├── app/
│   └── main.py                 # FastAPI application
├── src/
│   ├── data_loader.py          # IMDb archive loader
│   ├── preprocessing.py        # Text cleaning and tokenization
│   ├── feature_extraction.py   # TF-IDF features
│   ├── sentiment_*.py          # Sentiment experiments
│   ├── spam_*.py               # Spam experiments
│   └── predict.py              # Load saved models and predict
├── models/
│   ├── sentiment_*.joblib
│   └── spam/
├── tests/
├── docs/
├── requirements.txt
└── README.MD
```

## Setup

Python 3.10+ is recommended.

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

The preprocessing module uses NLTK English stopwords and tokenization. Download the required corpora once in the active environment:

```bash
python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt'); nltk.download('punkt_tab')"
```

### Dataset

The IMDb loader expects the archive at:

```text
data/aclImdb_v1.tar.gz
```

Place the correctly obtained IMDb archive at that location before running any sentiment-training or preprocessing scripts that use the dataset loader. The repository's `.gitignore` intentionally excludes the archive and processed data; follow the dataset's original terms and license.

The spam model artifacts are already stored under `models/spam/`. The source SMS archive is not included in the checked repository listing, so retraining the spam model requires obtaining an appropriately licensed dataset.

## Run the API

From the repository root:

```bash
python -m uvicorn app.main:app --reload
```

Open:
- Swagger UI: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- ReDoc: [http://127.0.0.1:8000/redoc](http://127.0.0.1:8000/redoc)
- Health: [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)

## Run tests

```bash
python -m pytest -v
```

The repository includes API and prediction tests. Run them from the repository root after installing the dependencies and ensuring the required model artifacts are present.

## Important implementation notes

- The API loads saved Joblib model and vectorizer files from paths under `models/`.
- Only load Joblib/pickle artifacts from trusted sources; deserializing untrusted files can execute code.
- Prediction output is only as reliable as the data, labels, preprocessing, and evaluation used during training.
- No production deployment, load, or security audit is claimed by this README.

## Scope and roadmap

Sentiment analysis and spam detection are implemented. Intent classification and FAQ matching are possible future extensions; they are not represented as completed modules in the current API.

## Maintainer

[Vansh Gupta](https://github.com/Vanshgupta72)
