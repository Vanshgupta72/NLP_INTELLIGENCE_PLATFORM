from functools import lru_cache
from pathlib import Path

import joblib

# Project root se model paths resolve karna.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Sentiment analysis ke saved model aur TF-IDF vectorizer.
SENTIMENT_MODEL_PATH = PROJECT_ROOT / "models" / "sentiment_logistic_regression_tuned.joblib"
SENTIMENT_VECTORIZER_PATH = PROJECT_ROOT / "models" / "tfidf_vectorizer.joblib"

# Spam detection ke saved model aur TF-IDF vectorizer.
SPAM_MODEL_PATH = PROJECT_ROOT / "models" / "spam" / "spam_final_model.joblib"
SPAM_VECTORIZER_PATH = PROJECT_ROOT / "models" / "spam" / "spam_tfidf_vectorizer.joblib"


@lru_cache(maxsize=8)
def load_artifact(path: Path):
    """Trusted saved Joblib model/vectorizer ko memory mein cache karna."""
    if not path.exists():
        raise FileNotFoundError(f"Required model artifact not found: {path}")
    return joblib.load(path)


def predict_sentiment(text: str) -> str:
    """
    IMDb sentiment model se Positive/Negative sentiment predict karna.

    Note: Model training mein cleaned_review use hua tha.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Sentiment input must be a non-empty string.")

    vectorizer = load_artifact(SENTIMENT_VECTORIZER_PATH)
    model = load_artifact(SENTIMENT_MODEL_PATH)

    # Existing training pipeline ke text cleaning rules use karna.
    from src.preprocessing import preprocess_text

    cleaned_text = preprocess_text(text)
    features = vectorizer.transform([cleaned_text])
    prediction = str(model.predict(features)[0])

    return prediction.capitalize()


def predict_spam(text: str) -> str:
    """
    SMS spam model se spam/ham classification karna.

    Model ko raw message text diya jata hai, jaise training mein.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Spam input must be a non-empty string.")

    vectorizer = load_artifact(SPAM_VECTORIZER_PATH)
    model = load_artifact(SPAM_MODEL_PATH)

    # Spam training scripts vectorizer ko message text par transform karte hain.
    features = vectorizer.transform([text])
    prediction = str(model.predict(features)[0])

    return prediction.upper()


if __name__ == "__main__":
    print("NLP Intelligence Platform - Prediction Demo")
    print("-" * 45)

    sentiment_text = "I absolutely loved this movie. It was fantastic!"
    spam_text = "Congratulations! You have won a free prize. Call now!"

    try:
        print("\nSentiment input:", sentiment_text)
        print("Sentiment prediction:", predict_sentiment(sentiment_text))

        print("\nSpam input:", spam_text)
        print("Spam prediction:", predict_spam(spam_text))

    except Exception as error:
        print(f"\nPrediction failed: {error}")
        raise
