from pathlib import Path

import joblib
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)


def train_logistic_regression(
    X_train,
    y_train
):
    """
    Train a Logistic Regression model for sentiment classification.

    The model learns to distinguish between positive and negative
    IMDb reviews using the TF-IDF feature representation.
    """

    model = LogisticRegression(
        max_iter=1000
    )

    model.fit(
        X_train,
        y_train
    )

    return model


if __name__ == "__main__":

    processed_path = Path(
        "data/processed/imdb_processed.csv"
    )

    vectorizer_path = Path(
        "models/tfidf_vectorizer.joblib"
    )

    print("Loading processed dataset...")

    df = pd.read_csv(
        processed_path
    )

    train_df = df[
        df["split"] == "train"
    ]

    test_df = df[
        df["split"] == "test"
    ]

    # Load the TF-IDF vectorizer that was fitted only
    # on the training data.
    vectorizer = joblib.load(
        vectorizer_path
    )

    print("Transforming reviews using TF-IDF...")

    X_train = vectorizer.transform(
        train_df["cleaned_review"]
    )

    X_test = vectorizer.transform(
        test_df["cleaned_review"]
    )

    y_train = train_df["sentiment"]

    y_test = test_df["sentiment"]

    print(f"X_train shape: {X_train.shape}")
    print(f"X_test shape: {X_test.shape}")

    print("\nTraining Logistic Regression...")

    model = train_logistic_regression(
        X_train,
        y_train
    )

    print("Training completed.")

    print("\nGenerating predictions...")

    predictions = model.predict(
        X_test
    )

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    print(f"\nAccuracy: {accuracy:.4f}")

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions
        )
    )

    print("\nConfusion Matrix:")
    print(
        confusion_matrix(
            y_test,
            predictions
        )
    )

    # Save the trained model for future predictions.
    model_dir = Path("models")
    model_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    model_path = (
        model_dir /
        "sentiment_logistic_regression.joblib"
    )

    joblib.dump(
        model,
        model_path
    )

    print(
        f"\nModel saved to: {model_path}"
    )