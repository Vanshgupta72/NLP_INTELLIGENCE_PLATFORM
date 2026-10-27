from pathlib import Path

import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


if __name__ == "__main__":

    processed_path = Path(
        "data/processed/imdb_processed.csv"
    )

    vectorizer_path = Path(
        "models/tfidf_vectorizer.joblib"
    )

    model_path = Path(
        "models/sentiment_logistic_regression_tuned.joblib"
    )

    print("Loading processed dataset...")

    df = pd.read_csv(processed_path)

    # Use the official IMDb test set.
    # This set was NOT used during hyperparameter tuning.
    test_df = df[df["split"] == "test"]

    print(f"Test samples: {len(test_df)}")

    print("\nLoading TF-IDF vectorizer...")

    vectorizer = joblib.load(vectorizer_path)

    print("Loading tuned Logistic Regression model...")

    model = joblib.load(model_path)

    print("\nTransforming test reviews...")

    X_test = vectorizer.transform(
        test_df["cleaned_review"]
    )

    y_test = test_df["sentiment"]

    print("Generating predictions...")

    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    print("\n" + "=" * 50)
    print("FINAL TUNED MODEL EVALUATION")
    print("=" * 50)

    print(
        f"\nTest Accuracy: {accuracy:.4f}"
    )

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            predictions
        )
    )

    print("Confusion Matrix:")

    print(
        confusion_matrix(
            y_test,
            predictions
        )
    )

    print("\nBaseline Logistic Regression Accuracy: 0.8892")

    improvement = (
        accuracy - 0.8892
    ) * 100

    print(
        f"Tuned Model Improvement: "
        f"{improvement:+.2f} percentage points"
    )