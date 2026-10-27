from pathlib import Path

import joblib
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


if __name__ == "__main__":

    processed_path = Path("data/processed/imdb_processed.csv")
    vectorizer_path = Path("models/tfidf_vectorizer.joblib")

    print("Loading processed dataset...")

    df = pd.read_csv(processed_path)

    # Use only IMDb's original training split.
    # The official test set remains untouched.
    train_df = df[df["split"] == "train"]

    vectorizer = joblib.load(vectorizer_path)

    print("Creating TF-IDF features...")

    X = vectorizer.transform(train_df["cleaned_review"])
    y = train_df["sentiment"]

    # Split the training data into:
    # 80% training
    # 20% validation
    X_train, X_validation, y_train, y_validation = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print(f"Training samples: {X_train.shape[0]}")
    print(f"Validation samples: {X_validation.shape[0]}")

    # Hyperparameter values we want to compare.
    c_values = [0.1, 1.0, 10.0]

    results = []

    print("\nStarting hyperparameter tuning...")

    for c_value in c_values:

        print(f"\nTraining Logistic Regression with C={c_value}")

        model = LogisticRegression(
            C=c_value,
            max_iter=1000
        )

        model.fit(
            X_train,
            y_train
        )

        validation_predictions = model.predict(
            X_validation
        )

        validation_accuracy = accuracy_score(
            y_validation,
            validation_predictions
        )

        results.append({
            "C": c_value,
            "validation_accuracy": validation_accuracy
        })

        print(
            f"Validation Accuracy: "
            f"{validation_accuracy:.4f}"
        )

    results_df = pd.DataFrame(results)

    print("\nTuning Results:")
    print(results_df)

    # Find the C value with the highest
    # validation accuracy.
    best_row = results_df.loc[
        results_df["validation_accuracy"].idxmax()
    ]

    best_c = best_row["C"]

    print(f"\nBest C: {best_c}")

    print(
        f"Best Validation Accuracy: "
        f"{best_row['validation_accuracy']:.4f}"
    )

    # Now train the final model on ALL
    # official training data.
    print("\nTraining final model on all training data...")

    final_model = LogisticRegression(
        C=best_c,
        max_iter=1000
    )

    final_model.fit(
        X,
        y
    )

    model_dir = Path("models")
    model_dir.mkdir(parents=True, exist_ok=True)

    model_path = (
        model_dir /
        "sentiment_logistic_regression_tuned.joblib"
    )

    joblib.dump(
        final_model,
        model_path
    )

    print(
        f"\nFinal tuned model saved to: {model_path}"
    )