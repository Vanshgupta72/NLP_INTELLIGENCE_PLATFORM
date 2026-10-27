# ============================================================
# SPAM DETECTION - BASELINE MODEL TRAINING
# ============================================================

from pathlib import Path

import joblib
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# ============================================================
# PATHS
# ============================================================

TRAIN_PATH = Path("data/spam/spam_train.csv")
VALIDATION_PATH = Path("data/spam/spam_validation.csv")
TEST_PATH = Path("data/spam/spam_test.csv")

VECTOR_PATH = Path(
    "models/spam/spam_tfidf_vectorizer.joblib"
)

FINAL_MODEL_PATH = Path(
    "models/spam/spam_final_model.joblib"
)

COMPARISON_PATH = Path(
    "data/spam/spam_model_comparison.csv"
)


# ============================================================
# LOAD DATA
# ============================================================

print("\n" + "=" * 70)
print("SPAM DETECTION - BASELINE MODEL TRAINING")
print("=" * 70)

train_df = pd.read_csv(TRAIN_PATH)
validation_df = pd.read_csv(VALIDATION_PATH)
test_df = pd.read_csv(TEST_PATH)

print("\nDataset sizes:")
print(f"Training   : {len(train_df)}")
print(f"Validation : {len(validation_df)}")
print(f"Test       : {len(test_df)}")

print("\nTraining columns:")
print(train_df.columns.tolist())


# ============================================================
# PREPARE TEXT AND LABELS
# ============================================================

# spam_feature_extraction.py saves the processed text
# using the column name "message".

X_train = (
    train_df["message"]
    .fillna("")
    .astype(str)
)

y_train = train_df["label"]


X_validation = (
    validation_df["message"]
    .fillna("")
    .astype(str)
)

y_validation = validation_df["label"]


X_test = (
    test_df["message"]
    .fillna("")
    .astype(str)
)

y_test = test_df["label"]


# ============================================================
# LOAD TF-IDF VECTORIZER
# ============================================================

print("\nLoading TF-IDF vectorizer...")

vectorizer = joblib.load(VECTOR_PATH)


# ============================================================
# TRANSFORM TEXT INTO TF-IDF FEATURES
# ============================================================

print("\nTransforming datasets using TF-IDF...")

X_train_tfidf = vectorizer.transform(X_train)

X_validation_tfidf = vectorizer.transform(
    X_validation
)

X_test_tfidf = vectorizer.transform(X_test)


print("\nTF-IDF shapes:")
print(f"Training   : {X_train_tfidf.shape}")
print(f"Validation : {X_validation_tfidf.shape}")
print(f"Test       : {X_test_tfidf.shape}")


# ============================================================
# DEFINE BASELINE MODELS
# ============================================================

models = {

    "Logistic Regression":
        LogisticRegression(
            C=1.0,
            max_iter=2000,
            random_state=42
        ),

    "Multinomial Naive Bayes":
        MultinomialNB(
            alpha=1.0
        ),

    "Linear SVM":
        LinearSVC(
            C=1.0,
            random_state=42
        )
}


# ============================================================
# TRAIN AND VALIDATE MODELS
# ============================================================

results = []

print("\n" + "=" * 70)
print("MODEL TRAINING")
print("=" * 70)


for model_name, model in models.items():

    print(f"\nTraining: {model_name}")

    # Train
    model.fit(
        X_train_tfidf,
        y_train
    )

    # Validation predictions
    validation_predictions = model.predict(
        X_validation_tfidf
    )

    # Metrics
    accuracy = accuracy_score(
        y_validation,
        validation_predictions
    )

    precision = precision_score(
        y_validation,
        validation_predictions,
        pos_label="spam",
        zero_division=0
    )

    recall = recall_score(
        y_validation,
        validation_predictions,
        pos_label="spam",
        zero_division=0
    )

    f1 = f1_score(
        y_validation,
        validation_predictions,
        pos_label="spam",
        zero_division=0
    )

    # Confusion matrix
    cm = confusion_matrix(
        y_validation,
        validation_predictions,
        labels=["ham", "spam"]
    )

    print(f"Accuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1 Score  : {f1:.4f}")

    print("\nConfusion Matrix:")
    print(cm)

    results.append({
        "model": model_name,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1
    })


# ============================================================
# MODEL COMPARISON
# ============================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="f1_score",
    ascending=False
).reset_index(drop=True)


print("\n" + "=" * 70)
print("MODEL COMPARISON")
print("=" * 70)

print(
    results_df.to_string(index=False)
)


# ============================================================
# SELECT BEST MODEL
# ============================================================

best_model_name = results_df.iloc[0]["model"]

print(
    f"\nBest model based on validation F1: "
    f"{best_model_name}"
)


# ============================================================
# RETRAIN SELECTED MODEL
# ============================================================

best_model = models[best_model_name]

print("\nRetraining selected model...")

best_model.fit(
    X_train_tfidf,
    y_train
)


# ============================================================
# TEST EVALUATION
# ============================================================

print("\n" + "=" * 70)
print("SELECTED MODEL - TEST EVALUATION")
print("=" * 70)

test_predictions = best_model.predict(
    X_test_tfidf
)


test_accuracy = accuracy_score(
    y_test,
    test_predictions
)

test_precision = precision_score(
    y_test,
    test_predictions,
    pos_label="spam",
    zero_division=0
)

test_recall = recall_score(
    y_test,
    test_predictions,
    pos_label="spam",
    zero_division=0
)

test_f1 = f1_score(
    y_test,
    test_predictions,
    pos_label="spam",
    zero_division=0
)


test_cm = confusion_matrix(
    y_test,
    test_predictions,
    labels=["ham", "spam"]
)


print(f"\nTest Accuracy  : {test_accuracy:.4f}")
print(f"Test Precision : {test_precision:.4f}")
print(f"Test Recall    : {test_recall:.4f}")
print(f"Test F1 Score  : {test_f1:.4f}")

print("\nTest Confusion Matrix:")
print(test_cm)


# ============================================================
# SAVE SELECTED MODEL
# ============================================================

FINAL_MODEL_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

joblib.dump(
    best_model,
    FINAL_MODEL_PATH
)

print(
    f"\nSelected model saved to:"
    f"\n{FINAL_MODEL_PATH}"
)


# ============================================================
# SAVE MODEL COMPARISON
# ============================================================

COMPARISON_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

results_df.to_csv(
    COMPARISON_PATH,
    index=False
)

print(
    f"\nModel comparison saved to:"
    f"\n{COMPARISON_PATH}"
)


# ============================================================
# COMPLETE
# ============================================================

print("\n" + "=" * 70)
print("BASELINE MODEL TRAINING COMPLETE")
print("=" * 70)