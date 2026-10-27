# ============================================================
# SPAM DETECTION - FINAL MODEL EVALUATION
# ============================================================

from pathlib import Path

import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# ============================================================
# PATHS
# ============================================================

TRAIN_PATH = Path(
    "data/spam/spam_train.csv"
)

VALIDATION_PATH = Path(
    "data/spam/spam_validation.csv"
)

TEST_PATH = Path(
    "data/spam/spam_test.csv"
)

VECTOR_PATH = Path(
    "models/spam/spam_tfidf_vectorizer.joblib"
)

TUNED_MODEL_PATH = Path(
    "models/spam/spam_tuned_model.joblib"
)

FINAL_EVALUATION_PATH = Path(
    "data/spam/spam_final_evaluation.csv"
)

CONFUSION_MATRIX_PATH = Path(
    "data/spam/spam_confusion_matrix.csv"
)

PREDICTIONS_PATH = Path(
    "data/spam/spam_test_predictions.csv"
)


# ============================================================
# HEADER
# ============================================================

print("\n" + "=" * 70)
print("SPAM DETECTION - FINAL MODEL EVALUATION")
print("=" * 70)


# ============================================================
# LOAD DATA
# ============================================================

train_df = pd.read_csv(
    TRAIN_PATH
)

validation_df = pd.read_csv(
    VALIDATION_PATH
)

test_df = pd.read_csv(
    TEST_PATH
)


print("\nDataset sizes:")

print(
    f"Training   : {len(train_df)}"
)

print(
    f"Validation : {len(validation_df)}"
)

print(
    f"Test       : {len(test_df)}"
)


# ============================================================
# PREPARE TRAIN + VALIDATION DATA
# ============================================================

# ------------------------------------------------------------
# The hyperparameter tuning already selected:
#
# Multinomial Naive Bayes
# alpha = 0.1
#
# The validation set has now served its purpose:
# hyperparameter selection.
#
# We combine training + validation data so the final model
# can learn from all available non-test examples.
#
# The test set remains completely untouched.
# ------------------------------------------------------------

train_validation_df = pd.concat(
    [
        train_df,
        validation_df
    ],
    ignore_index=True
)


X_train_validation = (
    train_validation_df["message"]
    .fillna("")
    .astype(str)
)

y_train_validation = (
    train_validation_df["label"]
)


# ============================================================
# PREPARE TEST DATA
# ============================================================

X_test = (
    test_df["message"]
    .fillna("")
    .astype(str)
)

y_test = (
    test_df["label"]
)


print("\nFinal training data:")
print(
    f"Training + Validation : "
    f"{len(train_validation_df)}"
)

print(
    f"Untouched Test        : "
    f"{len(test_df)}"
)


# ============================================================
# LOAD TF-IDF VECTORIZER
# ============================================================

print("\nLoading TF-IDF vectorizer...")

vectorizer = joblib.load(
    VECTOR_PATH
)


# ============================================================
# TRANSFORM TEXT
# ============================================================

print(
    "\nTransforming final training and test data..."
)


X_train_validation_tfidf = vectorizer.transform(
    X_train_validation
)


X_test_tfidf = vectorizer.transform(
    X_test
)


print("\nTF-IDF shapes:")

print(
    f"Training + Validation : "
    f"{X_train_validation_tfidf.shape}"
)

print(
    f"Test                  : "
    f"{X_test_tfidf.shape}"
)


# ============================================================
# LOAD TUNED MODEL
# ============================================================

print(
    "\nLoading tuned model..."
)

tuned_model = joblib.load(
    TUNED_MODEL_PATH
)


print(
    f"Loaded model: "
    f"{type(tuned_model).__name__}"
)


# ============================================================
# RETRAIN FINAL MODEL
# ============================================================

print("\n" + "=" * 70)
print("FINAL MODEL TRAINING")
print("=" * 70)


print(
    "\nRetraining tuned model on "
    "Training + Validation data..."
)


tuned_model.fit(
    X_train_validation_tfidf,
    y_train_validation
)


# ============================================================
# FINAL TEST PREDICTIONS
# ============================================================

print(
    "\nGenerating predictions on untouched test set..."
)


test_predictions = tuned_model.predict(
    X_test_tfidf
)


# ============================================================
# CALCULATE METRICS
# ============================================================

accuracy = accuracy_score(
    y_test,
    test_predictions
)


precision = precision_score(
    y_test,
    test_predictions,
    pos_label="spam",
    zero_division=0
)


recall = recall_score(
    y_test,
    test_predictions,
    pos_label="spam",
    zero_division=0
)


f1 = f1_score(
    y_test,
    test_predictions,
    pos_label="spam",
    zero_division=0
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    test_predictions,
    labels=[
        "ham",
        "spam"
    ]
)


# ============================================================
# DISPLAY FINAL RESULTS
# ============================================================

print("\n" + "=" * 70)
print("FINAL TEST RESULTS")
print("=" * 70)


print(
    f"\nAccuracy  : {accuracy:.4f}"
)

print(
    f"Precision : {precision:.4f}"
)

print(
    f"Recall    : {recall:.4f}"
)

print(
    f"F1 Score  : {f1:.4f}"
)


print("\nConfusion Matrix:")

print(
    "              Predicted"
)

print(
    "              Ham   Spam"
)

print(
    f"Actual Ham   {cm[0][0]:4d}  {cm[0][1]:4d}"
)

print(
    f"Actual Spam  {cm[1][0]:4d}  {cm[1][1]:4d}"
)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\n" + "=" * 70)
print("CLASSIFICATION REPORT")
print("=" * 70)


print(
    classification_report(
        y_test,
        test_predictions,
        labels=[
            "ham",
            "spam"
        ],
        zero_division=0
    )
)


# ============================================================
# SAVE FINAL EVALUATION
# ============================================================

evaluation_df = pd.DataFrame({

    "metric": [
        "accuracy",
        "precision",
        "recall",
        "f1_score"
    ],

    "value": [
        accuracy,
        precision,
        recall,
        f1
    ]
})


FINAL_EVALUATION_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)


evaluation_df.to_csv(
    FINAL_EVALUATION_PATH,
    index=False
)


# ============================================================
# SAVE CONFUSION MATRIX
# ============================================================

confusion_df = pd.DataFrame(

    cm,

    index=[
        "actual_ham",
        "actual_spam"
    ],

    columns=[
        "predicted_ham",
        "predicted_spam"
    ]
)


confusion_df.to_csv(
    CONFUSION_MATRIX_PATH
)


# ============================================================
# SAVE TEST PREDICTIONS
# ============================================================

predictions_df = test_df.copy()


predictions_df[
    "predicted_label"
] = test_predictions


predictions_df[
    "correct"
] = (
    predictions_df["label"]
    ==
    predictions_df["predicted_label"]
)


predictions_df.to_csv(
    PREDICTIONS_PATH,
    index=False
)


# ============================================================
# SAVE FINAL RETRAINED MODEL
# ============================================================

FINAL_MODEL_PATH = Path(
    "models/spam/spam_final_model.joblib"
)


joblib.dump(
    tuned_model,
    FINAL_MODEL_PATH
)


# ============================================================
# FILE SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("FILES SAVED")
print("=" * 70)


print(
    f"\nFinal evaluation:"
    f"\n{FINAL_EVALUATION_PATH}"
)


print(
    f"\nConfusion matrix:"
    f"\n{CONFUSION_MATRIX_PATH}"
)


print(
    f"\nTest predictions:"
    f"\n{PREDICTIONS_PATH}"
)


print(
    f"\nFinal model:"
    f"\n{FINAL_MODEL_PATH}"
)


# ============================================================
# COMPLETE
# ============================================================

print("\n" + "=" * 70)
print("FINAL SPAM EVALUATION COMPLETE")
print("=" * 70)