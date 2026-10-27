# ============================================================
# SPAM DETECTION - HYPERPARAMETER TUNING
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
    f1_score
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

VECTOR_PATH = Path(
    "models/spam/spam_tfidf_vectorizer.joblib"
)

TUNED_MODEL_PATH = Path(
    "models/spam/spam_tuned_model.joblib"
)

RESULTS_PATH = Path(
    "data/spam/spam_tuning_results.csv"
)


# ============================================================
# LOAD DATA
# ============================================================

print("\n" + "=" * 70)
print("SPAM DETECTION - HYPERPARAMETER TUNING")
print("=" * 70)


train_df = pd.read_csv(
    TRAIN_PATH
)

validation_df = pd.read_csv(
    VALIDATION_PATH
)


print("\nDataset sizes:")

print(
    f"Training   : {len(train_df)}"
)

print(
    f"Validation : {len(validation_df)}"
)


print("\nTraining columns:")
print(train_df.columns.tolist())


# ============================================================
# PREPARE TEXT AND LABELS
# ============================================================

# ------------------------------------------------------------
# IMPORTANT:
#
# spam_feature_extraction.py stores the processed text
# under the column name "message".
#
# Therefore tuning also uses "message".
# ------------------------------------------------------------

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

print("\nTransforming text using TF-IDF...")

X_train_tfidf = vectorizer.transform(
    X_train
)

X_validation_tfidf = vectorizer.transform(
    X_validation
)


print("\nTF-IDF shapes:")

print(
    f"Training   : {X_train_tfidf.shape}"
)

print(
    f"Validation : {X_validation_tfidf.shape}"
)


# ============================================================
# HYPERPARAMETER CONFIGURATIONS
# ============================================================

# ------------------------------------------------------------
# Logistic Regression
# ------------------------------------------------------------

logistic_configs = [

    ("Logistic Regression", 0.01),

    ("Logistic Regression", 0.1),

    ("Logistic Regression", 1.0),

    ("Logistic Regression", 10.0)

]


# ------------------------------------------------------------
# Multinomial Naive Bayes
# ------------------------------------------------------------

nb_configs = [

    ("Multinomial Naive Bayes", 0.01),

    ("Multinomial Naive Bayes", 0.1),

    ("Multinomial Naive Bayes", 0.5),

    ("Multinomial Naive Bayes", 1.0),

    ("Multinomial Naive Bayes", 2.0)

]


# ------------------------------------------------------------
# Linear SVM
# ------------------------------------------------------------

svm_configs = [

    ("Linear SVM", 0.01),

    ("Linear SVM", 0.1),

    ("Linear SVM", 1.0),

    ("Linear SVM", 10.0)

]


# ============================================================
# STORE RESULTS
# ============================================================

results = []


# ============================================================
# LOGISTIC REGRESSION TUNING
# ============================================================

print("\n" + "=" * 70)
print("LOGISTIC REGRESSION TUNING")
print("=" * 70)


for model_name, C in logistic_configs:

    print(
        f"\nTesting {model_name} | C = {C}"
    )


    model = LogisticRegression(
        C=C,
        max_iter=2000,
        random_state=42
    )


    model.fit(
        X_train_tfidf,
        y_train
    )


    predictions = model.predict(
        X_validation_tfidf
    )


    accuracy = accuracy_score(
        y_validation,
        predictions
    )

    precision = precision_score(
        y_validation,
        predictions,
        pos_label="spam",
        zero_division=0
    )

    recall = recall_score(
        y_validation,
        predictions,
        pos_label="spam",
        zero_division=0
    )

    f1 = f1_score(
        y_validation,
        predictions,
        pos_label="spam",
        zero_division=0
    )


    print(
        f"Accuracy  : {accuracy:.4f}"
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


    results.append({

        "model": model_name,

        "parameter": "C",

        "value": C,

        "accuracy": accuracy,

        "precision": precision,

        "recall": recall,

        "f1_score": f1

    })


# ============================================================
# MULTINOMIAL NAIVE BAYES TUNING
# ============================================================

print("\n" + "=" * 70)
print("MULTINOMIAL NAIVE BAYES TUNING")
print("=" * 70)


for model_name, alpha in nb_configs:

    print(
        f"\nTesting {model_name} | alpha = {alpha}"
    )


    model = MultinomialNB(
        alpha=alpha
    )


    model.fit(
        X_train_tfidf,
        y_train
    )


    predictions = model.predict(
        X_validation_tfidf
    )


    accuracy = accuracy_score(
        y_validation,
        predictions
    )

    precision = precision_score(
        y_validation,
        predictions,
        pos_label="spam",
        zero_division=0
    )

    recall = recall_score(
        y_validation,
        predictions,
        pos_label="spam",
        zero_division=0
    )

    f1 = f1_score(
        y_validation,
        predictions,
        pos_label="spam",
        zero_division=0
    )


    print(
        f"Accuracy  : {accuracy:.4f}"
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


    results.append({

        "model": model_name,

        "parameter": "alpha",

        "value": alpha,

        "accuracy": accuracy,

        "precision": precision,

        "recall": recall,

        "f1_score": f1

    })


# ============================================================
# LINEAR SVM TUNING
# ============================================================

print("\n" + "=" * 70)
print("LINEAR SVM TUNING")
print("=" * 70)


for model_name, C in svm_configs:

    print(
        f"\nTesting {model_name} | C = {C}"
    )


    model = LinearSVC(
        C=C,
        random_state=42
    )


    model.fit(
        X_train_tfidf,
        y_train
    )


    predictions = model.predict(
        X_validation_tfidf
    )


    accuracy = accuracy_score(
        y_validation,
        predictions
    )

    precision = precision_score(
        y_validation,
        predictions,
        pos_label="spam",
        zero_division=0
    )

    recall = recall_score(
        y_validation,
        predictions,
        pos_label="spam",
        zero_division=0
    )

    f1 = f1_score(
        y_validation,
        predictions,
        pos_label="spam",
        zero_division=0
    )


    print(
        f"Accuracy  : {accuracy:.4f}"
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


    results.append({

        "model": model_name,

        "parameter": "C",

        "value": C,

        "accuracy": accuracy,

        "precision": precision,

        "recall": recall,

        "f1_score": f1

    })


# ============================================================
# CREATE RESULTS DATAFRAME
# ============================================================

results_df = pd.DataFrame(
    results
)


results_df = results_df.sort_values(
    by="f1_score",
    ascending=False
).reset_index(
    drop=True
)


# ============================================================
# DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 70)
print("HYPERPARAMETER TUNING RESULTS")
print("=" * 70)


print(
    results_df.to_string(
        index=False
    )
)


# ============================================================
# SELECT BEST CONFIGURATION
# ============================================================

best_result = results_df.iloc[0]


best_model_name = best_result["model"]

best_parameter = best_result["parameter"]

best_value = best_result["value"]


print("\n" + "=" * 70)
print("BEST CONFIGURATION")
print("=" * 70)


print(
    f"\nModel     : {best_model_name}"
)

print(
    f"Parameter : {best_parameter}"
)

print(
    f"Value     : {best_value}"
)

print(
    f"F1 Score  : "
    f"{best_result['f1_score']:.4f}"
)


# ============================================================
# CREATE BEST MODEL
# ============================================================

if best_model_name == "Logistic Regression":

    best_model = LogisticRegression(
        C=float(best_value),
        max_iter=2000,
        random_state=42
    )


elif best_model_name == "Multinomial Naive Bayes":

    best_model = MultinomialNB(
        alpha=float(best_value)
    )


elif best_model_name == "Linear SVM":

    best_model = LinearSVC(
        C=float(best_value),
        random_state=42
    )


else:

    raise ValueError(
        f"Unknown model: {best_model_name}"
    )


# ============================================================
# RETRAIN BEST MODEL
# ============================================================

print(
    "\nRetraining best configuration "
    "on training data..."
)


best_model.fit(
    X_train_tfidf,
    y_train
)


# ============================================================
# SAVE TUNED MODEL
# ============================================================

TUNED_MODEL_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)


joblib.dump(
    best_model,
    TUNED_MODEL_PATH
)


print(
    f"\nTuned model saved to:"
    f"\n{TUNED_MODEL_PATH}"
)


# ============================================================
# SAVE TUNING RESULTS
# ============================================================

RESULTS_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)


results_df.to_csv(
    RESULTS_PATH,
    index=False
)


print(
    f"\nTuning results saved to:"
    f"\n{RESULTS_PATH}"
)


# ============================================================
# COMPLETE
# ============================================================

print("\n" + "=" * 70)
print("HYPERPARAMETER TUNING COMPLETE")
print("=" * 70)