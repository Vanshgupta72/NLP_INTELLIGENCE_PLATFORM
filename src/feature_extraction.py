from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


# Limit the vocabulary size so the feature matrix remains
# computationally manageable.
MAX_FEATURES = 10000


def create_tfidf_features(
    train_texts,
    test_texts
):
    """
    Learn TF-IDF vocabulary from training text and transform
    both training and test text using the same vocabulary.

    Important:
    The vectorizer is fitted only on training data to avoid
    test-data leakage.
    """

    vectorizer = TfidfVectorizer(
        max_features=MAX_FEATURES,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95
    )

    # Learn vocabulary and IDF values only from training data.
    X_train = vectorizer.fit_transform(train_texts)

    # Use the already learned vocabulary for test data.
    X_test = vectorizer.transform(test_texts)

    return X_train, X_test, vectorizer


if __name__ == "__main__":
    processed_path = Path("data/processed/imdb_processed.csv")

    print("Loading processed dataset...")

    df = pd.read_csv(processed_path)

    # Keep IMDb's original train/test split.
    train_df = df[df["split"] == "train"]
    test_df = df[df["split"] == "test"]

    print(f"Training reviews: {len(train_df)}")
    print(f"Test reviews: {len(test_df)}")

    print("\nCreating TF-IDF features...")

    X_train, X_test, vectorizer = create_tfidf_features(
        train_df["cleaned_review"],
        test_df["cleaned_review"]
    )

    print("\nTF-IDF creation completed.")

    print(f"X_train shape: {X_train.shape}")
    print(f"X_test shape: {X_test.shape}")

    print(f"\nVocabulary size: {len(vectorizer.vocabulary_)}")

    # Save the fitted vectorizer because the same vocabulary
    # must be used later during prediction.
    model_dir = Path("models")
    model_dir.mkdir(parents=True, exist_ok=True)

    vectorizer_path = model_dir / "tfidf_vectorizer.joblib"

    joblib.dump(
        vectorizer,
        vectorizer_path
    )

    print(f"\nVectorizer saved to: {vectorizer_path}")