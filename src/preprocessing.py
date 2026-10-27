import re

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize


# Load English stopwords.
# Important sentiment words such as "not", "no", and "never"
# are removed from this set because they can change sentiment.
STOP_WORDS = set(stopwords.words("english"))

NEGATION_WORDS = {
    "not",
    "no",
    "nor",
    "never"
}

STOP_WORDS = STOP_WORDS - NEGATION_WORDS


def remove_html(text: str) -> str:
    """
    Remove HTML tags such as <br /> from the review.
    """

    return re.sub(r"<[^>]+>", " ", text)


def clean_text(text: str) -> str:
    """
    Perform basic text cleaning.

    Steps:
    1. Remove HTML tags
    2. Convert text to lowercase
    3. Replace punctuation with spaces
    4. Keep words separated
    5. Normalize extra whitespace
    """

    # Remove HTML tags such as <br />.
    text = remove_html(text)

    # Convert text to lowercase.
    text = text.lower()

    # Replace non-letter characters with a SPACE.
    # Using a space prevents words from accidentally joining together.
    text = re.sub(r"[^a-z\s]", " ", text)

    # Normalize multiple spaces.
    text = re.sub(r"\s+", " ", text).strip()

    return text


def tokenize_text(text: str) -> list[str]:
    """
    Convert cleaned text into individual word tokens.
    """

    return word_tokenize(text)


def remove_stopwords(tokens: list[str]) -> list[str]:
    """
    Remove common English stopwords while preserving
    sentiment-important negation words.
    """

    return [
        token
        for token in tokens
        if token not in STOP_WORDS
    ]


def preprocess_text(text: str) -> str:
    """
    Complete preprocessing pipeline.

    Raw text
        ↓
    Cleaning
        ↓
    Tokenization
        ↓
    Stopword removal
        ↓
    Clean token sequence
    """

    cleaned_text = clean_text(text)

    tokens = tokenize_text(cleaned_text)

    filtered_tokens = remove_stopwords(tokens)

    return " ".join(filtered_tokens)

def preprocess_dataframe(df):
    """
    Apply the NLP preprocessing pipeline to every review
    in the provided DataFrame.

    Returns a copy so the original dataset remains unchanged.
    """

    processed_df = df.copy()

    processed_df["cleaned_review"] = processed_df["review"].apply(
        preprocess_text
    )

    return processed_df


if __name__ == "__main__":
    from pathlib import Path
    from data_loader import load_imdb_dataset

    print("Loading IMDb dataset...")

    df = load_imdb_dataset()

    print(f"Original dataset shape: {df.shape}")

    print("\nStarting preprocessing...")

    processed_df = preprocess_dataframe(df)

    print("\nPreprocessing completed.")

    print(f"Processed dataset shape: {processed_df.shape}")

    # Create the processed-data directory if it does not exist.
    output_dir = Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save the processed dataset so future steps do not need
    # to preprocess all 50,000 reviews again.
    output_path = output_dir / "imdb_processed.csv"

    processed_df.to_csv(
        output_path,
        index=False
    )

    print(f"\nProcessed dataset saved to: {output_path}")

    print("\nMissing cleaned reviews:")
    print(processed_df["cleaned_review"].isnull().sum())

    print("\nEmpty cleaned reviews:")
    print(
        (processed_df["cleaned_review"].str.strip() == "").sum()
    )