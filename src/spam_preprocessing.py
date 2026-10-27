# ============================================================
# SPAM DETECTION - TEXT PREPROCESSING
# ============================================================

import re
from pathlib import Path

import pandas as pd
import nltk

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize


# ============================================================
# NLTK RESOURCES
# ============================================================

nltk.download("stopwords")
nltk.download("punkt_tab")


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_PATH = Path(
    "data/spam/SMSSpamCollection"
)

OUTPUT_PATH = Path(
    "data/spam/spam_processed.csv"
)


# ============================================================
# STOPWORDS
# ============================================================

STOP_WORDS = set(
    stopwords.words("english")
)

# Preserve negation words because they can change meaning.
NEGATION_WORDS = {
    "not",
    "no",
    "nor",
    "never",
}

STOP_WORDS = STOP_WORDS - NEGATION_WORDS


# ============================================================
# TEXT CLEANING FUNCTION
# ============================================================

def clean_sms(text: str) -> str:
    """
    Clean a single SMS message.

    Steps:
    1. Convert to string.
    2. Remove HTML tags.
    3. Lowercase.
    4. Normalize URLs.
    5. Normalize whitespace.
    6. Tokenize.
    7. Remove stopwords.
    8. Preserve useful negation words.
    9. Reconstruct cleaned text.
    """

    text = str(text)

    # --------------------------------------------------------
    # Remove HTML tags
    # --------------------------------------------------------

    text = re.sub(
        r"<[^>]+>",
        " ",
        text,
    )

    # --------------------------------------------------------
    # Lowercase
    # --------------------------------------------------------

    text = text.lower()

    # --------------------------------------------------------
    # Normalize URLs
    # --------------------------------------------------------

    text = re.sub(
        r"https?://\S+|www\.\S+",
        " url ",
        text,
    )

    # --------------------------------------------------------
    # Normalize whitespace
    # --------------------------------------------------------

    text = re.sub(
        r"\s+",
        " ",
        text,
    ).strip()

    # --------------------------------------------------------
    # Tokenization
    # --------------------------------------------------------

    tokens = word_tokenize(text)

    # --------------------------------------------------------
    # Stopword removal
    # --------------------------------------------------------

    cleaned_tokens = []

    for token in tokens:

        # Keep alphabetic/numeric tokens.
        # Numbers are intentionally preserved because
        # EDA showed a strong spam-related numeric signal.
        if not re.search(
            r"[a-zA-Z0-9]",
            token,
        ):
            continue

        if token in STOP_WORDS:
            continue

        cleaned_tokens.append(token)

    # --------------------------------------------------------
    # Reconstruct text
    # --------------------------------------------------------

    cleaned_text = " ".join(
        cleaned_tokens
    )

    return cleaned_text


# ============================================================
# LOAD DATASET
# ============================================================

df = pd.read_csv(
    INPUT_PATH,
    sep="\t",
    header=None,
    names=[
        "label",
        "message",
    ],
)


# ============================================================
# PREPROCESSING
# ============================================================

print("\n" + "=" * 70)
print("SPAM TEXT PREPROCESSING")
print("=" * 70)

print(
    f"\nTotal messages: {len(df)}"
)

print("\nCleaning messages...")

df["cleaned_message"] = (
    df["message"]
    .apply(clean_sms)
)


# ============================================================
# CHECK EMPTY RECORDS
# ============================================================

empty_count = (
    df["cleaned_message"]
    .str.strip()
    .eq("")
    .sum()
)

print(
    f"\nEmpty cleaned messages: "
    f"{empty_count}"
)


# ============================================================
# DISPLAY EXAMPLES
# ============================================================

print("\n" + "=" * 70)
print("PREPROCESSING EXAMPLES")
print("=" * 70)

for index in range(
    min(10, len(df))
):

    print(
        f"\nOriginal:\n"
        f"{df.loc[index, 'message']}"
    )

    print(
        f"\nCleaned:\n"
        f"{df.loc[index, 'cleaned_message']}"
    )


# ============================================================
# SAVE PROCESSED DATASET
# ============================================================

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True,
)

df[
    [
        "label",
        "message",
        "cleaned_message",
    ]
].to_csv(
    OUTPUT_PATH,
    index=False,
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("PREPROCESSING COMPLETE")
print("=" * 70)

print(
    f"Input file  : {INPUT_PATH}"
)

print(
    f"Output file : {OUTPUT_PATH}"
)

print(
    f"Rows saved  : {len(df)}"
)

print(
    f"Empty rows  : {empty_count}"
)