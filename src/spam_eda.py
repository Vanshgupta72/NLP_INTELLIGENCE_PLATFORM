# ============================================================
# SPAM DETECTION - EXPLORATORY DATA ANALYSIS
# ============================================================

import pandas as pd
from pathlib import Path
from collections import Counter


# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = Path("data/spam/SMSSpamCollection")


# ============================================================
# LOAD DATASET
# ============================================================

df = pd.read_csv(
    DATA_PATH,
    sep="\t",
    header=None,
    names=["label", "message"],
)


# ============================================================
# BASIC DATASET INFORMATION
# ============================================================

print("\n" + "=" * 70)
print("SPAM DETECTION DATASET - EDA")
print("=" * 70)

print("\nDataset Shape:")
print(df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nFirst 10 Records:")
print(df.head(10))


# ============================================================
# DATA TYPES
# ============================================================

print("\n" + "=" * 70)
print("DATA TYPES")
print("=" * 70)

print(df.dtypes)


# ============================================================
# MISSING VALUES
# ============================================================

print("\n" + "=" * 70)
print("MISSING VALUES")
print("=" * 70)

print(df.isnull().sum())


# ============================================================
# CLASS DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)
print("CLASS DISTRIBUTION")
print("=" * 70)

class_counts = df["label"].value_counts()

print(class_counts)

print("\nClass Distribution (%):")

class_percentages = (
    df["label"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

print(class_percentages)


# ============================================================
# DUPLICATE ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("DUPLICATE ANALYSIS")
print("=" * 70)

duplicate_count = df.duplicated().sum()

print("Exact duplicate rows:", duplicate_count)

duplicate_all_members = df.duplicated(
    keep=False
).sum()

print(
    "Rows belonging to duplicate groups:",
    duplicate_all_members
)


# ============================================================
# MESSAGE LENGTH
# ============================================================

df["message_length"] = (
    df["message"]
    .astype(str)
    .str.len()
)

print("\n" + "=" * 70)
print("MESSAGE LENGTH")
print("=" * 70)

print(df["message_length"].describe())


# ============================================================
# MESSAGE LENGTH BY CLASS
# ============================================================

print("\nAverage message length by class:")

print(
    df.groupby("label")["message_length"]
    .mean()
    .round(2)
)

print("\nMedian message length by class:")

print(
    df.groupby("label")["message_length"]
    .median()
)


# ============================================================
# WORD COUNT
# ============================================================

df["word_count"] = (
    df["message"]
    .astype(str)
    .str.split()
    .str.len()
)

print("\n" + "=" * 70)
print("WORD COUNT")
print("=" * 70)

print(df["word_count"].describe())


print("\nAverage word count by class:")

print(
    df.groupby("label")["word_count"]
    .mean()
    .round(2)
)

print("\nMedian word count by class:")

print(
    df.groupby("label")["word_count"]
    .median()
)


# ============================================================
# UPPERCASE CHARACTER ANALYSIS
# ============================================================

df["uppercase_count"] = (
    df["message"]
    .astype(str)
    .str.count(r"[A-Z]")
)

print("\n" + "=" * 70)
print("UPPERCASE CHARACTER ANALYSIS")
print("=" * 70)

print(
    df.groupby("label")["uppercase_count"]
    .mean()
    .round(2)
)


# ============================================================
# DIGIT ANALYSIS
# ============================================================

df["digit_count"] = (
    df["message"]
    .astype(str)
    .str.count(r"\d")
)

print("\n" + "=" * 70)
print("DIGIT ANALYSIS")
print("=" * 70)

print(
    df.groupby("label")["digit_count"]
    .mean()
    .round(2)
)


# ============================================================
# EXCLAMATION MARK ANALYSIS
# ============================================================

df["exclamation_count"] = (
    df["message"]
    .astype(str)
    .str.count("!")
)

print("\n" + "=" * 70)
print("EXCLAMATION MARK ANALYSIS")
print("=" * 70)

print(
    df.groupby("label")["exclamation_count"]
    .mean()
    .round(2)
)


# ============================================================
# QUESTION MARK ANALYSIS
# ============================================================

df["question_count"] = (
    df["message"]
    .astype(str)
    .str.count(r"\?")
)

print("\n" + "=" * 70)
print("QUESTION MARK ANALYSIS")
print("=" * 70)

print(
    df.groupby("label")["question_count"]
    .mean()
    .round(2)
)


# ============================================================
# HAM EXAMPLES
# ============================================================

print("\n" + "=" * 70)
print("HAM EXAMPLES")
print("=" * 70)

ham_examples = (
    df[df["label"] == "ham"]["message"]
    .head(10)
)

for index, message in enumerate(
    ham_examples,
    start=1
):
    print(f"{index}. {message}")


# ============================================================
# SPAM EXAMPLES
# ============================================================

print("\n" + "=" * 70)
print("SPAM EXAMPLES")
print("=" * 70)

spam_examples = (
    df[df["label"] == "spam"]["message"]
    .head(10)
)

for index, message in enumerate(
    spam_examples,
    start=1
):
    print(f"{index}. {message}")


# ============================================================
# MOST COMMON WORDS
# ============================================================

print("\n" + "=" * 70)
print("MOST COMMON RAW WORDS")
print("=" * 70)

all_words = (
    " ".join(
        df["message"]
        .astype(str)
    )
    .lower()
    .split()
)

word_counts = Counter(all_words)

print(
    word_counts.most_common(30)
)


# ============================================================
# MOST COMMON SPAM WORDS
# ============================================================

print("\n" + "=" * 70)
print("MOST COMMON SPAM WORDS")
print("=" * 70)

spam_text = (
    " ".join(
        df[df["label"] == "spam"]["message"]
        .astype(str)
    )
    .lower()
    .split()
)

spam_word_counts = Counter(spam_text)

print(
    spam_word_counts.most_common(30)
)


# ============================================================
# MOST COMMON HAM WORDS
# ============================================================

print("\n" + "=" * 70)
print("MOST COMMON HAM WORDS")
print("=" * 70)

ham_text = (
    " ".join(
        df[df["label"] == "ham"]["message"]
        .astype(str)
    )
    .lower()
    .split()
)

ham_word_counts = Counter(ham_text)

print(
    ham_word_counts.most_common(30)
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("EDA SUMMARY")
print("=" * 70)

print(f"Total messages       : {len(df)}")

print(
    f"Ham messages         : "
    f"{(df['label'] == 'ham').sum()}"
)

print(
    f"Spam messages        : "
    f"{(df['label'] == 'spam').sum()}"
)

print(
    f"Duplicate rows       : "
    f"{df.duplicated().sum()}"
)

print(
    f"Missing values       : "
    f"{df.isnull().sum().sum()}"
)

print(
    f"Average message len  : "
    f"{df['message_length'].mean():.2f}"
)

print(
    f"Average word count   : "
    f"{df['word_count'].mean():.2f}"
)

print("\nEDA completed successfully.")