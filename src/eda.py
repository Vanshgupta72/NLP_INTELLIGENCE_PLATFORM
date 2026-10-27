# Dataset loader se function import kar rahe hain
from data_loader import load_imdb_dataset


# Dataset ko load kar rahe hain
df = load_imdb_dataset()


# Dataset ki basic information print kar rahe hain
# print("Dataset Shape:")
# print(df.shape)


# Har column me missing values ki count check kar rahe hain
# print("\nMissing Values:")
# print(df.isnull().sum())


# Duplicate rows ki total count check kar rahe hain
# print("\nDuplicate Rows:")
# print(df.duplicated().sum())


# Sentiment classes ki frequency check kar rahe hain
# print("\nSentiment Distribution:")
# print(df["sentiment"].value_counts())


# Train aur test samples ki frequency check kar rahe hain
# print("\nTrain/Test Distribution:")
# print(df["split"].value_counts())


# Sirf duplicate rows ko identify kar rahe hain
duplicates = df[df.duplicated(keep=False)]

# Duplicate rows ki total count display kar rahe hain
# print("\nAll Duplicate Rows:")
# print(duplicates.shape)

# Duplicate rows ka sentiment distribution check kar rahe hain
# print("\nDuplicate Sentiment Distribution:")
# print(duplicates["sentiment"].value_counts())

# Duplicate rows train/test me kis split me hain, check kar rahe hain
# print("\nDuplicate Train/Test Distribution:")
# print(duplicates["split"].value_counts())

# Kuch duplicate examples display kar rahe hain
# print("\nDuplicate Examples:")
# print(duplicates.head(10))


# Train dataset ke reviews ko set me convert kar rahe hain
train_reviews = set(
    df[df["split"] == "train"]["review"]
)

# Test dataset ke reviews ko set me convert kar rahe hain
test_reviews = set(
    df[df["split"] == "test"]["review"]
)

# Train aur test me common reviews find kar rahe hain
overlap_reviews = train_reviews.intersection(test_reviews)

# Common reviews ki count
# print("\nTrain-Test Review Overlap:")
# print(len(overlap_reviews))

# Agar overlap hai to examples print karenge
# if len(overlap_reviews) > 0:

#     # print("\nOverlapping Review Examples:")

#     # for review in list(overlap_reviews)[:5]:
#     #     print(review[:200])
#     #     print("-" * 50)


# Train aur test ke overlapping reviews ko compare karenge
overlap_df = df[df["review"].isin(overlap_reviews)]

# Har overlapping review ke liye unique sentiment labels check kar rahe hain
label_counts = (
    overlap_df
    .groupby("review")["sentiment"]
    .nunique()
)

# Check kar rahe hain ki kitne overlapping reviews ke labels different hain
conflicting_reviews = label_counts[label_counts > 1]

# Conflicting reviews ki count print kar rahe hain
# print("\nOverlapping Reviews With Conflicting Labels:")
# print(len(conflicting_reviews))

# Agar conflicting reviews hain to unke examples display karenge
# if len(conflicting_reviews) > 0:

    # print("\nConflicting Examples:")

    # for review in conflicting_reviews.index[:5]:

    #     print("\nReview:")
    #     print(review[:300])

    #     print("\nLabels:")
    #     print(
    #         overlap_df[
    #             overlap_df["review"] == review
    #         ][["sentiment", "split"]]
    #     )

    #     print("-" * 60)

# -----------------------------------------
# REVIEW LENGTH ANALYSIS
# -----------------------------------------

# Calculate number of words in each review
df["review_length"] = df["review"].apply(
    lambda x: len(x.split())
)

# print("\nReview Length Statistics:")
# print(df["review_length"].describe())

# print("\nShortest Review:")
# print(df["review_length"].min())

# print("\nLongest Review:")
# print(df["review_length"].max())

# print("\nAverage Review Length:")
# print(df["review_length"].mean())

# print("\nAverage Review Length by Sentiment:")
# print(
#     df.groupby("sentiment")["review_length"].mean()
# )

# -----------------------------------------
# REVIEW LENGTH VISUALIZATION
# -----------------------------------------

import matplotlib.pyplot as plt
import seaborn as sns

# Plot overall review length distribution
plt.figure(figsize=(10, 6))

sns.histplot(
    data=df,
    x="review_length",
    bins=50
)

plt.title("Distribution of Review Lengths")
plt.xlabel("Number of Words")
plt.ylabel("Number of Reviews")
# plt.show()


# Compare review lengths by sentiment
plt.figure(figsize=(10, 6))

sns.boxplot(
    data=df,
    x="sentiment",
    y="review_length"
)

plt.title("Review Length by Sentiment")
plt.xlabel("Sentiment")
plt.ylabel("Number of Words")
# plt.show()

# -----------------------------------------
# TEXT CHARACTERISTICS
# -----------------------------------------

import re

# Count reviews containing HTML tags
html_tag_count = df["review"].apply(
    lambda x: bool(re.search(r"<[^>]+>", x))
).sum()

print("\nReviews Containing HTML Tags:")
# print(html_tag_count)


# Count reviews containing repeated punctuation
repeated_punctuation_count = df["review"].apply(
    lambda x: bool(re.search(r"[!?]{2,}", x))
).sum()

# print("\nReviews Containing Repeated Punctuation:")
# # print(repeated_punctuation_count)


# Count reviews containing uppercase letters
uppercase_count = df["review"].apply(
    lambda x: bool(re.search(r"[A-Z]", x))
).sum()

print("\nReviews Containing Uppercase Letters:")
# print(uppercase_count)


# -----------------------------------------
# MOST COMMON WORDS
# -----------------------------------------

from collections import Counter

# Combine all reviews into one large text
all_reviews = " ".join(df["review"])

# Extract alphabetic words and convert them to lowercase
words = re.findall(r"[A-Za-z]+", all_reviews.lower())

# Count frequency of every word
word_counts = Counter(words)

# Get the 20 most common words
most_common_words = word_counts.most_common(20)

# print("\nMost Common Words:")
# for word, count in most_common_words:
#     print(f"{word}: {count}")