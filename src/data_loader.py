# tarfile module ko import kar rahe hain
# Iska use .tar.gz archive ko read karne ke liye hoga
import tarfile

# pandas ko import kar rahe hain
# Iska use loaded data ko DataFrame me convert karne ke liye hoga
import pandas as pd


# Dataset archive ka path define kar rahe hain
DATASET_PATH = "data/aclImdb_v1.tar.gz"


# IMDb dataset ko load karne ke liye function define kar rahe hain
def load_imdb_dataset():

    # Har review ka data temporarily store karne ke liye empty list
    records = []

    # .tar.gz dataset ko read mode me open kar rahe hain
    # "r" = read
    # "gz" = gzip compressed file
    with tarfile.open(DATASET_PATH, "r:gz") as tar:

        # Archive ke andar available har item ko one-by-one access karenge
        for member in tar.getmembers():

            # Agar current item actual file nahi hai
            # to usko skip kar do
            if not member.isfile():
                continue

            # Current file ka path/name store kar rahe hain
            path = member.name


            # Agar file train/pos folder ke andar hai
            # to iska sentiment positive hai
            if "/train/pos/" in path:

                # Sentiment label set kar rahe hain
                sentiment = "positive"

                # Dataset split ko train set mark kar rahe hain
                split = "train"


            # Agar file train/neg folder ke andar hai
            # to iska sentiment negative hai
            elif "/train/neg/" in path:

                # Sentiment label set kar rahe hain
                sentiment = "negative"

                # Dataset split ko train set mark kar rahe hain
                split = "train"


            # Agar file test/pos folder ke andar hai
            elif "/test/pos/" in path:

                # Sentiment label positive hai
                sentiment = "positive"

                # Dataset split test hai
                split = "test"


            # Agar file test/neg folder ke andar hai
            elif "/test/neg/" in path:

                # Sentiment label negative hai
                sentiment = "negative"

                # Dataset split test hai
                split = "test"


            # Agar file in chaar categories me se kisi me nahi hai
            # to us file ko ignore kar denge
            else:
                continue


            # Archive ke andar se current file ko read karne ki koshish
            file = tar.extractfile(member)


            # Agar file read nahi ho paayi
            # to us file ko skip kar denge
            if file is None:
                continue


            # File ke bytes ko read kar rahe hain
            # Aur UTF-8 text me convert kar rahe hain
            text = file.read().decode("utf-8")


            # Current review ki information dictionary me store kar rahe hain
            records.append({

                # Actual review text
                "review": text,

                # Review ka sentiment
                "sentiment": sentiment,

                # Review train hai ya test
                "split": split
            })


    # List of dictionaries ko pandas DataFrame me convert kar rahe hain
    return pd.DataFrame(records)


# Ye check karta hai ki file directly run ki gayi hai
# ya kisi aur Python file se import ki gayi hai
if __name__ == "__main__":

    # Dataset load karne wale function ko call kar rahe hain
    df = load_imdb_dataset()


    # Dataset me kitni rows aur columns hain, wo print karenge
    print("Dataset shape:", df.shape)

    # Readability ke liye blank line
    print()


    # Dataset ki first 5 rows display karenge
    print(df.head())

    # Readability ke liye blank line
    print()


    # Positive aur negative reviews ki count display karenge
    print(df["sentiment"].value_counts())

    # Readability ke liye blank line
    print()


    # Train aur test reviews ki count display karenge
    print(df["split"].value_counts())