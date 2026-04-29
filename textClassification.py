# Md. Atiqur Rahman Sifat
# ID: 0432410005101124 Section: 8B2

import pandas as pd
import re
from collections import Counter

# Loading dataset
df = pd.read_csv("D:\Capstone\EEW System\Projects\movie_review_dataset.csv")  # change filename

# Cleaning text
def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)  # remove punctuation
    return text

df["review"] = df["review"].apply(clean_text)

# Convert labels
df["Sentiment"] = df["Sentiment"].map({"Negative": 0, "Positive": 1})

# Build vocab
all_words = " ".join(df["review"]).split()
vocab = Counter(all_words)

word2idx = {word: i+1 for i, (word, _) in enumerate(vocab.items())}
word2idx["<PAD>"] = 0

def encode(text):
    return [word2idx.get(word, 0) for word in text.split()]

MAX_LEN = 40

def pad_truncate(seq):
    if len(seq) > MAX_LEN:
        return seq[:MAX_LEN]
    return seq + [0] * (MAX_LEN - len(seq))

df["encoded"] = df["review"].apply(lambda x: pad_truncate(encode(x)))