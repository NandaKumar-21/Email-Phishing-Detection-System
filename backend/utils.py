"""
utils.py

Shared helper functions used across the project (data loading, text
cleaning). Both train.py and the EDA notebook import from this file so the
labeling logic exists in exactly one place - if we ever change how labels
are built, we change it here only.
"""

from __future__ import annotations

import os
import re

# pandas/glob are intentionally NOT imported at module level. predict.py
# (the inference path used on every API request) only needs clean_text,
# which never touches pandas - importing it here would load ~100MB+ of
# library overhead into every prediction-serving process for a
# dependency it never uses. load_dataset/preprocess_dataframe (the
# training-only path) import pandas/glob locally, inside themselves.
from bs4 import BeautifulSoup
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

STOPWORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()

URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
NON_ALPHA_PATTERN = re.compile(r"[^a-z\s]")

# A handful of rows are corrupted mbox/folder artifacts tens of thousands of
# characters long (checked: only ~21 rows out of 82,486 exceed 100k chars).
# We truncate instead of dropping them, so we keep the label's signal
# without letting one freak row explode training time or TF-IDF vocabulary.
MAX_TEXT_LENGTH = 20000

# These two source files are pure phishing / fraud corpora (every row is a
# real phishing or advance-fee-fraud email). We know this because checking
# their label columns shows 100% label == 1, and their names match the
# well-known Nazario phishing corpus and the Nigerian ("419") fraud corpus.
PHISHING_SOURCES = {"Nazario", "Nigerian_Fraud"}

# These four source files are classic spam-vs-ham corpora (SpamAssassin,
# Enron-spam, Ling-spam, CEAS_08). Their label == 1 rows are unsolicited
# bulk email (spam), not targeted phishing.
SPAM_HAM_SOURCES = {"CEAS_08", "Enron", "Ling", "SpamAssasin"}

# phishing_email.csv is a pre-built concatenation of the six files above
# (82,486 rows = the exact sum of the other six). We skip it here, because
# loading it too would duplicate every row we already have.
EXCLUDED_SOURCES = {"phishing_email"}


_BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_DATA_DIR = os.path.join(_BACKEND_DIR, "data")


def load_dataset(data_dir: str = _DEFAULT_DATA_DIR) -> pd.DataFrame:
    """
    Load and label every raw CSV file inside data_dir into one combined
    DataFrame with three classes: ham, spam, phishing.

    Inputs:
        data_dir: folder containing the raw CSV files (default "data").

    Output:
        DataFrame with columns: subject, body, text, label, source.
        label is one of "ham", "spam", "phishing".

    Working:
        1. Find every .csv file in data_dir.
        2. Skip any file in EXCLUDED_SOURCES (the pre-merged duplicate).
        3. For each remaining file, keep only the subject/body/label
           columns (the extra sender/receiver/date/urls columns are not
           needed for a text classifier).
        4. Turn the raw 0/1 label into "ham" / "spam" / "phishing" based on
           which corpus the row came from (see the source-set comments
           above).
        5. Concatenate every file into one DataFrame.

    Time Complexity: O(n) where n is the total number of rows across all
    CSV files - each row is read and labeled exactly once.
    """
    import glob

    import pandas as pd

    all_frames = []

    csv_paths = sorted(glob.glob(os.path.join(data_dir, "*.csv")))

    for path in csv_paths:
        source_name = os.path.splitext(os.path.basename(path))[0]

        if source_name in EXCLUDED_SOURCES:
            continue

        df = pd.read_csv(path)

        # Every source file we care about has these three columns.
        # If a CSV doesn't have them, we skip it rather than crash - this
        # is the "auto-detect the correct dataset" behavior: only files
        # matching the expected schema are used.
        required_columns = {"subject", "body", "label"}
        if not required_columns.issubset(df.columns):
            continue

        df = df[["subject", "body", "label"]].copy()

        if source_name in PHISHING_SOURCES:
            df["label"] = df["label"].map({1: "phishing", 0: "ham"})
        elif source_name in SPAM_HAM_SOURCES:
            df["label"] = df["label"].map({1: "spam", 0: "ham"})
        else:
            # Unknown source file - we don't know how to interpret its
            # label column, so we skip it instead of guessing.
            continue

        df["source"] = source_name
        all_frames.append(df)

    combined = pd.concat(all_frames, ignore_index=True)

    # Drop rows where the label mapping failed (produced NaN) or where
    # both subject and body are missing - there is nothing to classify.
    combined = combined.dropna(subset=["label"])
    combined["subject"] = combined["subject"].fillna("")
    combined["body"] = combined["body"].fillna("")

    # The model works on one text field, not two. We keep subject and body
    # in the output too (useful for display/debugging) but build "text" as
    # what will actually be fed into TF-IDF later.
    combined["text"] = (combined["subject"] + " " + combined["body"]).str.strip()

    combined = combined[combined["text"] != ""]

    return combined.reset_index(drop=True)


def clean_text(text: str) -> str:
    """
    Clean one raw email text string so it is ready for TF-IDF.

    Inputs:
        text: raw subject + body string.

    Output:
        A single lowercase string of space-separated lemmas, with HTML,
        URLs, punctuation, digits and stopwords removed.

    Working (in order - order matters here):
        1. Truncate to MAX_TEXT_LENGTH to bound cost on the rare
           corrupted/huge row.
        2. Strip HTML tags with BeautifulSoup - emails (especially
           phishing ones) often contain raw HTML, and without this step
           tag names/attributes would pollute the vocabulary as fake
           "words".
        3. Lowercase everything, so "FREE" and "free" become the same
           token instead of two different vocabulary entries.
        4. Replace URLs with the literal token "urltoken" instead of
           deleting them outright. The presence of a link is itself a
           strong spam/phishing signal, but the exact domain is not
           (it's different in every email and would just bloat the
           vocabulary with one-off tokens), so we keep the *signal*
           while dropping the noise.
        5. Remove anything that isn't a lowercase letter or whitespace
           (punctuation and digits) - digits rarely carry meaning for a
           bag-of-words model and punctuation is not a TF-IDF token.
        6. Tokenize (split into words) and, for each token, drop English
           stopwords ("the", "is", "and", ...) since they appear in every
           class roughly equally and add no discriminative value, then
           lemmatize the rest ("running" -> "run", "offers" -> "offer")
           so different inflections of the same word count as one
           feature instead of several.

    Time Complexity: O(n) in the length of the text - each character is
    scanned a constant number of times across the regex/HTML/tokenize
    passes.
    """
    text = text[:MAX_TEXT_LENGTH]

    text = BeautifulSoup(text, "html.parser").get_text(separator=" ")

    text = text.lower()

    text = URL_PATTERN.sub(" urltoken ", text)

    text = NON_ALPHA_PATTERN.sub(" ", text)

    tokens = word_tokenize(text)
    cleaned_tokens = [
        LEMMATIZER.lemmatize(token)
        for token in tokens
        if token not in STOPWORDS and len(token) > 1
    ]

    return " ".join(cleaned_tokens)


def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply clean_text to every row and remove now-useless rows.

    Inputs:
        df: DataFrame with a "text" column, as returned by load_dataset().

    Output:
        The same DataFrame with a new "clean_text" column, duplicates
        removed, and rows that cleaned down to nothing dropped.

    Working:
        1. Drop rows that are exact duplicates on (text, label) - the
           EDA notebook found 45 of these; keeping them would let the
           same email be counted twice, biasing both training and the
           train/test split.
        2. Run clean_text on every row's "text" field.
        3. Drop rows where clean_text produced an empty string (e.g. an
           email that was 100% stopwords/punctuation/HTML has nothing
           left to learn from).

    Time Complexity: O(n * m) where n is the number of rows and m is the
    average text length - clean_text is applied once per row.
    """
    df = df.drop_duplicates(subset=["text", "label"]).reset_index(drop=True)
    df["clean_text"] = df["text"].apply(clean_text)

    df = df[df["clean_text"].str.len() > 0].reset_index(drop=True)

    return df


if __name__ == "__main__":
    data = load_dataset()
    print("Total rows:", len(data))
    print(data["label"].value_counts())
