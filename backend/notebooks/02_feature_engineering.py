"""
Phase 4 demonstration script - Bag of Words vs TF-IDF vs N-Grams.

This is a teaching script, not part of the production pipeline (train.py
builds its own TfidfVectorizer). It exists purely to print small, concrete
examples so the math behind each method is visible on real project data.
"""

import sys

sys.path.append("..")

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from utils import clean_text

samples_raw = [
    "Free money now click here to claim your free prize",
    "Meeting scheduled for tomorrow at the office",
    "Click here to verify your account or it will be suspended",
]
samples = [clean_text(s) for s in samples_raw]
print("Cleaned samples:")
for s in samples:
    print(" -", s)
print()

# ---------------------------------------------------------------
# 1. Bag of Words (raw counts)
# ---------------------------------------------------------------
bow = CountVectorizer()
bow_matrix = bow.fit_transform(samples)
print("=== Bag of Words ===")
print("Vocabulary size:", len(bow.vocabulary_))
print("Matrix shape:", bow_matrix.shape)
print(bow_matrix.toarray())
print("Feature names:", bow.get_feature_names_out())
print()

# ---------------------------------------------------------------
# 2. TF-IDF
# ---------------------------------------------------------------
tfidf = TfidfVectorizer()
tfidf_matrix = tfidf.fit_transform(samples)
print("=== TF-IDF ===")
print("Matrix shape:", tfidf_matrix.shape)
np.set_printoptions(precision=3, suppress=True)
print(tfidf_matrix.toarray())
print()

# Show the actual TF-IDF math for one word by hand, to make the formula concrete
word = "free"
if word in tfidf.vocabulary_:
    col = tfidf.vocabulary_[word]
    doc_index = 0
    tf = samples[doc_index].split().count(word) / len(samples[doc_index].split())
    n_docs = len(samples)
    df_count = sum(1 for s in samples if word in s.split())
    idf = np.log((1 + n_docs) / (1 + df_count)) + 1
    print(f"Manual check for word '{word}' in document 0:")
    print(f"  term frequency (tf) = {tf:.4f}")
    print(f"  document frequency (df) = {df_count} out of {n_docs} docs")
    print(f"  idf = ln((1+N)/(1+df)) + 1 = {idf:.4f}")
    print(f"  raw tf * idf = {tf * idf:.4f}  (sklearn then L2-normalizes the row)")
    print(f"  sklearn's actual value = {tfidf_matrix[doc_index, col]:.4f}")
print()

# ---------------------------------------------------------------
# 3. N-Grams (bigrams)
# ---------------------------------------------------------------
bigram = CountVectorizer(ngram_range=(1, 2))
bigram_matrix = bigram.fit_transform(samples)
print("=== Bigrams (1-2 grams) ===")
print("Vocabulary size:", len(bigram.vocabulary_))
print("Sample bigram features:", [f for f in bigram.get_feature_names_out() if " " in f][:10])
