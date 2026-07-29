"""
train.py

Trains and compares three classifiers (Multinomial Naive Bayes, Logistic
Regression, Random Forest) for 3-class email classification (ham, spam,
phishing), picks the best one by macro-F1, and saves the winning
vectorizer + model to backend/saved_models/ with joblib.

When it runs: manually, whenever we want to retrain (new data, changed
preprocessing, or a scheduled retrain job). It is also what the FastAPI
POST /train endpoint calls in Phase 7.

Which files call this: app.py (Phase 7) triggers this via the /train
endpoint. predict.py (Phase 6) loads the *output* of this script
(saved_models/model.joblib, saved_models/vectorizer.joblib) but never
calls train.py directly.
"""

import json
import os
import time

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import LabelBinarizer

from utils import load_dataset, preprocess_dataframe

RANDOM_STATE = 42
TEST_SIZE = 0.2
SAVED_MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "saved_models")


def prepare_data():
    """
    Load the raw CSVs, clean the text, and split into train/test sets.

    Output:
        X_train, X_test: cleaned text (pandas Series of strings).
        y_train, y_test: string labels ("ham"/"spam"/"phishing").

    Working: load_dataset() merges the 6 raw CSVs into 3 labeled classes
    (see utils.py), preprocess_dataframe() cleans every row's text, then
    train_test_split divides the result 80/20. stratify=labels keeps the
    same ham/spam/phishing proportions in both the train and test sets -
    without it, a random split could (by bad luck) leave the test set
    with almost no phishing examples, since phishing is only ~6% of the
    data, making the evaluation unreliable.

    Time Complexity: O(n) for the split itself; dominated by the O(n*m)
    cost of preprocess_dataframe (n rows, m average text length).
    """
    df = load_dataset()
    df = preprocess_dataframe(df)

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"],
        df["label"],
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df["label"],
    )
    return X_train, X_test, y_train, y_test


def build_vectorizer():
    """
    Create the TF-IDF vectorizer with the settings chosen in Phase 4:
    unigrams + bigrams, capped at 5000 features (see Phase 4 explanation
    for why: bigrams capture phishing phrases like "verify account";
    max_features bounds vocabulary size/memory and drops one-off rare
    n-grams).
    """
    return TfidfVectorizer(ngram_range=(1, 2), max_features=5000, min_df=2)


def get_models():
    """
    Return the 3 candidate models as a name -> estimator dict.

    - MultinomialNB: the classic baseline for text classification: fast,
      works well on sparse word-count-like features, very few
      hyperparameters to tune.
    - LogisticRegression: a strong linear baseline that, unlike Naive
      Bayes, does not assume feature independence, and gives
      well-calibrated probabilities - max_iter is raised because TF-IDF
      features are high-dimensional and the default 100 iterations is
      often not enough to converge.
    - RandomForestClassifier: a non-linear ensemble of decision trees,
      included to check whether tree-based splits beat linear boundaries
      on this feature set. n_jobs=-1 uses every CPU core to parallelize
      training across trees.
    """
    return {
        "Multinomial Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1
        ),
    }


def evaluate_model(model, X_test_vec, y_test, classes):
    """
    Compute every metric asked for in Phase 5 for one already-fitted model.

    Inputs:
        model: a fitted classifier with .predict and .predict_proba.
        X_test_vec: TF-IDF-transformed test features.
        y_test: true string labels for the test set.
        classes: sorted list of class names, used to fix the column
                 order of predict_proba for the ROC AUC calculation.

    Output:
        dict of metric name -> value, plus the raw confusion matrix and
        the full text classification_report.

    Working: predictions come from model.predict; probabilities from
    model.predict_proba (needed for ROC AUC, which measures how well the
    model ranks the true class above the others, not just its final
    hard prediction). Precision/recall/F1 use average="macro" - this
    computes the metric separately per class then takes the plain
    average, so the tiny phishing class (~6% of data) counts exactly as
    much as ham or spam. average="weighted" or plain accuracy would let
    the majority classes dominate and could hide a model that is bad at
    catching phishing specifically - the one class where missing it is
    most costly.

    Time Complexity: O(n) in the number of test rows for the sklearn
    metric functions.
    """
    y_pred = model.predict(X_test_vec)
    y_proba = model.predict_proba(X_test_vec)

    lb = LabelBinarizer()
    lb.fit(classes)
    y_test_binarized = lb.transform(y_test)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision_macro": precision_score(y_test, y_pred, average="macro"),
        "recall_macro": recall_score(y_test, y_pred, average="macro"),
        "f1_macro": f1_score(y_test, y_pred, average="macro"),
        "roc_auc_macro": roc_auc_score(
            y_test_binarized, y_proba, average="macro", multi_class="ovr"
        ),
    }

    report = classification_report(y_test, y_pred, digits=3)
    cm = confusion_matrix(y_test, y_pred, labels=classes)

    return metrics, report, cm


def main():
    print("Loading and cleaning data...")
    X_train, X_test, y_train, y_test = prepare_data()
    print(f"Train rows: {len(X_train)}, Test rows: {len(X_test)}")

    classes = sorted(y_train.unique())
    print("Classes:", classes)

    vectorizer = build_vectorizer()
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    print("TF-IDF vocabulary size:", len(vectorizer.vocabulary_))

    results = {}
    fitted_models = {}

    for name, model in get_models().items():
        print(f"\nTraining {name}...")
        start = time.time()
        model.fit(X_train_vec, y_train)
        train_time = time.time() - start

        metrics, report, cm = evaluate_model(model, X_test_vec, y_test, classes)
        metrics["train_time_seconds"] = round(train_time, 2)

        results[name] = metrics
        fitted_models[name] = model

        print(f"{name} trained in {train_time:.1f}s")
        print(report)

    comparison_df = pd.DataFrame(results).T
    comparison_df = comparison_df[
        ["accuracy", "precision_macro", "recall_macro", "f1_macro",
         "roc_auc_macro", "train_time_seconds"]
    ]
    print("\n=== Model Comparison (macro-averaged) ===")
    print(comparison_df.round(4).to_string())

    # Pick the best model by macro-F1, but with a practical tie-break:
    # if another model scores within 1% (absolute) of the top F1, prefer
    # whichever of those near-tied models trains fastest. A handful of
    # trees splitting slightly differently is not worth a 30x slower,
    # far larger model to serve in production - this is a real MLOps
    # trade-off, not just an academic metric comparison.
    top_f1 = comparison_df["f1_macro"].max()
    near_best = comparison_df[comparison_df["f1_macro"] >= top_f1 - 0.01]
    best_name = near_best["train_time_seconds"].idxmin()
    best_model = fitted_models[best_name]
    print(f"\nHighest macro-F1: {comparison_df['f1_macro'].idxmax()} ({top_f1:.4f})")
    print(f"Selected model (best F1 within 0.01, fastest to train): {best_name}")

    _, _, best_cm = evaluate_model(best_model, X_test_vec, y_test, classes)
    disp = ConfusionMatrixDisplay(confusion_matrix=best_cm, display_labels=classes)
    disp.plot(cmap="Blues", values_format="d")
    plt.title(f"Confusion Matrix - {best_name} (best model)")
    plt.tight_layout()
    plt.savefig(f"{SAVED_MODELS_DIR}/confusion_matrix.png", dpi=120)
    plt.close()

    joblib.dump(best_model, f"{SAVED_MODELS_DIR}/model.joblib")
    joblib.dump(vectorizer, f"{SAVED_MODELS_DIR}/vectorizer.joblib")

    with open(f"{SAVED_MODELS_DIR}/metrics.json", "w") as f:
        json.dump(
            {
                "best_model": best_name,
                "classes": classes,
                "comparison": comparison_df.round(4).to_dict(orient="index"),
            },
            f,
            indent=2,
        )

    comparison_df.round(4).to_csv(f"{SAVED_MODELS_DIR}/model_comparison.csv")

    print(f"\nSaved best model ({best_name}) and vectorizer to {SAVED_MODELS_DIR}/")


if __name__ == "__main__":
    main()
