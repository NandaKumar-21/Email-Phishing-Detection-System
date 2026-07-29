"""
predict.py

Loads the trained model + TF-IDF vectorizer saved by train.py and exposes
a single function, predict_email, that turns raw subject/body text into
a prediction with a confidence score and per-class probabilities.

When it runs: imported (not run directly) by app.py's POST /predict
endpoint (Phase 7), and by the testing script in Phase 12.

Which files call this: app.py.
Which files this depends on: utils.py (for clean_text), and the
saved_models/model.joblib + vectorizer.joblib files produced by train.py.
"""

import os

import joblib

from utils import clean_text

# Paths are built relative to this file's own location (not the process's
# current working directory), so predict.py works correctly whether it's
# run as "python predict.py", imported by app.py (cwd = backend/), or
# imported from a script under notebooks/ (cwd = backend/notebooks/).
_BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(_BACKEND_DIR, "saved_models", "model.joblib")
VECTORIZER_PATH = os.path.join(_BACKEND_DIR, "saved_models", "vectorizer.joblib")

# Loaded once, at import time, instead of inside predict_email. Joblib
# deserialization (reading the model file back into memory) takes real
# time - tens of milliseconds - so doing it once per process instead of
# once per request is what keeps /predict fast.
_model = joblib.load(MODEL_PATH)
_vectorizer = joblib.load(VECTORIZER_PATH)

# NLTK lazily loads its WordNet corpus (used by the lemmatizer) into
# memory the first time it is actually used, not when nltk is imported.
# Measured: that first real use costs ~140MB and adds noticeable delay.
# Without this line, that cost would silently land on whichever user
# sends the first /predict request after the server starts. Paying it
# once here, at import time, means every request after startup has
# consistent, predictable latency.
clean_text("warmup")


def predict_email(subject: str, body: str) -> dict:
    """
    Classify one email as ham, spam, or phishing.

    Inputs:
        subject: the email subject line (str, may be empty).
        body: the email body text (str, may be empty).

    Output:
        {
            "prediction": "spam" | "ham" | "phishing",
            "confidence": float,               # probability of the winning class, 0-1
            "probabilities": {                 # probability of every class, 0-1
                "ham": float, "spam": float, "phishing": float
            }
        }

    Working:
        1. Combine subject + body into one string, exactly like
           utils.load_dataset does for training data - the model must
           see input shaped the same way it was trained on.
        2. Run the same clean_text() used during training (lowercase,
           strip HTML/URLs/punctuation, remove stopwords, lemmatize).
           Skipping this step would feed the model raw text full of
           tokens it never saw in that form during training, badly
           hurting accuracy.
        3. Transform with the already-fitted vectorizer (.transform, not
           .fit_transform - we must reuse the exact vocabulary and IDF
           weights learned during training, not learn a new one from a
           single email).
        4. model.predict_proba gives a probability for every class;
           the highest one is both the prediction and the confidence.

    Time Complexity: O(m) where m is the length of the combined text -
    dominated by clean_text's tokenization pass. Everything after that
    (vectorizing one row, predicting one row) is effectively constant
    time relative to the fixed vocabulary/model size.
    """
    combined_text = f"{subject or ''} {body or ''}".strip()
    cleaned = clean_text(combined_text)

    vectorized = _vectorizer.transform([cleaned])
    probabilities = _model.predict_proba(vectorized)[0]

    classes = _model.classes_
    prob_by_class = {cls: float(prob) for cls, prob in zip(classes, probabilities)}

    best_index = probabilities.argmax()
    prediction = classes[best_index]
    confidence = float(probabilities[best_index])

    return {
        "prediction": prediction,
        "confidence": confidence,
        "probabilities": prob_by_class,
    }


if __name__ == "__main__":
    result = predict_email(
        subject="Urgent: verify your account now",
        body="Click here to verify your account or it will be suspended within 24 hours.",
    )
    print(result)
