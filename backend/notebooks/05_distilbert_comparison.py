"""
Phase 14 - TF-IDF + Logistic Regression vs fine-tuned DistilBERT.

This is a teaching/comparison script, kept entirely separate from the
production pipeline (train.py / predict.py are untouched - the shipped
app still uses TF-IDF + Logistic Regression). It exists to answer one
question with real numbers: does a transformer meaningfully beat our
much simpler, much cheaper baseline on this task?

Fast-comparison configuration (deliberately small, for a CPU-only
machine with no GPU): 2000 training emails, 500 validation emails, 1000
test emails, 2 epochs, batch size 8. This is a compute-budget trade-off,
not a scientific ideal - we say so explicitly in the results.

All three splits are stratified samples drawn from the SAME train/test
split train.py used for the production model (same random_state), so
the test emails DistilBERT is scored on are a subset of the same pool
the TF-IDF baseline was validated against - the comparison is fair,
only the model and its input representation differ (DistilBERT sees
raw text; TF-IDF sees our cleaned text, via the real predict_email()).
"""

import copy
import gc
import os
import sys
import time

sys.path.append("..")

import matplotlib.pyplot as plt
import torch
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import DistilBertForSequenceClassification, DistilBertTokenizerFast

from utils import load_dataset, preprocess_dataframe

RANDOM_STATE = 42
TEST_SIZE = 0.2  # same as train.py, to rebuild the identical base split

TRAIN_SAMPLE_SIZE = 2000
VAL_SAMPLE_SIZE = 500
TEST_SAMPLE_SIZE = 1000

MAX_LENGTH = 128
EPOCHS = 2
BATCH_SIZE = 4  # reduced from 8: this machine hit an out-of-memory
# crash during the first run (see train_distilbert's optimizer comment
# below) - a smaller batch trims per-step activation memory as one part
# of closing that gap
NUM_WORKERS = 0  # DataLoader multiprocessing workers - 0 avoids the
# multiprocessing-spawn issues that occur on Windows when a script is
# not guarded correctly; single-process loading is also simply less
# overhead at these small sample sizes.
LOG_EVERY_N_STEPS = 100

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# --- CPU optimization -------------------------------------------------
# With no GPU, every matrix multiply in DistilBERT's forward/backward
# pass runs on CPU. PyTorch does not always default to using every
# available core for these ops, so we set it explicitly - this is the
# single most impactful "free" CPU speedup available without changing
# the model itself (no accuracy cost, unlike e.g. freezing layers).
if DEVICE == "cpu":
    torch.set_num_threads(os.cpu_count())

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BEST_MODEL_DIR = os.path.join(SCRIPT_DIR, "..", "saved_models", "distilbert_best")

print(f"Device: {DEVICE}", flush=True)
if DEVICE == "cpu":
    print(f"CPU threads available and in use: {os.cpu_count()}", flush=True)


def stratified_sample(texts, labels, n, seed=RANDOM_STATE):
    """Take a stratified sample of size n, keeping class proportions."""
    if n >= len(texts):
        return list(texts), list(labels)
    sampled_texts, _, sampled_labels, _ = train_test_split(
        texts, labels, train_size=n, random_state=seed, stratify=labels
    )
    return sampled_texts, sampled_labels


class EmailDataset(Dataset):
    """
    Wraps tokenized text + labels for PyTorch's DataLoader.

    Working: tokenizing everything up-front (in __init__) rather than
    per-item trades memory for speed, which is fine at our sample sizes
    (thousands, not millions, of rows).
    """

    def __init__(self, texts, labels, tokenizer, label_to_id):
        encodings = tokenizer(
            list(texts), truncation=True, padding=True, max_length=MAX_LENGTH
        )
        self.input_ids = encodings["input_ids"]
        self.attention_mask = encodings["attention_mask"]
        self.labels = [label_to_id[label] for label in labels]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids": torch.tensor(self.input_ids[idx]),
            "attention_mask": torch.tensor(self.attention_mask[idx]),
            "labels": torch.tensor(self.labels[idx]),
        }


def rebuild_train_test_split():
    """
    Reproduce the exact same train/test split train.py used, but keep
    the RAW "text" column (not "clean_text") - DistilBERT's own
    tokenizer handles casing/punctuation/subwords itself, and stripping
    that information (as our TF-IDF cleaning does) would only hurt a
    transformer, which is designed to use it.
    """
    df = load_dataset()
    df = preprocess_dataframe(df)  # same dedup/empty-row removal as train.py

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"],
        test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=df["label"],
    )

    # Convert to plain lists and drop the full DataFrame immediately.
    # preprocess_dataframe's output holds subject/body/text/clean_text
    # for all ~82,439 rows at once (several copies of every email's
    # text) - that's real memory (measured contributing to the OOM
    # below) we have no further use for once we've pulled out our small
    # train/test slices.
    X_train, X_test = list(X_train), list(X_test)
    y_train, y_test = list(y_train), list(y_test)
    del df
    gc.collect()

    return X_train, X_test, y_train, y_test


def evaluate_tfidf_baseline(X_eval_text, y_eval):
    """Evaluate the already-trained, already-shipped TF-IDF + Logistic
    Regression model (Phase 5/6) on the same eval sample, for a fair
    side-by-side comparison. Reuses predict_email() (the exact same
    function the live API calls) one email at a time, so the timing
    reflects real single-request latency, not a batch-optimized path."""
    from predict import predict_email

    start = time.perf_counter()
    y_pred = [predict_email("", text)["prediction"] for text in X_eval_text]
    inference_time = time.perf_counter() - start

    return compute_metrics(y_eval, y_pred, inference_time, len(X_eval_text))


def compute_metrics(y_true, y_pred, inference_time, n_examples):
    classes = sorted(set(y_true) | set(y_pred))
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "inference_time_per_email_ms": inference_time / n_examples * 1000,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=classes),
        "classes": classes,
    }


def run_distilbert_inference(model, tokenizer, label_to_id, id_to_label, X_text, y_true):
    """Forward-pass-only evaluation - shared by validation (during
    training) and the final test-set evaluation."""
    model.eval()
    dataset = EmailDataset(X_text, y_true, tokenizer, label_to_id)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS)

    all_preds = []
    start = time.perf_counter()
    with torch.no_grad():
        for batch in loader:
            outputs = model(
                input_ids=batch["input_ids"].to(DEVICE),
                attention_mask=batch["attention_mask"].to(DEVICE),
            )
            preds = torch.argmax(outputs.logits, dim=1).cpu().numpy()
            all_preds.extend(preds)
    inference_time = time.perf_counter() - start

    y_pred = [id_to_label[p] for p in all_preds]
    return compute_metrics(y_true, y_pred, inference_time, len(X_text))


def train_distilbert(X_train_text, y_train, X_val_text, y_val):
    """
    Fine-tune DistilBERT, validating after every epoch and keeping only
    the best-scoring weights (by validation macro-F1) in memory - if a
    later epoch overfits and gets worse, we still ship the better one.
    """
    print("Loading tokenizer and pretrained distilbert-base-uncased weights...", flush=True)
    tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")
    classes = sorted(set(y_train) | set(y_val))
    label_to_id = {label: i for i, label in enumerate(classes)}
    id_to_label = {i: label for label, i in label_to_id.items()}

    model = DistilBertForSequenceClassification.from_pretrained(
        "distilbert-base-uncased", num_labels=len(classes)
    ).to(DEVICE)

    train_dataset = EmailDataset(X_train_text, y_train, tokenizer, label_to_id)
    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS
    )
    total_steps = len(train_loader) * EPOCHS
    print(f"Training on {len(train_dataset)} examples, "
          f"{len(train_loader)} steps/epoch, {total_steps} steps total", flush=True)

    # SGD+momentum instead of AdamW: AdamW keeps two extra buffers per
    # parameter (exp_avg, exp_avg_sq) - for this 66.9M-parameter model
    # that's ~536MB of optimizer state alone, and it was allocating
    # exactly that state (a 768x3072 layer's exp_avg buffer, 9.4MB) when
    # this machine ran out of memory on the previous attempt. SGD with
    # momentum needs only one buffer per parameter (~268MB), halving
    # that fixed cost. A higher learning rate (1e-3 vs Adam's typical
    # 2e-5) compensates for SGD's lack of per-parameter adaptive scaling
    # over just 2 epochs. This is a deliberate memory-vs-convergence
    # trade-off for this constrained environment, not a general
    # recommendation - AdamW is still the better default when memory
    # allows it.
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3, momentum=0.9)

    # Release any interpreter garbage (tokenization intermediates, the
    # "Loading weights" progress-bar objects, etc.) before the first
    # optimizer step, which is exactly where the earlier OOM crash
    # happened - give that allocation the most headroom we can.
    gc.collect()

    best_val_f1 = -1.0
    best_state_dict = None
    overall_start = time.time()

    for epoch in range(EPOCHS):
        model.train()
        epoch_start = time.time()
        running_loss = 0.0
        total_loss = 0.0

        for step, batch in enumerate(train_loader, start=1):
            optimizer.zero_grad()
            outputs = model(
                input_ids=batch["input_ids"].to(DEVICE),
                attention_mask=batch["attention_mask"].to(DEVICE),
                labels=batch["labels"].to(DEVICE),
            )
            outputs.loss.backward()
            optimizer.step()

            loss_value = outputs.loss.item()
            running_loss += loss_value
            total_loss += loss_value

            if step % LOG_EVERY_N_STEPS == 0 or step == len(train_loader):
                avg_recent_loss = running_loss / min(LOG_EVERY_N_STEPS, step)
                elapsed = time.time() - epoch_start
                print(
                    f"  Epoch {epoch + 1}/{EPOCHS} - step {step}/{len(train_loader)} "
                    f"- avg loss (last {min(LOG_EVERY_N_STEPS, step)} steps): "
                    f"{avg_recent_loss:.4f} - elapsed: {elapsed:.1f}s",
                    flush=True,
                )
                running_loss = 0.0

        avg_epoch_loss = total_loss / len(train_loader)
        epoch_time = time.time() - epoch_start

        val_metrics = run_distilbert_inference(
            model, tokenizer, label_to_id, id_to_label, X_val_text, y_val
        )
        print(
            f"Epoch {epoch + 1}/{EPOCHS} complete - avg train loss: {avg_epoch_loss:.4f} - "
            f"val accuracy: {val_metrics['accuracy']:.4f} - "
            f"val F1 (macro): {val_metrics['f1_macro']:.4f} - "
            f"epoch time: {epoch_time:.1f}s",
            flush=True,
        )

        if val_metrics["f1_macro"] > best_val_f1:
            best_val_f1 = val_metrics["f1_macro"]
            best_state_dict = copy.deepcopy(model.state_dict())
            print(f"  -> new best (val F1 {best_val_f1:.4f}), keeping this checkpoint", flush=True)
        else:
            print(f"  -> not an improvement (best remains {best_val_f1:.4f})", flush=True)

    train_time = time.time() - overall_start

    # Load the best-scoring weights back in before returning - "save the
    # best model only" means the checkpoint written to disk (below) and
    # the model object we evaluate on the test set are both the best
    # epoch, not necessarily the last one.
    model.load_state_dict(best_state_dict)
    os.makedirs(BEST_MODEL_DIR, exist_ok=True)
    model.save_pretrained(BEST_MODEL_DIR)
    tokenizer.save_pretrained(BEST_MODEL_DIR)
    print(f"Best model (val F1 {best_val_f1:.4f}) saved to {BEST_MODEL_DIR}", flush=True)

    return model, tokenizer, label_to_id, id_to_label, train_time, best_val_f1


def print_report(name, metrics):
    print(f"\n--- {name} ---")
    print(f"Accuracy:            {metrics['accuracy']:.4f}")
    print(f"Precision (macro):   {metrics['precision_macro']:.4f}")
    print(f"Recall (macro):      {metrics['recall_macro']:.4f}")
    print(f"F1 (macro):          {metrics['f1_macro']:.4f}")
    print(f"Inference time/email: {metrics['inference_time_per_email_ms']:.3f} ms")
    print(f"Confusion matrix (rows=true, cols=predicted, order={metrics['classes']}):")
    print(metrics["confusion_matrix"])


def save_confusion_matrix_plot(metrics, title, filename):
    disp = ConfusionMatrixDisplay(
        confusion_matrix=metrics["confusion_matrix"], display_labels=metrics["classes"]
    )
    disp.plot(cmap="Blues", values_format="d")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(filename, dpi=120)
    plt.close()


def main():
    print("Rebuilding the same base train/test split used in Phase 5...", flush=True)
    X_train_pool, X_test_pool, y_train_pool, y_test_pool = rebuild_train_test_split()

    # 2000 train + 500 val sampled together from the train pool (so they
    # don't overlap), 1000 test sampled from the held-out test pool.
    X_trainval, y_trainval = stratified_sample(
        list(X_train_pool), list(y_train_pool), TRAIN_SAMPLE_SIZE + VAL_SAMPLE_SIZE
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval,
        train_size=TRAIN_SAMPLE_SIZE, random_state=RANDOM_STATE, stratify=y_trainval,
    )
    X_test, y_test = stratified_sample(
        list(X_test_pool), list(y_test_pool), TEST_SAMPLE_SIZE
    )

    # Free the full pools (tens of thousands of email strings each) - we
    # only need the small samples pulled out above from here on.
    del X_train_pool, X_test_pool, y_train_pool, y_test_pool, X_trainval, y_trainval
    gc.collect()

    print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}", flush=True)

    # DistilBERT trains FIRST, before the TF-IDF baseline is evaluated.
    # evaluate_tfidf_baseline() imports predict.py, whose first
    # clean_text() call lazily loads NLTK's WordNet corpus (~140MB,
    # never released for the rest of the process - see Phase 13). We
    # want that overhead to NOT be resident during DistilBERT's peak
    # memory moment (model + gradients + optimizer state all allocated
    # at once), which is what caused the earlier OOM crash.
    print("\n=== Fine-tuning DistilBERT ===", flush=True)
    model, tokenizer, label_to_id, id_to_label, train_time, best_val_f1 = train_distilbert(
        X_train, y_train, X_val, y_val
    )
    print(f"\nTotal DistilBERT training time: {train_time:.1f}s "
          f"({train_time/60:.1f} min) for {EPOCHS} epochs over {len(X_train)} examples", flush=True)

    print("\n=== Evaluating best DistilBERT checkpoint on the test set ===", flush=True)
    bert_results = run_distilbert_inference(model, tokenizer, label_to_id, id_to_label, X_test, y_test)
    print_report("DistilBERT (best checkpoint)", bert_results)

    print("\n=== Evaluating existing TF-IDF + Logistic Regression baseline (on test set) ===", flush=True)
    tfidf_results = evaluate_tfidf_baseline(X_test, y_test)
    print_report("TF-IDF + Logistic Regression", tfidf_results)

    save_confusion_matrix_plot(
        tfidf_results, "Confusion Matrix - TF-IDF + Logistic Regression",
        os.path.join(SCRIPT_DIR, "confusion_matrix_tfidf.png"),
    )
    save_confusion_matrix_plot(
        bert_results, "Confusion Matrix - DistilBERT (best checkpoint)",
        os.path.join(SCRIPT_DIR, "confusion_matrix_distilbert.png"),
    )

    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("\n=== Final Comparison (same 1000-email test set) ===")
    print(f"{'Metric':<28}{'TF-IDF + LogReg':<20}{'DistilBERT':<20}")
    print(f"{'Accuracy':<28}{tfidf_results['accuracy']:<20.4f}{bert_results['accuracy']:<20.4f}")
    print(f"{'Precision (macro)':<28}{tfidf_results['precision_macro']:<20.4f}{bert_results['precision_macro']:<20.4f}")
    print(f"{'Recall (macro)':<28}{tfidf_results['recall_macro']:<20.4f}{bert_results['recall_macro']:<20.4f}")
    print(f"{'F1 (macro)':<28}{tfidf_results['f1_macro']:<20.4f}{bert_results['f1_macro']:<20.4f}")
    print(f"{'Inference time/email':<28}{tfidf_results['inference_time_per_email_ms']:<20.3f}{bert_results['inference_time_per_email_ms']:<20.3f}")
    print(f"{'Training time (this run)':<28}{'~2.6s (65,951 rows)':<20}{f'{train_time:.1f}s ({TRAIN_SAMPLE_SIZE} rows)':<20}")
    print(f"{'Parameters':<28}{'5,000 TF-IDF features':<20}{f'{n_params:,} ({n_trainable:,} trainable)':<20}")


if __name__ == "__main__":
    main()
