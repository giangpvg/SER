"""Train-only feature scaling, four-class probabilities, and consistent metrics."""

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from emotion2vec_baseline.data import LABEL_MAP

LABELS = list(range(len(LABEL_MAP)))
LABEL_NAMES = list(LABEL_MAP)


def compute_metrics(labels, predictions):
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision_macro": float(
            precision_score(
                labels, predictions, labels=LABELS, average="macro", zero_division=0
            )
        ),
        "recall_macro": float(
            recall_score(
                labels, predictions, labels=LABELS, average="macro", zero_division=0
            )
        ),
        "macro_f1": float(
            f1_score(
                labels, predictions, labels=LABELS, average="macro", zero_division=0
            )
        ),
        "uar": float(
            recall_score(
                labels, predictions, labels=LABELS, average="macro", zero_division=0
            )
        ),
        "n_samples": len(labels),
    }


def load_classifier(path):
    bundle = joblib.load(path)
    if bundle.get("format_version") != 1 or bundle.get("label_map") != LABEL_MAP:
        raise ValueError("Incompatible baseline checkpoint or label mapping.")
    if not np.array_equal(bundle["classifier"].classes_, LABELS):
        raise ValueError(
            "Classifier must support all four labels in the project order."
        )
    return bundle


def predict_probabilities(bundle, embeddings):
    if embeddings.ndim != 2 or embeddings.shape[1] != bundle["embedding_dim"]:
        raise ValueError("Embedding dimension does not match the trained classifier.")
    if not np.isfinite(embeddings).all():
        raise ValueError("Embedding values must be finite.")
    return bundle["classifier"].predict_proba(embeddings)
