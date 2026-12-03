"""Four-class probability validation and validation-only weight selection."""

import numpy as np

from emotion2vec_baseline.classifier import LABEL_NAMES, compute_metrics


def validate_probabilities(values):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != len(LABEL_NAMES):
        raise ValueError("Expected probability matrix [N, 4] in project label order.")
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Probabilities must be nonempty and finite.")
    if (values < 0).any() or (values > 1).any():
        raise ValueError("Probabilities must be between zero and one.")
    if not np.allclose(values.sum(axis=1), 1, atol=1e-6, rtol=0):
        raise ValueError("Each probability row must sum to one.")
    return values / values.sum(axis=1, keepdims=True)


def blend(hybrid, emotion2vec, alpha):
    if not np.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("alpha must be between zero and one.")
    hybrid, emotion2vec = validate_probabilities(hybrid), validate_probabilities(emotion2vec)
    if hybrid.shape != emotion2vec.shape:
        raise ValueError("Both models must predict exactly the same samples.")
    return alpha * hybrid + (1 - alpha) * emotion2vec


def select_alpha(labels, hybrid, emotion2vec):
    """Fixed 11-point grid; ties prefer Macro-F1, then larger Hybrid weight."""
    history = []
    for index in range(11):
        alpha = index / 10
        predictions = blend(hybrid, emotion2vec, alpha).argmax(axis=1)
        history.append({"alpha_hybrid": alpha, **compute_metrics(labels, predictions)})
    selected = max(history, key=lambda row: (
        row["accuracy"], row["macro_f1"], row["alpha_hybrid"],
    ))
    return selected, history
