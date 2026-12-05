"""Select a regularized linear classifier using validation Macro-F1 only."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from emotion2vec_baseline.classifier import LABELS, compute_metrics
from emotion2vec_baseline.data import (
    DEFAULT_CACHE,
    DEFAULT_RUN,
    LABEL_MAP,
    load_cache,
    load_split,
)


def train_classifier(
    cache_dir, output_dir, c_values=(0.01, 0.1, 1.0, 10.0), max_iter=2000
):
    if not c_values or any(not np.isfinite(value) or value <= 0 for value in c_values):
        raise ValueError("Regularization C values must be positive and finite.")
    frame, config = load_cache(cache_dir)
    train_x, train_y, _ = load_split(cache_dir, frame, "train")
    val_x, val_y, _ = load_split(cache_dir, frame, "val")
    if set(train_y) != set(LABELS) or set(val_y) != set(LABELS):
        raise ValueError("Train and validation must each contain all four classes.")
    best_classifier, best_score, selected_c = None, -1.0, None
    history = []
    for value in sorted(set(c_values)):
        classifier = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=value, max_iter=max_iter, solver="lbfgs"),
        )
        classifier.fit(train_x, train_y)
        metrics = compute_metrics(val_y, classifier.predict(val_x))
        history.append({"C": value, **metrics})
        print(
            f"C={value:g} | Val accuracy={metrics['accuracy']:.4f} Macro-F1={metrics['macro_f1']:.4f}"
        )
        if metrics["macro_f1"] > best_score:
            best_classifier, best_score, selected_c = (
                classifier,
                metrics["macro_f1"],
                value,
            )
    bundle = {
        "format_version": 1,
        "model_type": "emotion2vec_linear",
        "label_map": LABEL_MAP,
        "encoder_config": config,
        "embedding_dim": train_x.shape[1],
        "classifier": best_classifier,
        "selected_C": selected_c,
        "validation_macro_f1": best_score,
        "sklearn_version": sklearn.__version__,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output_dir / "classifier.joblib")
    pd.DataFrame(history).to_csv(output_dir / "validation_search.csv", index=False)
    summary = {
        "selected_C": selected_c,
        "validation_macro_f1": best_score,
        "train_metrics": compute_metrics(train_y, best_classifier.predict(train_x)),
        "encoder_config": config,
        "label_map": LABEL_MAP,
        "embedding_dim": train_x.shape[1],
        "sklearn_version": sklearn.__version__,
    }
    (output_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    return bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument(
        "--c-values", nargs="+", type=float, default=[0.01, 0.1, 1.0, 10.0]
    )
    parser.add_argument("--max-iter", type=int, default=2000)
    args = parser.parse_args()
    if args.max_iter <= 0:
        parser.error("--max-iter must be positive")
    bundle = train_classifier(
        args.cache_dir, args.output_dir, args.c_values, args.max_iter
    )
    print(
        f"Saved classifier.joblib; selected C={bundle['selected_C']:g}. Test was not used."
    )


if __name__ == "__main__":
    main()
