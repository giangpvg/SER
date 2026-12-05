"""Evaluate a frozen baseline and export predictions, reports, and subgroup metrics."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from emotion2vec_baseline.classifier import (
    LABEL_NAMES,
    LABELS,
    compute_metrics,
    load_classifier,
    predict_probabilities,
)
from emotion2vec_baseline.data import (
    DEFAULT_CACHE,
    DEFAULT_RUN,
    SPLITS,
    load_cache,
    load_split,
)


def evaluate(cache_dir, checkpoint, output_dir, split="test"):
    frame, config = load_cache(cache_dir)
    bundle = load_classifier(checkpoint)
    if config != bundle["encoder_config"]:
        raise ValueError(
            "Evaluation cache does not match the classifier's extraction configuration."
        )
    embeddings, labels, selected = load_split(cache_dir, frame, split)
    probabilities = predict_probabilities(bundle, embeddings)
    predictions = np.argmax(probabilities, axis=1)
    metrics = {
        **compute_metrics(labels, predictions),
        "model_type": "emotion2vec_linear",
        "split": split,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([metrics]).to_csv(output_dir / "metrics.csv", index=False)
    matrix = confusion_matrix(labels, predictions, labels=LABELS)
    pd.DataFrame(matrix, index=LABEL_NAMES, columns=LABEL_NAMES).to_csv(
        output_dir / "confusion_matrix.csv"
    )
    report = classification_report(
        labels,
        predictions,
        labels=LABELS,
        target_names=LABEL_NAMES,
        output_dict=True,
        zero_division=0,
    )
    (output_dir / "classification_report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    selected["predicted_label"] = predictions
    selected["predicted_emotion"] = [LABEL_NAMES[label] for label in predictions]
    for label, name in enumerate(LABEL_NAMES):
        selected[f"prob_{name}"] = probabilities[:, label]
    selected.to_csv(output_dir / "predictions.csv", index=False)
    groups = []
    for column in ("gender", "region"):
        if column in selected:
            for value, group in selected.groupby(column):
                group_metrics = compute_metrics(
                    group["label"].to_numpy(dtype=int), group["predicted_label"]
                )
                groups.append(
                    {"group_type": column, "group_value": value, **group_metrics}
                )
    if groups:
        pd.DataFrame(groups).to_csv(output_dir / "subgroup_metrics.csv", index=False)
    print(json.dumps(metrics, indent=2))
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument(
        "--checkpoint", type=Path, default=DEFAULT_RUN / "classifier.joblib"
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--split", choices=SPLITS, default="test")
    args = parser.parse_args()
    evaluate(
        args.cache_dir,
        args.checkpoint,
        args.output_dir or args.checkpoint.parent / args.split,
        args.split,
    )


if __name__ == "__main__":
    main()
