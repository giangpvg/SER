"""Shared cache access, validation selection, and reproducible reports."""

import io
import json
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from emotion2vec_baseline.classifier import LABEL_NAMES, LABELS, compute_metrics
from emotion2vec_baseline.data import (
    embedding_path,
    load_cache,
    metadata_digest,
    read_metadata,
    read_vector,
)


@dataclass
class Candidate:
    name: str
    estimator: object
    train_policy: str = "all"


class EmbeddingCache:
    """Read only requested splits, directly from a folder or the exported ZIP."""

    def __init__(self, path):
        self.path = Path(path)
        self.archive = None

    def __enter__(self):
        if self.path.is_dir():
            self.frame, self.config = load_cache(self.path)
        else:
            self.archive = ZipFile(self.path)
            try:
                self.config = json.loads(
                    self.archive.read("artifacts/embeddings/config.json")
                )
                self.frame = read_metadata(io.BytesIO(
                    self.archive.read("artifacts/embeddings/metadata.csv")
                ))
                if metadata_digest(self.frame) != self.config["metadata_digest"]:
                    raise ValueError("Archived metadata digest mismatch.")
            except BaseException:
                self.archive.close()
                raise
        return self

    def __exit__(self, *args):
        if self.archive is not None:
            self.archive.close()

    def split(self, split):
        selected = self.frame.loc[self.frame["split"] == split].reset_index(drop=True)
        if selected.empty:
            raise ValueError(f"No samples in {split}.")
        vectors = []
        for sample_id in selected["sample_id"]:
            relative = embedding_path(Path("artifacts/embeddings"), sample_id)
            if self.archive is None:
                vector = read_vector(embedding_path(self.path, sample_id), sample_id)
            else:
                with np.load(
                    io.BytesIO(self.archive.read(relative.as_posix())),
                    allow_pickle=False,
                ) as saved:
                    if str(saved["sample_id"].item()) != sample_id:
                        raise ValueError(f"Embedding ID mismatch: {sample_id}")
                    vector = saved["embedding"].astype(np.float32)
                if vector.ndim != 1 or not vector.size or not np.isfinite(vector).all():
                    raise ValueError(f"Invalid embedding: {sample_id}")
            vectors.append(vector)
        return np.stack(vectors), selected["label"].to_numpy(dtype=int), selected


def training_mask(frame, policy):
    if policy == "all":
        return np.ones(len(frame), dtype=bool)
    if policy != "originals":
        raise ValueError(f"Unknown training policy: {policy}")
    if "augmented" not in frame:
        raise ValueError("Original-only experiments require the augmented column.")
    values = frame["augmented"].astype(str).str.lower()
    if not values.isin(("true", "false", "1", "0", "yes", "no")).all():
        raise ValueError("Unrecognized augmented flag.")
    return values.isin(("false", "0", "no")).to_numpy()


def selection_key(metrics):
    """Optimize requested accuracy; break ties by Macro-F1, then earlier candidate."""
    return metrics["accuracy"], metrics["macro_f1"]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def write_evaluation(directory, frame, predictions, probabilities=None):
    """Export the same four-class metrics used by the original baseline."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    labels = frame["label"].to_numpy(dtype=int)
    metrics = compute_metrics(labels, predictions)
    pd.DataFrame([metrics]).to_csv(directory / "metrics.csv", index=False)
    pd.DataFrame(
        confusion_matrix(labels, predictions, labels=LABELS),
        index=LABEL_NAMES, columns=LABEL_NAMES,
    ).to_csv(directory / "confusion_matrix.csv")
    write_json(directory / "classification_report.json", classification_report(
        labels, predictions, labels=LABELS, target_names=LABEL_NAMES,
        output_dict=True, zero_division=0,
    ))
    exported = frame.copy()
    exported["predicted_label"] = predictions
    exported["predicted_emotion"] = [LABEL_NAMES[label] for label in predictions]
    if probabilities is not None:
        for label, name in enumerate(LABEL_NAMES):
            exported[f"prob_{name}"] = probabilities[:, label]
    exported.to_csv(directory / "predictions.csv", index=False)
    groups = []
    for column in ("gender", "region"):
        if column in exported:
            for value, group in exported.groupby(column):
                groups.append({
                    "group_type": column, "group_value": value,
                    **compute_metrics(group["label"].to_numpy(dtype=int),
                                      group["predicted_label"]),
                })
    if groups:
        pd.DataFrame(groups).to_csv(directory / "subgroup_metrics.csv", index=False)
    return metrics
