"""Compare the locked Transformer, MLP concat and preceding 50/50 fusion."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import torch

from emotion2vec_baseline.classifier import compute_metrics
from emotion2vec_experiments.common import write_json
from hybrid_emotion2vec_fusion.fusion import blend
from hybrid_emotion2vec_fusion.hybrid import HybridPredictor
from hybrid_emotion2vec_fusion.run import file_digest


def compare(run_dir, concat_run, fusion_run):
    if not json.loads((run_dir / "selection_locked.json").read_text())["selected_before_test"]:
        raise ValueError("Expected a locked validation selection.")
    # Test must have been evaluated already; comparison does not select or modify a model.
    pd.read_csv(run_dir / "test/metrics.csv")
    model_dir = fusion_run / "model"
    config = json.loads((model_dir / "fusion.json").read_text())
    transformer_config = json.loads((run_dir / "model/transformer.json").read_text())
    if config["sklearn"] != sklearn.__version__ or config["encoder_config"] != transformer_config["encoder_config"]:
        raise ValueError("Baseline and Transformer configuration/version mismatch.")
    for name in ("hybrid.pth", "mel_scaler.pkl", "temporal_scaler.pkl", "global_scaler.pkl"):
        if file_digest(model_dir / name) != file_digest(run_dir / "model" / name):
            raise ValueError("Baseline Hybrid backbone/scalers differ.")
    hybrid = HybridPredictor(model_dir / "hybrid.pth", model_dir)
    emotion = joblib.load(model_dir / config["emotion2vec"])
    rows = []
    for split in ("val", "test"):
        current = pd.read_csv(run_dir / split / "predictions.csv")
        old = pd.read_csv(concat_run / split / "predictions.csv")
        with np.load(concat_run / "features" / f"{split}.npz", allow_pickle=False) as saved:
            hybrid_x, emotion_x, labels = saved["hybrid"], saved["emotion"], saved["labels"]
            if (not np.array_equal(saved["sample_ids"], current["sample_id"].to_numpy(dtype=str))
                    or not np.array_equal(current["sample_id"], old["sample_id"])
                    or not np.array_equal(labels, current["label"])
                    or not np.array_equal(labels, old["label"])):
                raise ValueError("Comparison sample alignment mismatch.")
        with torch.inference_mode():
            hybrid_prob = hybrid.model.classifier(torch.from_numpy(hybrid_x)).softmax(dim=1).numpy()
        fusion = blend(hybrid_prob, emotion["classifier"].predict_proba(emotion_x), config["alpha_hybrid"])
        predictions = {"soft_fusion": fusion.argmax(axis=1), "concat_mlp": old["predicted_label"].to_numpy(),
                       "branch_transformer": current["predicted_label"].to_numpy()}
        for name, predicted in predictions.items():
            rows.append({"split": split, "model": name, **compute_metrics(labels, predicted)})
        if split == "test":
            baseline, proposed = predictions["soft_fusion"] == labels, predictions["branch_transformer"] == labels
            write_json(run_dir / "paired_counts.json", {
                "baseline": "soft_fusion_batch1", "baseline_correct": int(baseline.sum()),
                "transformer_correct": int(proposed.sum()), "fixed_errors": int((~baseline & proposed).sum()),
                "new_errors": int((baseline & ~proposed).sum()),
                "net_gain": int(proposed.sum() - baseline.sum()), "n_test": len(labels),
                "baseline_alpha_hybrid": config["alpha_hybrid"],
            })
    table = pd.DataFrame(rows)
    table.to_csv(run_dir / "comparison.csv", index=False)
    print(table.to_string(index=False), flush=True)
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("concat_run", type=Path)
    parser.add_argument("fusion_run", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    compare(args.run_dir, args.concat_run, args.fusion_run)


if __name__ == "__main__":
    main()
