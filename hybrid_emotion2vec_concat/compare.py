"""Compare the locked concatenation head with the preceding locked soft fusion."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import torch

from emotion2vec_baseline.classifier import LABEL_NAMES, compute_metrics
from emotion2vec_experiments.common import write_json
from hybrid_emotion2vec_concat.predict import load_head
from hybrid_emotion2vec_concat.model import predict_proba
from hybrid_emotion2vec_fusion.fusion import blend
from hybrid_emotion2vec_fusion.hybrid import HybridPredictor
from hybrid_emotion2vec_fusion.run import file_digest


def compare(run_dir, fusion_run):
    if not (run_dir / "test/metrics.csv").is_file():
        raise ValueError("Finish the validation-locked concat run before comparison.")
    locked = json.loads((run_dir / "selection_locked.json").read_text())
    if not locked["selected_before_test"]:
        raise ValueError("Expected a validation-locked model.")
    old_dir, model_dir = fusion_run / "model", run_dir / "model"
    old_config = json.loads((old_dir / "fusion.json").read_text())
    head, config = load_head(model_dir)
    if (old_config["encoder_config"] != config["encoder_config"]
            or old_config["label_names"] != LABEL_NAMES
            or old_config["sklearn"] != sklearn.__version__):
        raise ValueError("Baseline feature configuration, label order or sklearn version differs.")
    for name in ("hybrid.pth", "mel_scaler.pkl", "temporal_scaler.pkl", "global_scaler.pkl"):
        if file_digest(old_dir / name) != file_digest(model_dir / name):
            raise ValueError(f"Baseline and concat use different {name}.")
    emotion = joblib.load(old_dir / old_config["emotion2vec"])
    if emotion["encoder_config"] != config["encoder_config"]:
        raise ValueError("Baseline Emotion2Vec configuration differs.")
    hybrid = HybridPredictor(model_dir / "hybrid.pth", model_dir)
    rows = []
    for split in ("val", "test"):
        with np.load(run_dir / "features" / f"{split}.npz", allow_pickle=False) as pairs:
            features, labels = (pairs["hybrid"], pairs["emotion"]), pairs["labels"]
        with torch.inference_mode():
            hybrid_prob = hybrid.model.classifier(torch.from_numpy(features[0])).softmax(dim=1).numpy()
        emotion_prob = emotion["classifier"].predict_proba(features[1])
        fusion_prob = blend(hybrid_prob, emotion_prob, old_config["alpha_hybrid"])
        concat_prob = predict_proba(head, features)
        for name, probabilities in (("hybrid", hybrid_prob), ("emotion2vec", emotion_prob),
                                    ("soft_fusion", fusion_prob), ("concat_mlp", concat_prob)):
            rows.append({"split": split, "model": name,
                         **compute_metrics(labels, probabilities.argmax(axis=1))})
        if split == "test":
            baseline_correct = fusion_prob.argmax(axis=1) == labels
            concat_correct = concat_prob.argmax(axis=1) == labels
            write_json(run_dir / "paired_counts.json", {
                "baseline": "soft_fusion_batch1", "baseline_correct": int(baseline_correct.sum()),
                "concat_correct": int(concat_correct.sum()),
                "fixed_errors": int((~baseline_correct & concat_correct).sum()),
                "new_errors": int((baseline_correct & ~concat_correct).sum()),
                "net_gain": int(concat_correct.sum() - baseline_correct.sum()),
                "n_test": len(labels), "baseline_alpha_hybrid": old_config["alpha_hybrid"],
            })
    table = pd.DataFrame(rows)
    table.to_csv(run_dir / "comparison.csv", index=False)
    print(table.to_string(index=False))
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("fusion_run", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    compare(args.run_dir, args.fusion_run)


if __name__ == "__main__":
    main()
