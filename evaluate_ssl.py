"""Evaluate upgraded WavLM-based SSL models (ssl_only and hybrid_ssl) on clean Test set."""

import argparse
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader

from src.config import CHECKPOINTS_DIR, DROPOUT, ID_TO_LABEL, METADATA_PATH, NUM_CLASSES, RESULTS_DIR
from src.features.normalization import GlobalScaler, TemporalScaler
from src.models.hybrid_ssl_model import HybridSSLSER
from train_ssl import SSLSpeechEmotionDataset, ssl_collate_fn


@torch.no_grad()
def evaluate_one(ckpt_path: Path, df: pd.DataFrame, temp_scaler: TemporalScaler, glob_scaler: GlobalScaler) -> Dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(str(ckpt_path), map_location=device)
    variant = ckpt["variant"]

    model = HybridSSLSER(variant=variant, num_classes=NUM_CLASSES, dropout=DROPOUT).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    test_orig = df[df["split"] == "test"].reset_index(drop=True)
    ds = SSLSpeechEmotionDataset(test_orig, temp_scaler, glob_scaler, augment=False)
    loader = DataLoader(ds, batch_size=32, shuffle=False, collate_fn=ssl_collate_fn, num_workers=0)

    all_labels, all_preds = [], []
    for batch in loader:
        logits = model(
            batch["ssl_feat"].to(device),
            batch["ssl_lengths"].to(device),
            batch["ssl_mask"].to(device),
            batch["temporal"].to(device),
            batch["global_feat"].to(device),
            batch["temp_lengths"].to(device),
            batch["temp_mask"].to(device),
        )
        preds = torch.argmax(logits, dim=1)
        all_labels.extend(batch["label"].numpy().tolist())
        all_preds.extend(preds.cpu().numpy().tolist())

    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    metrics = {
        "model_type": variant,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "uar": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "n_samples": int(len(y_true)),
    }

    print(f"\n=== Evaluation [{variant}] on Test (Original, N={len(test_orig)}) ===")
    print(
        f"Accuracy={metrics['accuracy']:.4f} | Precision={metrics['precision_macro']:.4f} | "
        f"Recall(UAR)={metrics['uar']:.4f} | Macro-F1={metrics['macro_f1']:.4f}"
    )
    target_names = [ID_TO_LABEL[i] for i in range(NUM_CLASSES)]
    print(classification_report(y_true, y_pred, target_names=target_names, digits=4, zero_division=0))

    if variant == "hybrid_ssl":
        cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
        fig, ax = plt.subplots(figsize=(6.5, 5.5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=target_names, yticklabels=target_names, ax=ax)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title("Confusion Matrix - Hybrid SSL (WavLM + Acoustic)")
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / "confusion_matrix_ssl.png", dpi=150)
        plt.close(fig)

        # Subgroup breakdown
        sub_rows: List[Dict] = []
        test_orig = test_orig.copy()
        test_orig["y_true"] = y_true
        test_orig["y_pred"] = y_pred
        for col in ["gender", "region"]:
            for val, grp in test_orig.groupby(col):
                yt, yp = grp["y_true"].values, grp["y_pred"].values
                sub_rows.append(
                    {
                        "group_type": col,
                        "group_value": val,
                        "n_samples": len(yt),
                        "accuracy": float(accuracy_score(yt, yp)),
                        "macro_f1": float(f1_score(yt, yp, average="macro", zero_division=0)),
                        "uar": float(recall_score(yt, yp, average="macro", zero_division=0)),
                    }
                )
        pd.DataFrame(sub_rows).to_csv(RESULTS_DIR / "subgroup_metrics_ssl.csv", index=False)

    return metrics


def main() -> None:
    df = pd.read_csv(METADATA_PATH)
    temp_scaler = TemporalScaler.load(CHECKPOINTS_DIR / "temporal_scaler.pkl")
    glob_scaler = GlobalScaler.load(CHECKPOINTS_DIR / "global_scaler.pkl")

    rows = []
    for variant in ["ssl_only", "hybrid_ssl"]:
        p = CHECKPOINTS_DIR / f"best_{variant}.pth"
        if p.exists():
            rows.append(evaluate_one(p, df, temp_scaler, glob_scaler))

    if rows:
        out_df = pd.DataFrame(rows)
        out_df.to_csv(RESULTS_DIR / "ssl_comparison_metrics.csv", index=False)
        print("\n=== SSL Upgrade Summary ===")
        print(out_df[["model_type", "accuracy", "precision_macro", "recall_macro", "macro_f1"]].to_string(index=False))


if __name__ == "__main__":
    main()
