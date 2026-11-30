"""Module XI: Evaluation, 7-model comparison, Ablation Study, and Vietnamese subgroup analysis."""

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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

from src.config import (
    ABLATION_CONFIGS,
    BATCH_SIZE,
    CHECKPOINTS_DIR,
    DROPOUT,
    GLOBAL_DIM,
    ID_TO_LABEL,
    METADATA_PATH,
    NUM_CLASSES,
    RESULTS_DIR,
    TEMPORAL_DIM,
)
from src.dataset import SpeechEmotionDataset, collate_fn
from src.features.normalization import GlobalScaler, MelScaler, TemporalScaler
from src.models.hybrid_model import MODEL_CONFIGS, HybridSER


@torch.no_grad()
def predict_dataset(
    model: HybridSER,
    ds: SpeechEmotionDataset,
    device: torch.device,
    batch_size: int = BATCH_SIZE,
    temp_idx: Optional[List[int]] = None,
    glob_idx: Optional[List[int]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn, num_workers=0)

    model.eval()
    all_labels, all_preds, all_probs = [], [], []
    for batch in loader:
        temporal = batch["temporal"].to(device)
        global_feat = batch["global_feat"].to(device)
        if temp_idx is not None:
            temporal = temporal[:, :, temp_idx]
        if glob_idx is not None:
            global_feat = global_feat[:, glob_idx]

        logits = model(
            batch["mel"].to(device),
            temporal,
            global_feat,
            batch["lengths"].to(device),
            batch["mask"].to(device),
        )
        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(probs, dim=1)
        all_labels.extend(batch["label"].numpy().tolist())
        all_preds.extend(preds.cpu().numpy().tolist())
        all_probs.append(probs.cpu().numpy())

    probs_arr = np.concatenate(all_probs, axis=0) if all_probs else np.zeros((0, NUM_CLASSES))
    return np.array(all_labels), np.array(all_preds), probs_arr


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "uar": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "n_samples": int(len(y_true)),
    }


def save_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, out_path: Path, title: str) -> None:
    labels = [ID_TO_LABEL[i] for i in range(NUM_CLASSES)]
    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def evaluate_checkpoint(
    ckpt_path: Path,
    test_ds: Optional[SpeechEmotionDataset] = None,
    test_aug_ds: Optional[SpeechEmotionDataset] = None,
    df: Optional[pd.DataFrame] = None,
    scalers: Optional[Tuple[MelScaler, TemporalScaler, GlobalScaler]] = None,
) -> Dict[str, float]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(str(ckpt_path), map_location=device)
    model_type = ckpt["model_type"]
    ablation_name = ckpt.get("ablation_name", None)
    temp_idx = ckpt.get("temp_idx", None)
    glob_idx = ckpt.get("glob_idx", None)

    temp_dim = len(temp_idx) if temp_idx is not None else TEMPORAL_DIM
    glob_dim = len(glob_idx) if glob_idx is not None else GLOBAL_DIM

    model = HybridSER(
        model_type=model_type,
        num_classes=NUM_CLASSES,
        temporal_dim=temp_dim,
        global_dim=glob_dim,
        dropout=DROPOUT,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    if df is None:
        df = pd.read_csv(METADATA_PATH)
    if scalers is None:
        mel_scaler = MelScaler.load(CHECKPOINTS_DIR / "mel_scaler.pkl")
        temp_scaler = TemporalScaler.load(CHECKPOINTS_DIR / "temporal_scaler.pkl")
        glob_scaler = GlobalScaler.load(CHECKPOINTS_DIR / "global_scaler.pkl")
    else:
        mel_scaler, temp_scaler, glob_scaler = scalers

    test_orig = df[df["split"] == "test"].reset_index(drop=True)
    if test_ds is None:
        test_ds = SpeechEmotionDataset(
            test_orig, mel_scaler, temp_scaler, glob_scaler, augment=False, cache_in_memory=False
        )

    y_true, y_pred, _ = predict_dataset(model, test_ds, device, temp_idx=temp_idx, glob_idx=glob_idx)
    metrics = compute_metrics(y_true, y_pred)
    metrics["model_type"] = model_type
    metrics["ablation"] = ablation_name if ablation_name else "full"

    tag = f"ablation_{ablation_name}" if ablation_name else model_type
    print(f"\n=== Evaluation [{tag}] on Test (Original, N={len(test_orig)}) ===")
    print(
        f"Accuracy={metrics['accuracy']:.4f} | Precision={metrics['precision_macro']:.4f} | "
        f"Recall(UAR)={metrics['uar']:.4f} | Macro-F1={metrics['macro_f1']:.4f}"
    )

    if ablation_name is None and model_type == "hybrid_full":
        target_names = [ID_TO_LABEL[i] for i in range(NUM_CLASSES)]
        print(classification_report(y_true, y_pred, target_names=target_names, digits=4, zero_division=0))

        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        save_confusion_matrix(
            y_true,
            y_pred,
            RESULTS_DIR / "confusion_matrix.png",
            f"Confusion Matrix - {model_type} (Test Original)",
        )

        subgroups: List[Dict] = []
        test_orig = test_orig.copy()
        test_orig["y_true"] = y_true
        test_orig["y_pred"] = y_pred

        for col in ["gender", "region"]:
            for val, grp in test_orig.groupby(col):
                m = compute_metrics(grp["y_true"].values, grp["y_pred"].values)
                m.update({"group_type": col, "group_value": val})
                subgroups.append(m)

        m_orig = dict(metrics)
        m_orig.update({"group_type": "data_type", "group_value": "original"})
        subgroups.append(m_orig)

        test_aug = df[df["split"] == "test_aug"].reset_index(drop=True)
        if len(test_aug) > 0:
            if test_aug_ds is None:
                test_aug_ds = SpeechEmotionDataset(
                    test_aug, mel_scaler, temp_scaler, glob_scaler, augment=False, cache_in_memory=False
                )
            ya_true, ya_pred, _ = predict_dataset(model, test_aug_ds, device)
            m_aug = compute_metrics(ya_true, ya_pred)
            m_aug.update({"group_type": "data_type", "group_value": "augmented", "model_type": model_type})
            subgroups.append(m_aug)

        sub_df = pd.DataFrame(subgroups)
        sub_df.to_csv(RESULTS_DIR / "subgroup_metrics.csv", index=False)

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained SER checkpoints")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to a specific .pth checkpoint")
    parser.add_argument("--compare-all", action="store_true", help="Evaluate all 7 comparison models")
    parser.add_argument("--ablate-all", action="store_true", help="Evaluate Full + Ablation Experiments A-F")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if args.checkpoint:
        m = evaluate_checkpoint(Path(args.checkpoint))
        pd.DataFrame([m]).to_csv(RESULTS_DIR / "metrics.csv", index=False)
        return

    df = pd.read_csv(METADATA_PATH)
    mel_scaler = MelScaler.load(CHECKPOINTS_DIR / "mel_scaler.pkl")
    temp_scaler = TemporalScaler.load(CHECKPOINTS_DIR / "temporal_scaler.pkl")
    glob_scaler = GlobalScaler.load(CHECKPOINTS_DIR / "global_scaler.pkl")
    scalers = (mel_scaler, temp_scaler, glob_scaler)

    if args.compare_all or args.ablate_all:
        print("Caching test dataset in RAM for multi-model evaluation...")
        test_orig = df[df["split"] == "test"].reset_index(drop=True)
        test_ds = SpeechEmotionDataset(
            test_orig, mel_scaler, temp_scaler, glob_scaler, augment=False, cache_in_memory=True
        )
        test_aug = df[df["split"] == "test_aug"].reset_index(drop=True)
        test_aug_ds = SpeechEmotionDataset(
            test_aug, mel_scaler, temp_scaler, glob_scaler, augment=False, cache_in_memory=True
        )

    if args.compare_all:
        rows = []
        for mt in MODEL_CONFIGS.keys():
            p = CHECKPOINTS_DIR / f"best_{mt}.pth"
            if p.exists():
                rows.append(evaluate_checkpoint(p, test_ds, test_aug_ds, df, scalers))
        if rows:
            comp_df = pd.DataFrame(rows)
            comp_df.to_csv(RESULTS_DIR / "comparison_metrics.csv", index=False)
            print("\n=== 7-Model Comparison Summary ===")
            print(comp_df[["model_type", "accuracy", "precision_macro", "recall_macro", "macro_f1"]].to_string(index=False))

    if args.ablate_all:
        rows = []
        full_p = CHECKPOINTS_DIR / "best_hybrid_full.pth"
        if full_p.exists():
            rows.append(evaluate_checkpoint(full_p, test_ds, test_aug_ds, df, scalers))
        for abl in ABLATION_CONFIGS.keys():
            p = CHECKPOINTS_DIR / f"best_ablation_{abl}.pth"
            if p.exists():
                rows.append(evaluate_checkpoint(p, test_ds, test_aug_ds, df, scalers))
        if rows:
            abl_df = pd.DataFrame(rows)
            abl_df.to_csv(RESULTS_DIR / "ablation_metrics.csv", index=False)
            print("\n=== Ablation Study Summary ===")
            print(abl_df[["ablation", "accuracy", "precision_macro", "recall_macro", "macro_f1"]].to_string(index=False))

    if not args.compare_all and not args.ablate_all:
        default_ckpt = CHECKPOINTS_DIR / "best_model.pth"
        if not default_ckpt.exists():
            raise FileNotFoundError(f"Checkpoint not found: {default_ckpt}")
        m = evaluate_checkpoint(default_ckpt)
        pd.DataFrame([m]).to_csv(RESULTS_DIR / "metrics.csv", index=False)


if __name__ == "__main__":
    main()
