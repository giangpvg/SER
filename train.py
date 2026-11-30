"""Module X: Training pipeline for Hybrid SER, 7-model comparison, and Ablation Study."""

import argparse
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, recall_score
from torch.utils.data import DataLoader

from src.config import (
    ABLATION_CONFIGS,
    BATCH_SIZE,
    CHECKPOINTS_DIR,
    DROPOUT,
    EARLY_STOPPING_PATIENCE,
    EPOCHS,
    GLOBAL_DIM,
    GRAD_CLIP,
    LEARNING_RATE,
    METADATA_PATH,
    NUM_CLASSES,
    RESULTS_DIR,
    SEED,
    TEMPORAL_DIM,
    WEIGHT_DECAY,
)
from src.dataset import SpeechEmotionDataset, collate_fn
from src.features.normalization import GlobalScaler, MelScaler, TemporalScaler
from src.models.hybrid_model import MODEL_CONFIGS, HybridSER


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _slice_features(
    temporal: torch.Tensor,
    global_feat: torch.Tensor,
    temp_idx: Optional[List[int]],
    glob_idx: Optional[List[int]],
) -> Tuple[torch.Tensor, torch.Tensor]:
    if temp_idx is not None:
        temporal = temporal[:, :, temp_idx]
    if glob_idx is not None:
        global_feat = global_feat[:, glob_idx]
    return temporal, global_feat


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    temp_idx: Optional[List[int]] = None,
    glob_idx: Optional[List[int]] = None,
) -> Dict[str, float]:
    model.train()
    total_loss = 0.0
    all_preds, all_labels = [], []

    for batch in loader:
        mel = batch["mel"].to(device)
        temporal = batch["temporal"].to(device)
        global_feat = batch["global_feat"].to(device)
        temporal, global_feat = _slice_features(temporal, global_feat, temp_idx, glob_idx)
        lengths = batch["lengths"].to(device)
        mask = batch["mask"].to(device)
        labels = batch["label"].to(device)

        optimizer.zero_grad()
        logits = model(mel, temporal, global_feat, lengths, mask)
        loss = criterion(logits, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()

        total_loss += float(loss.item()) * labels.size(0)
        preds = torch.argmax(logits, dim=1)
        all_preds.extend(preds.cpu().numpy().tolist())
        all_labels.extend(labels.cpu().numpy().tolist())

    n = max(1, len(all_labels))
    return {
        "loss": total_loss / n,
        "acc": float(accuracy_score(all_labels, all_preds)),
        "macro_f1": float(f1_score(all_labels, all_preds, average="macro", zero_division=0)),
        "uar": float(recall_score(all_labels, all_preds, average="macro", zero_division=0)),
    }


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    temp_idx: Optional[List[int]] = None,
    glob_idx: Optional[List[int]] = None,
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    all_preds, all_labels = [], []

    for batch in loader:
        mel = batch["mel"].to(device)
        temporal = batch["temporal"].to(device)
        global_feat = batch["global_feat"].to(device)
        temporal, global_feat = _slice_features(temporal, global_feat, temp_idx, glob_idx)
        lengths = batch["lengths"].to(device)
        mask = batch["mask"].to(device)
        labels = batch["label"].to(device)

        logits = model(mel, temporal, global_feat, lengths, mask)
        loss = criterion(logits, labels)

        total_loss += float(loss.item()) * labels.size(0)
        preds = torch.argmax(logits, dim=1)
        all_preds.extend(preds.cpu().numpy().tolist())
        all_labels.extend(labels.cpu().numpy().tolist())

    n = max(1, len(all_labels))
    return {
        "loss": total_loss / n,
        "acc": float(accuracy_score(all_labels, all_preds)),
        "macro_f1": float(f1_score(all_labels, all_preds, average="macro", zero_division=0)),
        "uar": float(recall_score(all_labels, all_preds, average="macro", zero_division=0)),
    }


def save_checkpoint(
    model: HybridSER,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    val_metrics: Dict[str, float],
    path: Path,
    ablation_name: Optional[str] = None,
    temp_idx: Optional[List[int]] = None,
    glob_idx: Optional[List[int]] = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_type": model.model_type,
            "ablation_name": ablation_name,
            "temp_idx": temp_idx,
            "glob_idx": glob_idx,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_metrics": val_metrics,
        },
        str(path),
    )


def plot_training_curves(history_df: pd.DataFrame, prefix: str = "") -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    specs = [
        ("loss", "Loss Curve", f"{prefix}loss_curve.png"),
        ("acc", "Accuracy Curve", f"{prefix}accuracy_curve.png"),
        ("macro_f1", "Macro-F1 Curve", f"{prefix}f1_curve.png"),
    ]
    for metric, title, fname in specs:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.plot(history_df["epoch"], history_df[f"train_{metric}"], label=f"Train {metric}")
        ax.plot(history_df["epoch"], history_df[f"val_{metric}"], label=f"Val {metric}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(metric)
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / fname, dpi=150)
        plt.close(fig)


def load_cached_datasets(use_specaugment: bool = True) -> Tuple[SpeechEmotionDataset, SpeechEmotionDataset]:
    print("Preloading scaled train & val features into RAM once...")
    df = pd.read_csv(METADATA_PATH)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)

    mel_scaler = MelScaler.load(CHECKPOINTS_DIR / "mel_scaler.pkl")
    temp_scaler = TemporalScaler.load(CHECKPOINTS_DIR / "temporal_scaler.pkl")
    glob_scaler = GlobalScaler.load(CHECKPOINTS_DIR / "global_scaler.pkl")

    train_ds = SpeechEmotionDataset(
        train_df, mel_scaler, temp_scaler, glob_scaler, augment=use_specaugment, cache_in_memory=True
    )
    val_ds = SpeechEmotionDataset(
        val_df, mel_scaler, temp_scaler, glob_scaler, augment=False, cache_in_memory=True
    )
    return train_ds, val_ds


def train_model(
    model_type: str = "hybrid_full",
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    lr: float = LEARNING_RATE,
    weight_decay: float = WEIGHT_DECAY,
    patience: int = EARLY_STOPPING_PATIENCE,
    seed: int = SEED,
    use_specaugment: bool = True,
    ablation_name: Optional[str] = None,
    datasets: Optional[Tuple[SpeechEmotionDataset, SpeechEmotionDataset]] = None,
) -> Tuple[Path, float]:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    temp_idx = None
    glob_idx = None
    temp_dim = TEMPORAL_DIM
    glob_dim = GLOBAL_DIM
    run_tag = model_type

    if ablation_name is not None:
        cfg = ABLATION_CONFIGS[ablation_name]
        temp_idx = cfg["temporal_idx"]
        glob_idx = cfg["global_idx"]
        temp_dim = len(temp_idx)
        glob_dim = len(glob_idx)
        run_tag = f"ablation_{ablation_name}"
        print(f"\n=== Training Ablation '{ablation_name}' ({cfg['desc']}) on {device} ===")
    else:
        print(f"\n=== Training '{model_type}' on {device} (epochs={epochs}, bs={batch_size}, lr={lr}) ===")

    if datasets is None:
        train_ds, val_ds = load_cached_datasets(use_specaugment=use_specaugment)
    else:
        train_ds, val_ds = datasets
        train_ds.augment = use_specaugment

    use_pin = device.type == "cuda"
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn, num_workers=0, pin_memory=use_pin
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn, num_workers=0, pin_memory=use_pin
    )

    model = HybridSER(
        model_type=model_type,
        num_classes=NUM_CLASSES,
        temporal_dim=temp_dim,
        global_dim=glob_dim,
        dropout=DROPOUT,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {n_params:,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=4
    )

    best_f1 = -1.0
    no_improve = 0
    history = []
    ckpt_path = CHECKPOINTS_DIR / f"best_{run_tag}.pth"

    for epoch in range(1, epochs + 1):
        tr = train_one_epoch(model, train_loader, optimizer, criterion, device, temp_idx, glob_idx)
        va = validate(model, val_loader, criterion, device, temp_idx, glob_idx)
        scheduler.step(va["macro_f1"])

        cur_lr = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch:02d}/{epochs:02d} | lr={cur_lr:.2e} | "
            f"Train loss={tr['loss']:.4f} acc={tr['acc']:.4f} f1={tr['macro_f1']:.4f} | "
            f"Val loss={va['loss']:.4f} acc={va['acc']:.4f} f1={va['macro_f1']:.4f}"
        )

        history.append(
            {
                "epoch": epoch,
                "lr": cur_lr,
                "train_loss": tr["loss"],
                "train_acc": tr["acc"],
                "train_macro_f1": tr["macro_f1"],
                "val_loss": va["loss"],
                "val_acc": va["acc"],
                "val_macro_f1": va["macro_f1"],
                "val_uar": va["uar"],
            }
        )

        if va["macro_f1"] > best_f1:
            best_f1 = va["macro_f1"]
            no_improve = 0
            save_checkpoint(model, optimizer, epoch, va, ckpt_path, ablation_name, temp_idx, glob_idx)
            if model_type == "hybrid_full" and ablation_name is None:
                save_checkpoint(
                    model, optimizer, epoch, va, CHECKPOINTS_DIR / "best_model.pth", None, None, None
                )
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping triggered at epoch {epoch} (best Val Macro-F1={best_f1:.4f}).")
                break

    hist_df = pd.DataFrame(history)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    hist_df.to_csv(RESULTS_DIR / f"history_{run_tag}.csv", index=False)
    if model_type == "hybrid_full" and ablation_name is None:
        hist_df.to_csv(RESULTS_DIR / "training_history.csv", index=False)
        plot_training_curves(hist_df, prefix="")
    else:
        plot_training_curves(hist_df, prefix=f"{run_tag}_")

    print(f"Finished '{run_tag}'. Best Val Macro-F1 = {best_f1:.4f} -> {ckpt_path}")
    return ckpt_path, best_f1


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Hybrid SER, comparison models, or ablations")
    parser.add_argument(
        "--model-type",
        type=str,
        default="hybrid_full",
        choices=list(MODEL_CONFIGS.keys()) + ["all", "missing"],
    )
    parser.add_argument(
        "--ablate",
        type=str,
        default="none",
        choices=["none", "all", "missing"] + list(ABLATION_CONFIGS.keys()),
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--no-specaugment", action="store_true")
    args = parser.parse_args()

    use_aug = not args.no_specaugment
    datasets = load_cached_datasets(use_specaugment=use_aug)

    if args.ablate != "none":
        if args.ablate == "all":
            abl_targets = list(ABLATION_CONFIGS.keys())
        elif args.ablate == "missing":
            abl_targets = [
                k for k in ABLATION_CONFIGS.keys() if not (CHECKPOINTS_DIR / f"best_ablation_{k}.pth").exists()
            ]
        else:
            abl_targets = [args.ablate]

        for abl in abl_targets:
            train_model(
                model_type="hybrid_full",
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                seed=args.seed,
                use_specaugment=use_aug,
                ablation_name=abl,
                datasets=datasets,
            )
        return

    if args.model_type == "all":
        targets = list(MODEL_CONFIGS.keys())
    elif args.model_type == "missing":
        targets = [mt for mt in MODEL_CONFIGS.keys() if not (CHECKPOINTS_DIR / f"best_{mt}.pth").exists()]
    else:
        targets = [args.model_type]

    for mt in targets:
        train_model(
            model_type=mt,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
            use_specaugment=use_aug,
            datasets=datasets,
        )


if __name__ == "__main__":
    main()
