"""Unified training pipeline: Frame-level Emotion2Vec, W2V2-vi, Regularized WavLM + Cross-Branch Meta-Fusion."""

import argparse
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, recall_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from src.config import CHECKPOINTS_DIR, METADATA_PATH, NUM_CLASSES, PROJECT_ROOT, RESULTS_DIR, SEED
from src.features.normalization import GlobalScaler, TemporalScaler
from src.models.unified_ser import RegularizedHybridSSL
from train import plot_training_curves


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def apply_frame_aug(feat: np.ndarray, max_mask: int = 18, num_masks: int = 2) -> np.ndarray:
    """Apply SpecAugment-style time masking + Gaussian jitter on (T, D) or (L, T, D)."""
    out = feat.copy()
    is_multi = out.ndim == 3
    t_len = out.shape[1] if is_multi else out.shape[0]
    for _ in range(num_masks):
        w = int(np.random.randint(0, min(max_mask, max(1, t_len // 5)) + 1))
        if w > 0 and t_len > w:
            t0 = int(np.random.randint(0, t_len - w + 1))
            if is_multi:
                out[:, t0 : t0 + w, :] = 0.0
            else:
                out[t0 : t0 + w, :] = 0.0
    out += np.random.normal(0.0, 0.02, size=out.shape).astype(np.float32)
    return out


BACKBONE_SPECS = {
    "e2v_acoustic": {"col": "e2v_feature_path", "in_dim": 1024, "num_layers": 1},
    "w2v2_vi_acoustic": {"col": "w2v2_vi_feature_path", "in_dim": 768, "num_layers": 3},
    "wavlm_reg_acoustic": {"col": "ssl_feature_path", "in_dim": 768, "num_layers": 5},
}


class UnifiedFrameDataset(Dataset):
    """Loads RAM-cached acoustic features + float16 frame features for E2V / W2V2-vi / WavLM."""

    def __init__(
        self,
        metadata: pd.DataFrame,
        feat_col: str,
        temporal_scaler: TemporalScaler,
        global_scaler: GlobalScaler,
        augment: bool = False,
    ):
        self.df = metadata.reset_index(drop=True)
        self.augment = augment
        self.cache: List[Dict] = []

        for _, row in self.df.iterrows():
            npz = np.load(str(PROJECT_ROOT / row["feature_path"]))
            temp = temporal_scaler.transform(npz["temporal"].astype(np.float32))
            glob = global_scaler.transform(npz["global_feat"].astype(np.float32))
            self.cache.append(
                {
                    "temporal": temp,
                    "global_feat": glob,
                    "temp_length": int(temp.shape[0]),
                    "label": int(npz["label"]),
                    "ssl_path": str(PROJECT_ROOT / row[feat_col]),
                    "augmented": bool(row["augmented"]) if str(row["augmented"]).lower() not in ("false", "0") else False,
                }
            )

    def __len__(self) -> int:
        return len(self.cache)

    def __getitem__(self, idx: int) -> Dict:
        item = self.cache[idx]
        feat = np.load(item["ssl_path"]).astype(np.float32)
        if self.augment:
            feat = apply_frame_aug(feat)

        t_len = feat.shape[1] if feat.ndim == 3 else feat.shape[0]
        return {
            "ssl_feat": torch.from_numpy(feat),
            "ssl_length": int(t_len),
            "temporal": torch.from_numpy(item["temporal"]),
            "temp_length": item["temp_length"],
            "global_feat": torch.from_numpy(item["global_feat"]),
            "label": item["label"],
        }


def unified_collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    bs = len(batch)
    ssl_lens = torch.tensor([b["ssl_length"] for b in batch], dtype=torch.long)
    temp_lens = torch.tensor([b["temp_length"] for b in batch], dtype=torch.long)
    max_ssl = int(ssl_lens.max().item())
    max_temp = int(temp_lens.max().item())

    sample_ssl = batch[0]["ssl_feat"]
    is_multi = sample_ssl.ndim == 3
    if is_multi:
        n_layers, _, ssl_dim = sample_ssl.shape
        ssl_pad = torch.zeros((bs, n_layers, max_ssl, ssl_dim), dtype=torch.float32)
    else:
        _, ssl_dim = sample_ssl.shape
        ssl_pad = torch.zeros((bs, max_ssl, ssl_dim), dtype=torch.float32)

    ssl_mask = torch.zeros((bs, max_ssl), dtype=torch.bool)
    temp_dim = batch[0]["temporal"].shape[1]
    temp_pad = torch.zeros((bs, max_temp, temp_dim), dtype=torch.float32)
    temp_mask = torch.zeros((bs, max_temp), dtype=torch.bool)

    globals_t = torch.stack([b["global_feat"] for b in batch], dim=0)
    labels = torch.tensor([b["label"] for b in batch], dtype=torch.long)

    for i, b in enumerate(batch):
        ts = b["ssl_length"]
        tt = b["temp_length"]
        if is_multi:
            ssl_pad[i, :, :ts, :] = b["ssl_feat"]
        else:
            ssl_pad[i, :ts, :] = b["ssl_feat"]
        ssl_mask[i, :ts] = True
        temp_pad[i, :tt, :] = b["temporal"]
        temp_mask[i, :tt] = True

    return {
        "ssl_feat": ssl_pad,
        "ssl_lengths": ssl_lens,
        "ssl_mask": ssl_mask,
        "temporal": temp_pad,
        "temp_lengths": temp_lens,
        "temp_mask": temp_mask,
        "global_feat": globals_t,
        "label": labels,
    }


def run_epoch(
    model: RegularizedHybridSSL,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer] = None,
    mixup_alpha: float = 0.3,
) -> Dict[str, float]:
    is_train = optimizer is not None
    model.train() if is_train else model.eval()
    total_loss = 0.0
    all_preds, all_labels = [], []

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for batch in loader:
            ssl_feat = batch["ssl_feat"].to(device)
            ssl_lengths = batch["ssl_lengths"].to(device)
            ssl_mask = batch["ssl_mask"].to(device)
            temporal = batch["temporal"].to(device)
            temp_lengths = batch["temp_lengths"].to(device)
            temp_mask = batch["temp_mask"].to(device)
            global_feat = batch["global_feat"].to(device)
            labels = batch["label"].to(device)

            if is_train:
                optimizer.zero_grad()

            logits, mix_info = model(
                ssl_feat,
                ssl_lengths,
                ssl_mask,
                temporal,
                global_feat,
                temp_lengths,
                temp_mask,
                labels=labels if is_train else None,
                mixup_alpha=mixup_alpha if is_train else 0.0,
            )

            if mix_info is not None:
                y_a, y_b, lam = mix_info
                loss = lam * criterion(logits, y_a) + (1.0 - lam) * criterion(logits, y_b)
            else:
                loss = criterion(logits, labels)

            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss detected!")

            if is_train:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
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


def train_one_backbone(
    name: str,
    df: pd.DataFrame,
    temp_scaler: TemporalScaler,
    glob_scaler: GlobalScaler,
    epochs: int = 25,
    batch_size: int = 32,
    lr: float = 4e-4,
    patience: int = 8,
    seed: int = SEED,
) -> Path:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec = BACKBONE_SPECS[name]
    print(f"\n=== Training Unified Backbone '{name}' (seed={seed}) on {device} ===")

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)

    train_ds = UnifiedFrameDataset(train_df, spec["col"], temp_scaler, glob_scaler, augment=True)
    val_ds = UnifiedFrameDataset(val_df, spec["col"], temp_scaler, glob_scaler, augment=False)

    # Give original clips higher sampling priority (1.0 vs 0.6) to prevent memorizing augmented duplicates
    weights = [0.6 if bool(r["augmented"]) else 1.0 for _, r in train_df.iterrows()]
    sampler = WeightedRandomSampler(weights, num_samples=len(train_ds), replacement=True)

    use_pin = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=sampler,
        collate_fn=unified_collate_fn,
        num_workers=2,
        persistent_workers=True,
        pin_memory=use_pin,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=unified_collate_fn,
        num_workers=2,
        persistent_workers=True,
        pin_memory=use_pin,
    )

    model = RegularizedHybridSSL(
        ssl_in_dim=spec["in_dim"],
        num_ssl_layers=spec["num_layers"],
        num_classes=NUM_CLASSES,
        dropout=0.35,
    ).to(device)
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    criterion = nn.CrossEntropyLoss(label_smoothing=0.08)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.03)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    best_f1 = -1.0
    no_improve = 0
    history = []
    ckpt_path = CHECKPOINTS_DIR / f"best_{name}.pth"

    for epoch in range(1, epochs + 1):
        tr = run_epoch(model, train_loader, criterion, device, optimizer=optimizer, mixup_alpha=0.3)
        va = run_epoch(model, val_loader, criterion, device, optimizer=None, mixup_alpha=0.0)
        scheduler.step()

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
            torch.save(
                {
                    "epoch": epoch,
                    "backbone_name": name,
                    "spec": spec,
                    "model_state_dict": model.state_dict(),
                    "val_metrics": va,
                },
                str(ckpt_path),
            )
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping at epoch {epoch} (best Val Macro-F1={best_f1:.4f}).")
                break

    hist_df = pd.DataFrame(history)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    hist_df.to_csv(RESULTS_DIR / f"history_{name}.csv", index=False)
    plot_training_curves(hist_df, prefix=f"{name}_")
    print(f"Finished '{name}'. Best Val Macro-F1 = {best_f1:.4f} -> {ckpt_path}")
    return ckpt_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train unified Emotion2Vec, W2V2-vi, and regularized WavLM models")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["e2v_acoustic", "w2v2_vi_acoustic", "wavlm_reg_acoustic"],
        choices=list(BACKBONE_SPECS.keys()),
    )
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    df = pd.read_csv(METADATA_PATH)
    temp_scaler = TemporalScaler.load(CHECKPOINTS_DIR / "temporal_scaler.pkl")
    glob_scaler = GlobalScaler.load(CHECKPOINTS_DIR / "global_scaler.pkl")

    for m_name in args.models:
        train_one_backbone(
            m_name,
            df,
            temp_scaler,
            glob_scaler,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
