"""Training pipeline for upgraded Hybrid SSL SER (WavLM + Acoustic BiLSTM-MLP)."""

import argparse
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, recall_score
from torch.utils.data import DataLoader, Dataset

from src.config import (
    CHECKPOINTS_DIR,
    DROPOUT,
    METADATA_PATH,
    NUM_CLASSES,
    PROJECT_ROOT,
    RESULTS_DIR,
    SEED,
)
from src.features.normalization import GlobalScaler, TemporalScaler
from src.models.hybrid_ssl_model import HybridSSLSER
from train import plot_training_curves


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def apply_ssl_time_mask(ssl_feat: np.ndarray, max_mask: int = 20, num_masks: int = 2) -> np.ndarray:
    """Apply SpecAugment-style time masking and light Gaussian noise to SSL frames."""
    out = ssl_feat.copy()
    t_len = out.shape[1]
    for _ in range(num_masks):
        w = int(np.random.randint(0, min(max_mask, max(1, t_len // 5)) + 1))
        if w > 0 and t_len > w:
            t0 = int(np.random.randint(0, t_len - w + 1))
            out[:, t0 : t0 + w, :] = 0.0
    out += np.random.normal(0.0, 0.02, size=out.shape).astype(np.float32)
    return out


class SSLSpeechEmotionDataset(Dataset):
    """Loads cached acoustic features from RAM and memory-mapped/SSD float16 WavLM .npy features."""

    def __init__(
        self,
        metadata: pd.DataFrame,
        temporal_scaler: TemporalScaler,
        global_scaler: GlobalScaler,
        augment: bool = False,
    ):
        self.df = metadata.reset_index(drop=True)
        self.augment = augment

        # Preload lightweight temporal & global features into RAM (~180 MB total)
        self.acoustic_cache: List[Dict] = []
        for _, row in self.df.iterrows():
            npz = np.load(str(PROJECT_ROOT / row["feature_path"]))
            temp = temporal_scaler.transform(npz["temporal"].astype(np.float32))
            glob = global_scaler.transform(npz["global_feat"].astype(np.float32))
            self.acoustic_cache.append(
                {
                    "temporal": temp,
                    "global_feat": glob,
                    "temp_length": int(temp.shape[0]),
                    "label": int(npz["label"]),
                    "ssl_path": str(PROJECT_ROOT / row["ssl_feature_path"]),
                }
            )

    def __len__(self) -> int:
        return len(self.acoustic_cache)

    def __getitem__(self, idx: int) -> Dict:
        item = self.acoustic_cache[idx]
        ssl_feat = np.load(item["ssl_path"]).astype(np.float32)  # (L, T_ssl, 768)
        if self.augment:
            ssl_feat = apply_ssl_time_mask(ssl_feat)

        return {
            "ssl_feat": torch.from_numpy(ssl_feat),
            "ssl_length": int(ssl_feat.shape[1]),
            "temporal": torch.from_numpy(item["temporal"]),
            "temp_length": item["temp_length"],
            "global_feat": torch.from_numpy(item["global_feat"]),
            "label": item["label"],
        }


def ssl_collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    bs = len(batch)
    ssl_lens = torch.tensor([b["ssl_length"] for b in batch], dtype=torch.long)
    temp_lens = torch.tensor([b["temp_length"] for b in batch], dtype=torch.long)
    max_ssl = int(ssl_lens.max().item())
    max_temp = int(temp_lens.max().item())

    n_layers = batch[0]["ssl_feat"].shape[0]
    ssl_dim = batch[0]["ssl_feat"].shape[2]
    temp_dim = batch[0]["temporal"].shape[1]

    ssl_pad = torch.zeros((bs, n_layers, max_ssl, ssl_dim), dtype=torch.float32)
    ssl_mask = torch.zeros((bs, max_ssl), dtype=torch.bool)
    temp_pad = torch.zeros((bs, max_temp, temp_dim), dtype=torch.float32)
    temp_mask = torch.zeros((bs, max_temp), dtype=torch.bool)

    globals_t = torch.stack([b["global_feat"] for b in batch], dim=0)
    labels = torch.tensor([b["label"] for b in batch], dtype=torch.long)

    for i, b in enumerate(batch):
        ts = b["ssl_length"]
        tt = b["temp_length"]
        ssl_pad[i, :, :ts, :] = b["ssl_feat"]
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
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer] = None,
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

            logits = model(
                ssl_feat, ssl_lengths, ssl_mask, temporal, global_feat, temp_lengths, temp_mask
            )
            loss = criterion(logits, labels)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss encountered during SSL training!")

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


def train_ssl_variant(
    variant: str,
    train_ds: SSLSpeechEmotionDataset,
    val_ds: SSLSpeechEmotionDataset,
    epochs: int = 40,
    batch_size: int = 32,
    lr: float = 5e-4,
    patience: int = 10,
    seed: int = SEED,
) -> Tuple[Path, float]:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n=== Training '{variant}' on {device} (epochs={epochs}, bs={batch_size}, lr={lr}) ===")

    train_ds.augment = True
    use_pin = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=ssl_collate_fn,
        num_workers=2,
        persistent_workers=True,
        pin_memory=use_pin,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=ssl_collate_fn,
        num_workers=2,
        persistent_workers=True,
        pin_memory=use_pin,
    )

    model = HybridSSLSER(variant=variant, num_classes=NUM_CLASSES, dropout=DROPOUT).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {n_params:,}")

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    best_f1 = -1.0
    no_improve = 0
    history = []
    ckpt_path = CHECKPOINTS_DIR / f"best_{variant}.pth"

    for epoch in range(1, epochs + 1):
        tr = run_epoch(model, train_loader, criterion, device, optimizer=optimizer)
        va = run_epoch(model, val_loader, criterion, device, optimizer=None)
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
                    "variant": variant,
                    "model_state_dict": model.state_dict(),
                    "val_metrics": va,
                },
                str(ckpt_path),
            )
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping triggered at epoch {epoch} (best Val Macro-F1={best_f1:.4f}).")
                break

    hist_df = pd.DataFrame(history)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    hist_df.to_csv(RESULTS_DIR / f"history_{variant}.csv", index=False)
    plot_training_curves(hist_df, prefix=f"{variant}_")
    print(f"Finished '{variant}'. Best Val Macro-F1 = {best_f1:.4f} -> {ckpt_path}")
    return ckpt_path, best_f1


def main() -> None:
    parser = argparse.ArgumentParser(description="Train upgraded Hybrid SSL SER models")
    parser.add_argument("--variant", type=str, default="all", choices=["ssl_only", "hybrid_ssl", "all"])
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-4)
    args = parser.parse_args()

    df = pd.read_csv(METADATA_PATH)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)

    temp_scaler = TemporalScaler.load(CHECKPOINTS_DIR / "temporal_scaler.pkl")
    glob_scaler = GlobalScaler.load(CHECKPOINTS_DIR / "global_scaler.pkl")

    print("Caching train & val acoustic features into RAM...")
    train_ds = SSLSpeechEmotionDataset(train_df, temp_scaler, glob_scaler, augment=True)
    val_ds = SSLSpeechEmotionDataset(val_df, temp_scaler, glob_scaler, augment=False)

    variants = ["ssl_only", "hybrid_ssl"] if args.variant == "all" else [args.variant]
    for v in variants:
        train_ssl_variant(v, train_ds, val_ds, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)


if __name__ == "__main__":
    main()
