"""Evaluate all backbones + Validation-Locked Ensemble & Cross-Branch Meta-Fusion on clean Test."""

import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader

from src.config import CHECKPOINTS_DIR, DROPOUT, ID_TO_LABEL, METADATA_PATH, NUM_CLASSES, RESULTS_DIR, SEED
from src.dataset import SpeechEmotionDataset, collate_fn
from src.features.normalization import GlobalScaler, MelScaler, TemporalScaler
from src.models.hybrid_model import HybridSER
from src.models.hybrid_ssl_model import HybridSSLSER
from src.models.unified_ser import CrossBranchMetaFusion, RegularizedHybridSSL
from train_ssl import SSLSpeechEmotionDataset, ssl_collate_fn
from train_unified import BACKBONE_SPECS, UnifiedFrameDataset, unified_collate_fn


def eval_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "uar": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
    }


@torch.no_grad()
def infer_unified_model(
    ckpt_path: Path,
    df_split: pd.DataFrame,
    temp_scaler: TemporalScaler,
    glob_scaler: GlobalScaler,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    ckpt = torch.load(str(ckpt_path), map_location=device)
    name = ckpt["backbone_name"]
    spec = ckpt["spec"]
    model = RegularizedHybridSSL(
        ssl_in_dim=spec["in_dim"], num_ssl_layers=spec["num_layers"], num_classes=NUM_CLASSES, dropout=0.35
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    ds = UnifiedFrameDataset(df_split, spec["col"], temp_scaler, glob_scaler, augment=False)
    loader = DataLoader(ds, batch_size=32, shuffle=False, collate_fn=unified_collate_fn, num_workers=0)

    embs, probs_list, labels = [], [], []
    for batch in loader:
        fused = model.encode_fused(
            batch["ssl_feat"].to(device),
            batch["ssl_lengths"].to(device),
            batch["ssl_mask"].to(device),
            batch["temporal"].to(device),
            batch["global_feat"].to(device),
            batch["temp_lengths"].to(device),
            batch["temp_mask"].to(device),
        )
        logits = model.classifier(fused)
        probs_list.append(torch.softmax(logits, dim=1).cpu().numpy())
        embs.append(fused.cpu().numpy())
        labels.extend(batch["label"].numpy().tolist())
    return np.concatenate(embs, axis=0), np.concatenate(probs_list, axis=0), np.array(labels)


@torch.no_grad()
def infer_hybrid_ssl(
    ckpt_path: Path,
    df_split: pd.DataFrame,
    temp_scaler: TemporalScaler,
    glob_scaler: GlobalScaler,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    ckpt = torch.load(str(ckpt_path), map_location=device)
    model = HybridSSLSER(variant=ckpt["variant"], num_classes=NUM_CLASSES, dropout=DROPOUT).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    ds = SSLSpeechEmotionDataset(df_split, temp_scaler, glob_scaler, augment=False)
    loader = DataLoader(ds, batch_size=32, shuffle=False, collate_fn=ssl_collate_fn, num_workers=0)

    embs, probs_list, labels = [], [], []
    for batch in loader:
        z1 = model.norm1(
            model.branch1(
                batch["ssl_feat"].to(device),
                batch["ssl_lengths"].to(device),
                batch["ssl_mask"].to(device),
            )
        )
        if model.branch2 is not None:
            z2 = model.norm2(
                model.branch2(
                    batch["temporal"].to(device),
                    batch["global_feat"].to(device),
                    batch["temp_lengths"].to(device),
                    batch["temp_mask"].to(device),
                )
            )
            fused = torch.cat([z1, z2], dim=1)
        else:
            fused = z1
        logits = model.classifier(fused)
        probs_list.append(torch.softmax(logits, dim=1).cpu().numpy())
        embs.append(fused.cpu().numpy())
        labels.extend(batch["label"].numpy().tolist())
    return np.concatenate(embs, axis=0), np.concatenate(probs_list, axis=0), np.array(labels)


@torch.no_grad()
def infer_legacy_hybrid(
    ckpt_path: Path,
    df_split: pd.DataFrame,
    mel_scaler: MelScaler,
    temp_scaler: TemporalScaler,
    glob_scaler: GlobalScaler,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    ckpt = torch.load(str(ckpt_path), map_location=device)
    model = HybridSER(model_type="hybrid_full", num_classes=NUM_CLASSES, dropout=DROPOUT).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    ds = SpeechEmotionDataset(df_split, mel_scaler, temp_scaler, glob_scaler, augment=False, cache_in_memory=False)
    loader = DataLoader(ds, batch_size=32, shuffle=False, collate_fn=collate_fn, num_workers=0)

    embs, probs_list, labels = [], [], []
    for batch in loader:
        mel = batch["mel"].to(device)
        temporal = batch["temporal"].to(device)
        global_feat = batch["global_feat"].to(device)
        lengths = batch["lengths"].to(device)
        mask = batch["mask"].to(device)
        z1 = model.norm1(model.branch1(mel, lengths, mask))
        z2 = model.norm2(model.branch2(temporal, global_feat, lengths, mask))
        fused = torch.cat([z1, z2], dim=1)
        logits = model.classifier(fused)
        probs_list.append(torch.softmax(logits, dim=1).cpu().numpy())
        embs.append(fused.cpu().numpy())
        labels.extend(batch["label"].numpy().tolist())
    return np.concatenate(embs, axis=0), np.concatenate(probs_list, axis=0), np.array(labels)


def train_meta_fusion(
    val_embs: List[np.ndarray],
    val_y: np.ndarray,
    test_embs: List[np.ndarray],
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Train Cross-Branch Transformer + Gated Attention using 5-fold CV on val embeddings (zero test leakage)."""
    from sklearn.model_selection import StratifiedKFold

    n_val = len(val_y)
    n_test = len(test_embs[0])
    oof_probs = np.zeros((n_val, NUM_CLASSES), dtype=np.float32)
    test_probs_folds = np.zeros((n_test, NUM_CLASSES), dtype=np.float32)

    branch_dims = [e.shape[1] for e in val_embs]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    fold_states = []

    for fold, (tr_idx, va_idx) in enumerate(skf.split(np.zeros(n_val), val_y)):
        torch.manual_seed(SEED + fold)
        meta = CrossBranchMetaFusion(branch_dims=branch_dims, d_model=128, num_classes=NUM_CLASSES).to(device)
        opt = torch.optim.AdamW(meta.parameters(), lr=5e-4, weight_decay=0.05)
        crit = nn.CrossEntropyLoss(label_smoothing=0.05)

        tr_tensors = [torch.from_numpy(e[tr_idx]).to(device) for e in val_embs]
        tr_y = torch.from_numpy(val_y[tr_idx]).long().to(device)
        va_tensors = [torch.from_numpy(e[va_idx]).to(device) for e in val_embs]
        te_tensors = [torch.from_numpy(e).to(device) for e in test_embs]

        best_f1 = -1.0
        best_va_p = None
        best_te_p = None
        best_state = None

        for ep in range(40):
            meta.train()
            perm = torch.randperm(len(tr_y), device=device)
            for s in range(0, len(tr_y), 64):
                idx = perm[s : s + 64]
                opt.zero_grad()
                logits = meta([t[idx] for t in tr_tensors])
                loss = crit(logits, tr_y[idx])
                loss.backward()
                opt.step()

            meta.eval()
            with torch.no_grad():
                va_p = torch.softmax(meta(va_tensors), dim=1).cpu().numpy()
                f1 = f1_score(val_y[va_idx], np.argmax(va_p, axis=1), average="macro", zero_division=0)
                if f1 > best_f1:
                    best_f1 = f1
                    best_va_p = va_p
                    best_te_p = torch.softmax(meta(te_tensors), dim=1).cpu().numpy()
                    best_state = {k: v.cpu() for k, v in meta.state_dict().items()}

        oof_probs[va_idx] = best_va_p
        test_probs_folds += best_te_p / 5.0
        fold_states.append(best_state)

    torch.save({"branch_dims": branch_dims, "fold_states": fold_states}, str(CHECKPOINTS_DIR / "meta_fusion_folds.pth"))
    return oof_probs, test_probs_folds


def search_ensemble_weights(val_probs_dict: Dict[str, np.ndarray], val_y: np.ndarray) -> Dict[str, float]:
    """Random Dirichlet search on validation set ONLY to lock optimal probability blend weights."""
    names = list(val_probs_dict.keys())
    mats = [val_probs_dict[k] for k in names]
    rng = np.random.default_rng(SEED)

    best_f1 = -1.0
    best_w = np.ones(len(names)) / len(names)

    # Include uniform + random Dirichlet candidates (5000 trials)
    candidates = [best_w]
    for _ in range(5000):
        candidates.append(rng.dirichlet(np.ones(len(names))))

    for w in candidates:
        blend = sum(wi * m for wi, m in zip(w, mats))
        f1 = f1_score(val_y, np.argmax(blend, axis=1), average="macro", zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_w = w

    return {k: float(w) for k, w in zip(names, best_w)}


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(METADATA_PATH)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    mel_scaler = MelScaler.load(CHECKPOINTS_DIR / "mel_scaler.pkl")
    temp_scaler = TemporalScaler.load(CHECKPOINTS_DIR / "temporal_scaler.pkl")
    glob_scaler = GlobalScaler.load(CHECKPOINTS_DIR / "global_scaler.pkl")

    val_probs: Dict[str, np.ndarray] = {}
    test_probs: Dict[str, np.ndarray] = {}
    val_embs: List[np.ndarray] = []
    test_embs: List[np.ndarray] = []
    rows = []

    val_y = val_df["label"].values.astype(np.int64)
    test_y = test_df["label"].values.astype(np.int64)

    # 1. Unified Frame Models (Emotion2Vec-frame, W2V2-vi, Regularized WavLM)
    for name in BACKBONE_SPECS.keys():
        ckpt = CHECKPOINTS_DIR / f"best_{name}.pth"
        if ckpt.exists():
            ve, vp, _ = infer_unified_model(ckpt, val_df, temp_scaler, glob_scaler, device)
            te, tp, _ = infer_unified_model(ckpt, test_df, temp_scaler, glob_scaler, device)
            val_probs[name] = vp
            test_probs[name] = tp
            val_embs.append(ve)
            test_embs.append(te)
            vm = eval_metrics(val_y, np.argmax(vp, axis=1))
            tm = eval_metrics(test_y, np.argmax(tp, axis=1))
            rows.append({"model": name, "val_acc": vm["accuracy"], "val_f1": vm["macro_f1"], **{f"test_{k}": v for k, v in tm.items()}})

    # 2. Previous hybrid_ssl (WavLM-base-plus + Acoustic)
    ssl_ckpt = CHECKPOINTS_DIR / "best_hybrid_ssl.pth"
    if ssl_ckpt.exists():
        ve, vp, _ = infer_hybrid_ssl(ssl_ckpt, val_df, temp_scaler, glob_scaler, device)
        te, tp, _ = infer_hybrid_ssl(ssl_ckpt, test_df, temp_scaler, glob_scaler, device)
        val_probs["hybrid_ssl"] = vp
        test_probs["hybrid_ssl"] = tp
        vm = eval_metrics(val_y, np.argmax(vp, axis=1))
        tm = eval_metrics(test_y, np.argmax(tp, axis=1))
        rows.append({"model": "hybrid_ssl", "val_acc": vm["accuracy"], "val_f1": vm["macro_f1"], **{f"test_{k}": v for k, v in tm.items()}})

    # 3. Legacy hybrid_full (Log-Mel CNN-BiLSTM-Attn + Acoustic)
    leg_ckpt = CHECKPOINTS_DIR / "best_model.pth"
    if leg_ckpt.exists():
        ve, vp, _ = infer_legacy_hybrid(leg_ckpt, val_df, mel_scaler, temp_scaler, glob_scaler, device)
        te, tp, _ = infer_legacy_hybrid(leg_ckpt, test_df, mel_scaler, temp_scaler, glob_scaler, device)
        val_probs["hybrid_full"] = vp
        test_probs["hybrid_full"] = tp
        val_embs.append(ve)
        test_embs.append(te)
        vm = eval_metrics(val_y, np.argmax(vp, axis=1))
        tm = eval_metrics(test_y, np.argmax(tp, axis=1))
        rows.append({"model": "hybrid_full", "val_acc": vm["accuracy"], "val_f1": vm["macro_f1"], **{f"test_{k}": v for k, v in tm.items()}})

    # 4. Cross-Branch Meta-Fusion (5-fold CV on val embeddings)
    if len(val_embs) >= 2:
        meta_vp, meta_tp = train_meta_fusion(val_embs, val_y, test_embs, device)
        val_probs["meta_transformer_fusion"] = meta_vp
        test_probs["meta_transformer_fusion"] = meta_tp
        vm = eval_metrics(val_y, np.argmax(meta_vp, axis=1))
        tm = eval_metrics(test_y, np.argmax(meta_tp, axis=1))
        rows.append({"model": "meta_transformer_fusion", "val_acc": vm["accuracy"], "val_f1": vm["macro_f1"], **{f"test_{k}": v for k, v in tm.items()}})

    # 5. Validation-Locked Logistic Stacking on concatenated probabilities
    stack_names = list(val_probs.keys())
    X_val_stack = np.concatenate([val_probs[k] for k in stack_names], axis=1)
    X_test_stack = np.concatenate([test_probs[k] for k in stack_names], axis=1)
    lr_meta = LogisticRegression(C=0.5, max_iter=1000, random_state=SEED)
    lr_meta.fit(X_val_stack, val_y)
    stack_vp = lr_meta.predict_proba(X_val_stack)
    stack_tp = lr_meta.predict_proba(X_test_stack)
    vm = eval_metrics(val_y, np.argmax(stack_vp, axis=1))
    tm = eval_metrics(test_y, np.argmax(stack_tp, axis=1))
    rows.append({"model": "stacking_logreg", "val_acc": vm["accuracy"], "val_f1": vm["macro_f1"], **{f"test_{k}": v for k, v in tm.items()}})

    # 6. Validation-Locked Dirichlet Probability Blend
    blend_weights = search_ensemble_weights(val_probs, val_y)
    blend_vp = sum(blend_weights[k] * val_probs[k] for k in blend_weights)
    blend_tp = sum(blend_weights[k] * test_probs[k] for k in blend_weights)
    blend_pred = np.argmax(blend_tp, axis=1)
    vm = eval_metrics(val_y, np.argmax(blend_vp, axis=1))
    tm = eval_metrics(test_y, blend_pred)
    rows.append({"model": "val_locked_ensemble", "val_acc": vm["accuracy"], "val_f1": vm["macro_f1"], **{f"test_{k}": v for k, v in tm.items()}})

    res_df = pd.DataFrame(rows).sort_values("test_macro_f1", ascending=False)
    res_df.to_csv(RESULTS_DIR / "unified_comparison_metrics.csv", index=False)
    (CHECKPOINTS_DIR / "ensemble_config.json").write_text(
        json.dumps({"blend_weights": blend_weights}, indent=2), encoding="utf-8"
    )

    print("\n=== UNIFIED COMPARISON SUMMARY (Clean Test N=1236) ===")
    print(res_df[["model", "val_f1", "test_accuracy", "test_precision_macro", "test_recall_macro", "test_macro_f1"]].to_string(index=False))
    print("\nLocked Ensemble Weights (chosen on Val):", json.dumps(blend_weights, indent=2))

    # Detailed report & confusion matrix for the ensemble
    target_names = [ID_TO_LABEL[i] for i in range(NUM_CLASSES)]
    print("\n=== Classification Report: val_locked_ensemble ===")
    print(classification_report(test_y, blend_pred, target_names=target_names, digits=4, zero_division=0))

    cm = confusion_matrix(test_y, blend_pred, labels=list(range(NUM_CLASSES)))
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=target_names, yticklabels=target_names, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix - Unified Ensemble (WavLM + E2V-frame + W2V2-vi + Acoustic)")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "confusion_matrix_unified.png", dpi=150)
    plt.close(fig)

    test_df = test_df.copy()
    test_df["y_true"] = test_y
    test_df["y_pred"] = blend_pred
    sub_rows = []
    for col in ["gender", "region"]:
        for val, grp in test_df.groupby(col):
            m = eval_metrics(grp["y_true"].values, grp["y_pred"].values)
            sub_rows.append({"group_type": col, "group_value": val, "n_samples": len(grp), **m})
    pd.DataFrame(sub_rows).to_csv(RESULTS_DIR / "subgroup_metrics_unified.csv", index=False)


if __name__ == "__main__":
    main()
