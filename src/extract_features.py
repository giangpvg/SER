"""Parallel feature extraction script (.npz) and train-only scaler fitting."""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import parselmouth
import seaborn as sns
from tqdm import tqdm

from src.config import (
    CHECKPOINTS_DIR,
    FEATURES_DIR,
    FIGURES_DIR,
    GLOBAL_COLS,
    METADATA_PATH,
    PROJECT_ROOT,
    RESULTS_DIR,
    SAMPLE_RATE,
    TEMPORAL_COLS,
)
from src.features.global_features import extract_global_features
from src.features.mel_features import extract_mel, get_frame_times
from src.features.normalization import GlobalScaler, MelScaler, TemporalScaler
from src.features.temporal_features import extract_temporal_features
from src.preprocessing import preprocess_audio


def _process_one(task: Tuple[str, str, int, bool]) -> Tuple[str, str, int, np.ndarray]:
    sample_id, rel_filepath, label, overwrite = task
    out_path = FEATURES_DIR / f"{sample_id}.npz"
    if out_path.exists() and not overwrite:
        data = np.load(str(out_path))
        return sample_id, str(out_path.relative_to(PROJECT_ROOT)).replace("\\", "/"), int(data["mel"].shape[1]), data["global_feat"]

    wav_path = PROJECT_ROOT / rel_filepath
    y, sr = preprocess_audio(wav_path, sr=SAMPLE_RATE, mode="center")

    mel = extract_mel(y, sr=sr)
    n_frames = mel.shape[1]
    t_ref = get_frame_times(n_frames, sr=sr)

    sound = parselmouth.Sound(y.astype(np.float64), sampling_frequency=float(sr))
    temporal = extract_temporal_features(y, sr=sr, t_ref=t_ref, sound=sound)
    global_feat = extract_global_features(y, sr=sr, temporal_features=temporal, sound=sound)

    assert temporal.shape == (n_frames, len(TEMPORAL_COLS)), f"Shape mismatch for {sample_id}: {temporal.shape} vs {n_frames}"
    assert global_feat.shape == (len(GLOBAL_COLS),)

    np.savez_compressed(
        str(out_path),
        mel=mel,
        temporal=temporal,
        global_feat=global_feat,
        label=np.int64(label),
    )
    rel_out = str(out_path.relative_to(PROJECT_ROOT)).replace("\\", "/")
    return sample_id, rel_out, n_frames, global_feat


def fit_and_save_scalers(df: pd.DataFrame) -> None:
    """Fit MelScaler, TemporalScaler, and GlobalScaler strictly on split == 'train'."""
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    feature_paths = [PROJECT_ROOT / p for p in train_df["feature_path"]]

    def mel_gen():
        for p in feature_paths:
            yield np.load(str(p))["mel"]

    def temp_gen():
        for p in feature_paths:
            yield np.load(str(p))["temporal"]

    print("Fitting MelScaler on train set...")
    mel_scaler = MelScaler().fit_from_arrays(mel_gen())
    mel_scaler.save(CHECKPOINTS_DIR / "mel_scaler.pkl")

    print("Fitting TemporalScaler on train set...")
    temporal_scaler = TemporalScaler().fit_from_arrays(temp_gen())
    temporal_scaler.save(CHECKPOINTS_DIR / "temporal_scaler.pkl")

    print("Fitting GlobalScaler on train set...")
    global_mat = np.stack([np.load(str(p))["global_feat"] for p in feature_paths], axis=0)
    global_scaler = GlobalScaler().fit(global_mat)
    global_scaler.save(CHECKPOINTS_DIR / "global_scaler.pkl")
    print(f"Saved scalers to {CHECKPOINTS_DIR}")


def analyze_acoustic_features(df: pd.DataFrame, global_map: dict) -> None:
    """Save acoustic feature summary and boxplots on original files by emotion."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    orig_df = df[~df["augmented"]].copy()
    feat_rows = [global_map[sid] for sid in orig_df["sample_id"]]
    feat_df = pd.DataFrame(feat_rows, columns=GLOBAL_COLS)
    merged = pd.concat([orig_df[["emotion", "gender", "region"]].reset_index(drop=True), feat_df], axis=1)

    summary = merged.groupby("emotion")[GLOBAL_COLS[:8]].agg(["mean", "std"])
    summary.to_csv(RESULTS_DIR / "acoustic_feature_summary.csv")

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    cols_to_plot = [
        ("log_f0_mean", "Log-F0 Mean (valid)", "f0_valid"),
        ("log_rms_std", "Log-RMS Std", None),
        ("hnr_mean", "HNR Mean (dB, valid)", "hnr_valid"),
        ("jitter", "Jitter (local, valid)", "jitter_valid"),
        ("shimmer", "Shimmer (local, valid)", "shimmer_valid"),
        ("pause_ratio", "Pause Ratio", None),
    ]
    for ax, (col, title, flag) in zip(axes.flat, cols_to_plot):
        sub = merged[merged[flag] > 0.5] if flag else merged
        sns.boxplot(data=sub, x="emotion", y=col, ax=ax, showfliers=False)
        ax.set_title(title)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "acoustic_by_emotion.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract Log-Mel, Temporal, and Global features to .npz")
    parser.add_argument("--overwrite", action="store_true", help="Re-extract existing .npz files")
    parser.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 4))
    args = parser.parse_args()

    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(METADATA_PATH)
    df = df[df["is_valid_audio"]].reset_index(drop=True)

    tasks = [
        (row["sample_id"], row["filepath"], int(row["label"]), args.overwrite)
        for _, row in df.iterrows()
    ]

    path_map = {}
    frame_map = {}
    global_map = {}

    if args.workers <= 1:
        for t in tqdm(tasks, desc="Extracting features"):
            sid, rel_out, n_frames, gfeat = _process_one(t)
            path_map[sid] = rel_out
            frame_map[sid] = n_frames
            global_map[sid] = gfeat
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(_process_one, t) for t in tasks]
            for fut in tqdm(as_completed(futures), total=len(futures), desc="Extracting features"):
                sid, rel_out, n_frames, gfeat = fut.result()
                path_map[sid] = rel_out
                frame_map[sid] = n_frames
                global_map[sid] = gfeat

    df["feature_path"] = df["sample_id"].map(path_map)
    df["n_frames"] = df["sample_id"].map(frame_map)
    df.to_csv(METADATA_PATH, index=False, encoding="utf-8")
    print(f"Updated {METADATA_PATH} with feature_path and n_frames.")

    fit_and_save_scalers(df)
    analyze_acoustic_features(df, global_map)
    print("Feature extraction & scaler fitting complete.")


if __name__ == "__main__":
    main()
