"""Module 1: Dataset scanning, audio validation, leakage-free group splitting, and metadata generation."""

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import soundfile as sf
from sklearn.model_selection import StratifiedShuffleSplit

from src.config import (
    DATA_DIR,
    FIGURES_DIR,
    LABEL_MAP,
    PROJECT_ROOT,
    RAW_TEST_DIR,
    RAW_TRAIN_DIR,
    SEED,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
)

ORIG_PATTERN = re.compile(
    r"^(Female|Male)_(mien_\w+)_(Angry|Happy|Sad|Neutral)_orig_(\d+)\.wav$"
)
AUG_PATTERN = re.compile(
    r"^aug_(Female|Male)_(mien_\w+)_(Angry|Happy|Sad|Neutral)_(.+?)_(\d+)_(\d+)\.wav$"
)


def parse_filename_metadata(file_path: Path, raw_split: str) -> dict:
    """Extract gender, region, emotion, augmentation flag, and normalized source_id from filename."""
    fn = file_path.name
    m_orig = ORIG_PATTERN.match(fn)
    if m_orig:
        gender, region, emotion, utt_id = m_orig.groups()
        augmented = False
        aug_type = "orig"
    else:
        m_aug = AUG_PATTERN.match(fn)
        if not m_aug:
            raise ValueError(f"Unexpected filename format: {file_path}")
        gender, region, emotion, aug_type, utt_id, _ = m_aug.groups()
        augmented = True

    source_id = f"{gender}_{region}_{emotion}_{utt_id}"
    sample_id = f"{source_id}__{aug_type}"
    return {
        "sample_id": sample_id,
        "filename": fn,
        "filepath": str(file_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "raw_folder_split": raw_split,
        "gender": gender,
        "region": region,
        "emotion": emotion,
        "label": LABEL_MAP[emotion],
        "augmented": augmented,
        "aug_type": aug_type,
        "source_id": source_id,
        "utt_id": utt_id,
    }


def get_audio_info(file_path: Path) -> dict:
    """Read WAV header/metadata safely via soundfile (supports PCM and IEEE Float)."""
    try:
        info = sf.info(str(file_path))
        return {
            "sample_rate": int(info.samplerate),
            "channels": int(info.channels),
            "frames": int(info.frames),
            "duration": float(info.duration),
            "subtype": str(info.subtype),
            "is_valid_audio": info.frames > 0 and info.samplerate > 0,
            "error": "",
        }
    except Exception as exc:
        return {
            "sample_rate": 0,
            "channels": 0,
            "frames": 0,
            "duration": 0.0,
            "subtype": "ERROR",
            "is_valid_audio": False,
            "error": str(exc),
        }


def scan_dataset() -> pd.DataFrame:
    """Scan both raw train and test folders and collect per-file metadata."""
    records = []
    for raw_split, folder in [("train", RAW_TRAIN_DIR), ("test", RAW_TEST_DIR)]:
        if not folder.exists():
            continue
        for wav_path in sorted(folder.rglob("*.wav")):
            meta = parse_filename_metadata(wav_path, raw_split)
            audio_info = get_audio_info(wav_path)
            records.append({**meta, **audio_info})

    df = pd.DataFrame(records)
    # Deduplicate sample_id if same aug_type occurred more than once
    if df["sample_id"].duplicated().any():
        dup_idx = df.groupby("sample_id").cumcount()
        df["sample_id"] = np.where(
            dup_idx > 0,
            df["sample_id"] + "_" + dup_idx.astype(str),
            df["sample_id"],
        )
    return df


def split_dataset_by_source(
    df: pd.DataFrame,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    test_ratio: float = TEST_RATIO,
    seed: int = SEED,
) -> pd.DataFrame:
    """Perform leakage-free stratified group split by source_id.

    All augmented variants share the same source_id group as their original clip.
    Validation and primary test splits contain original files only (`val`, `test`);
    augmented clips belonging to val/test groups are labeled `val_aug`/`test_aug`.
    """
    assert abs((train_ratio + val_ratio + test_ratio) - 1.0) < 1e-6

    df = df.copy()
    valid_df = df[df["is_valid_audio"]].copy()

    # Build one representative row per source_id for stratified group splitting
    group_df = (
        valid_df.groupby("source_id", as_index=False)
        .agg({"emotion": "first", "region": "first", "gender": "first"})
    )
    group_df["strat_key"] = (
        group_df["emotion"] + "_" + group_df["region"] + "_" + group_df["gender"]
    )

    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=(val_ratio + test_ratio), random_state=seed)
    train_idx, temp_idx = next(sss1.split(group_df, group_df["strat_key"]))

    train_groups = set(group_df.iloc[train_idx]["source_id"])
    temp_df = group_df.iloc[temp_idx].reset_index(drop=True)

    rel_test = test_ratio / (val_ratio + test_ratio)
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=rel_test, random_state=seed)
    val_idx, test_idx = next(sss2.split(temp_df, temp_df["strat_key"]))

    val_groups = set(temp_df.iloc[val_idx]["source_id"])
    test_groups = set(temp_df.iloc[test_idx]["source_id"])

    def assign_split(row):
        if not row["is_valid_audio"]:
            return "invalid"
        sid = row["source_id"]
        if sid in train_groups:
            return "train"
        if sid in val_groups:
            return "val_aug" if row["augmented"] else "val"
        if sid in test_groups:
            return "test_aug" if row["augmented"] else "test"
        return "unassigned"

    df["split"] = df.apply(assign_split, axis=1)
    return df


def plot_distribution(df: pd.DataFrame, output_dir: Path = FIGURES_DIR) -> None:
    """Save dataset distribution plots (emotion, split, duration)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    order_splits = [s for s in ["train", "val", "test", "test_aug", "val_aug"] if s in df["split"].values]
    sns.countplot(data=df[df["split"].isin(order_splits)], x="split", hue="emotion", order=order_splits, ax=axes[0])
    axes[0].set_title("Split Distribution by Emotion")
    axes[0].tick_params(axis="x", rotation=20)

    sns.countplot(data=df[df["split"].isin(["train", "val", "test"])], x="region", hue="gender", ax=axes[1])
    axes[1].set_title("Region vs Gender (Train/Val/Test)")

    sns.histplot(data=df, x="duration", bins=50, kde=True, ax=axes[2])
    axes[2].axvline(6.0, color="red", linestyle="--", label="MAX_DURATION = 6.0s")
    axes[2].set_title("Audio Duration Distribution")
    axes[2].legend()

    plt.tight_layout()
    plt.savefig(output_dir / "data_distribution.png", dpi=150)
    plt.close(fig)


def create_metadata(output_path: Path = DATA_DIR / "metadata.csv") -> pd.DataFrame:
    """Scan raw data, report raw-folder leakage, create clean splits, and save metadata.csv."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = scan_dataset()

    raw_train_sids = set(df.loc[df["raw_folder_split"] == "train", "source_id"])
    raw_test_sids = set(df.loc[df["raw_folder_split"] == "test", "source_id"])
    raw_overlap = raw_train_sids & raw_test_sids

    print(f"Total WAV files scanned: {len(df)}")
    print(f"Valid audio files: {df['is_valid_audio'].sum()} | Invalid: {(~df['is_valid_audio']).sum()}")
    print(f"Raw folder source_id overlap (leakage fixed by group split): {len(raw_overlap)}")
    print("WAV subtypes:", df["subtype"].value_counts().to_dict())
    print(
        f"Duration (s): min={df['duration'].min():.3f}, "
        f"median={df['duration'].median():.3f}, "
        f"p95={df['duration'].quantile(0.95):.3f}, "
        f"p99={df['duration'].quantile(0.99):.3f}, "
        f"max={df['duration'].max():.3f}"
    )

    df = split_dataset_by_source(df)

    # Assert zero leakage across train / val / test source_ids
    tr_s = set(df.loc[df["split"] == "train", "source_id"])
    va_s = set(df.loc[df["split"].isin(["val", "val_aug"]), "source_id"])
    te_s = set(df.loc[df["split"].isin(["test", "test_aug"]), "source_id"])
    assert len(tr_s & va_s) == 0 and len(tr_s & te_s) == 0 and len(va_s & te_s) == 0, "Data leakage detected!"

    df.to_csv(output_path, index=False, encoding="utf-8")
    plot_distribution(df)

    print("\nClean Group-Split counts:")
    print(df["split"].value_counts())
    print(f"\nSaved metadata to {output_path}")
    return df


if __name__ == "__main__":
    create_metadata()
