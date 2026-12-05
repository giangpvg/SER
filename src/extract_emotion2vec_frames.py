"""Extract frame-level Emotion2Vec-plus-large (T_e2v, 1024) features in float16 .npy."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from emotion2vec_baseline.encoder import Emotion2VecEncoder
from src.config import MAX_DURATION, METADATA_PATH, PROJECT_ROOT, SAMPLE_RATE
from src.preprocessing import preprocess_audio

E2V_DIR = PROJECT_ROOT / "data" / "e2v_features"
LOCAL_E2V_DIR = PROJECT_ROOT / "pretrained" / "emotion2vec_plus_large"


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract frame-level Emotion2Vec embeddings")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    E2V_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(METADATA_PATH)
    df = df[df["is_valid_audio"]].copy()

    model_id = str(LOCAL_E2V_DIR) if LOCAL_E2V_DIR.exists() else "emotion2vec/emotion2vec_plus_large"
    print(f"Loading Emotion2Vec from {model_id} on {args.device}...")
    encoder = Emotion2VecEncoder(model_id=model_id, device=args.device)

    import torch

    todo = []
    for _, row in df.iterrows():
        out_path = E2V_DIR / f"{row['sample_id']}.npy"
        if args.overwrite or not out_path.exists():
            todo.append(row)

    print(f"Total files: {len(df)} | Remaining to extract: {len(todo)}")
    for row in tqdm(todo, desc="Extracting Emotion2Vec frames"):
        y, _ = preprocess_audio(
            PROJECT_ROOT / row["filepath"], sr=SAMPLE_RATE, max_duration=MAX_DURATION, mode="center"
        )
        with torch.inference_mode():
            res = encoder.backend.generate(
                input=y,
                fs=16000,
                granularity="frame",
                extract_embedding=True,
            )
        feats = np.asarray(res[0]["feats"], dtype=np.float32)
        if feats.ndim == 1:
            feats = feats[None, :]
        if not np.isfinite(feats).all():
            raise RuntimeError(f"Non-finite Emotion2Vec features for {row['sample_id']}")
        out_path = E2V_DIR / f"{row['sample_id']}.npy"
        np.save(str(out_path), feats.astype(np.float16))

    e2v_paths = []
    e2v_frames = []
    for _, row in df.iterrows():
        p = E2V_DIR / f"{row['sample_id']}.npy"
        e2v_paths.append(str(p.relative_to(PROJECT_ROOT)).replace("\\", "/"))
        arr = np.load(str(p), mmap_mode="r")
        e2v_frames.append(int(arr.shape[0]))

    df["e2v_feature_path"] = e2v_paths
    df["n_e2v_frames"] = e2v_frames
    df.to_csv(METADATA_PATH, index=False, encoding="utf-8")
    print(f"Updated {METADATA_PATH} with e2v_feature_path and n_e2v_frames.")


if __name__ == "__main__":
    main()
