"""Extract multi-layer WavLM-base-plus representations in float16 .npy for fast Hybrid SER training."""

import argparse
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModel

from src.config import (
    MAX_DURATION,
    METADATA_PATH,
    PROJECT_ROOT,
    SAMPLE_RATE,
    SSL_FEATURES_DIR,
    SSL_LAYERS,
    SSL_MODEL_NAME,
)
from src.preprocessing import preprocess_audio


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract multi-layer WavLM features")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    SSL_FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(METADATA_PATH)
    df = df[df["is_valid_audio"]].copy()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading {SSL_MODEL_NAME} on {device}...")
    model = AutoModel.from_pretrained(SSL_MODEL_NAME).to(device).eval()

    # Sort by duration so length-bucketed batches minimize wasted padding
    todo_rows = []
    for idx, row in df.sort_values("duration").iterrows():
        out_path = SSL_FEATURES_DIR / f"{row['sample_id']}.npy"
        if args.overwrite or not out_path.exists():
            todo_rows.append(row)

    print(f"Total files: {len(df)} | Remaining to extract: {len(todo_rows)}")

    bs = args.batch_size
    for start in tqdm(range(0, len(todo_rows), bs), desc="Extracting WavLM layers"):
        batch_rows = todo_rows[start : start + bs]
        wavs: List[np.ndarray] = []
        wav_lens: List[int] = []
        for r in batch_rows:
            y, _ = preprocess_audio(PROJECT_ROOT / r["filepath"], sr=SAMPLE_RATE, max_duration=MAX_DURATION, mode="center")
            # Zero-mean unit-variance per utterance as expected by WavLM
            std = float(np.std(y))
            if std > 1e-6:
                y = (y - float(np.mean(y))) / std
            wavs.append(y)
            wav_lens.append(len(y))

        max_wav_len = max(wav_lens)
        x = torch.zeros((len(wavs), max_wav_len), dtype=torch.float32, device=device)
        attn = torch.zeros((len(wavs), max_wav_len), dtype=torch.long, device=device)
        for i, (w, l) in enumerate(zip(wavs, wav_lens)):
            x[i, :l] = torch.from_numpy(w)
            attn[i, :l] = 1

        with torch.no_grad():
            # Run in FP32 (FP16 autocast on WavLM overflows in torch 1.13 causing NaN)
            outputs = model(x, attention_mask=attn, output_hidden_states=True)

            # Stack selected layers: (L, B, T_ssl, 768) -> (B, L, T_ssl, 768)
            selected = torch.stack([outputs.hidden_states[li] for li in SSL_LAYERS], dim=1)
            out_lens = model._get_feat_extract_output_lengths(
                torch.tensor(wav_lens, dtype=torch.long)
            ).tolist()

        if not torch.isfinite(selected).all():
            raise RuntimeError("Non-finite values detected in WavLM hidden states!")

        selected_np = selected.detach().cpu().to(torch.float16).numpy()
        for i, r in enumerate(batch_rows):
            t_ssl = max(1, min(int(out_lens[i]), selected_np.shape[2]))
            arr = selected_np[i, :, :t_ssl, :]  # (L, t_ssl, 768) float16
            out_path = SSL_FEATURES_DIR / f"{r['sample_id']}.npy"
            np.save(str(out_path), arr)

    # Update metadata.csv with ssl_feature_path and n_ssl_frames
    ssl_paths = []
    ssl_frames = []
    for _, row in df.iterrows():
        p = SSL_FEATURES_DIR / f"{row['sample_id']}.npy"
        rel = str(p.relative_to(PROJECT_ROOT)).replace("\\", "/")
        ssl_paths.append(rel)
        arr = np.load(str(p), mmap_mode="r")
        ssl_frames.append(int(arr.shape[1]))

    df["ssl_feature_path"] = ssl_paths
    df["n_ssl_frames"] = ssl_frames
    df.to_csv(METADATA_PATH, index=False, encoding="utf-8")
    print(f"Updated {METADATA_PATH} with ssl_feature_path and n_ssl_frames.")


if __name__ == "__main__":
    main()
