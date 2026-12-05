"""Extract 3-layer Vietnamese wav2vec2-base-vi-vlsp2020 (3, T, 768) features in FP32 -> float16 .npy."""

import argparse
from typing import List

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModel

from src.config import MAX_DURATION, METADATA_PATH, PROJECT_ROOT, SAMPLE_RATE
from src.preprocessing import preprocess_audio

W2V2_VI_MODEL = "nguyenvulebinh/wav2vec2-base-vi-vlsp2020"
W2V2_VI_LAYERS = [5, 9, 12]
W2V2_VI_DIR = PROJECT_ROOT / "data" / "w2v2_vi_features"


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract Vietnamese Wav2Vec2 features")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    W2V2_VI_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(METADATA_PATH)
    df = df[df["is_valid_audio"]].copy()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading {W2V2_VI_MODEL} on {device}...")
    model = AutoModel.from_pretrained(W2V2_VI_MODEL).to(device).eval()

    todo_rows = []
    for _, row in df.sort_values("duration").iterrows():
        out_path = W2V2_VI_DIR / f"{row['sample_id']}.npy"
        if args.overwrite or not out_path.exists():
            todo_rows.append(row)

    print(f"Total files: {len(df)} | Remaining to extract: {len(todo_rows)}")
    bs = args.batch_size
    for start in tqdm(range(0, len(todo_rows), bs), desc="Extracting W2V2-vi layers"):
        batch_rows = todo_rows[start : start + bs]
        wavs: List[np.ndarray] = []
        wav_lens: List[int] = []
        for r in batch_rows:
            y, _ = preprocess_audio(
                PROJECT_ROOT / r["filepath"], sr=SAMPLE_RATE, max_duration=MAX_DURATION, mode="center"
            )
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
            outputs = model(x, attention_mask=attn, output_hidden_states=True)
            selected = torch.stack([outputs.hidden_states[li] for li in W2V2_VI_LAYERS], dim=1)
            out_lens = model._get_feat_extract_output_lengths(
                torch.tensor(wav_lens, dtype=torch.long)
            ).tolist()

        if not torch.isfinite(selected).all():
            raise RuntimeError("Non-finite values detected in W2V2-vi hidden states!")

        selected_np = selected.detach().cpu().to(torch.float16).numpy()
        for i, r in enumerate(batch_rows):
            t_len = max(1, min(int(out_lens[i]), selected_np.shape[2]))
            arr = selected_np[i, :, :t_len, :]
            np.save(str(W2V2_VI_DIR / f"{r['sample_id']}.npy"), arr)

    paths = []
    frames = []
    for _, row in df.iterrows():
        p = W2V2_VI_DIR / f"{row['sample_id']}.npy"
        paths.append(str(p.relative_to(PROJECT_ROOT)).replace("\\", "/"))
        arr = np.load(str(p), mmap_mode="r")
        frames.append(int(arr.shape[1]))

    df["w2v2_vi_feature_path"] = paths
    df["n_w2v2_vi_frames"] = frames
    df.to_csv(METADATA_PATH, index=False, encoding="utf-8")
    print(f"Updated {METADATA_PATH} with w2v2_vi_feature_path and n_w2v2_vi_frames.")


if __name__ == "__main__":
    main()
