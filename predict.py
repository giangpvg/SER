"""Module XII: End-to-end prediction on new WAV audio files."""

import argparse
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import parselmouth
import torch

from src.config import CHECKPOINTS_DIR, DROPOUT, ID_TO_LABEL, NUM_CLASSES, SAMPLE_RATE
from src.features.global_features import extract_global_features
from src.features.mel_features import extract_mel, get_frame_times
from src.features.normalization import GlobalScaler, MelScaler, TemporalScaler
from src.features.temporal_features import extract_temporal_features
from src.models.hybrid_model import HybridSER
from src.preprocessing import preprocess_audio


def load_model(model_path: str | Path = CHECKPOINTS_DIR / "best_model.pth"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(str(model_path), map_location=device)
    model_type = ckpt.get("model_type", "hybrid_full")
    model = HybridSER(model_type=model_type, num_classes=NUM_CLASSES, dropout=DROPOUT).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    scalers = {
        "mel": MelScaler.load(CHECKPOINTS_DIR / "mel_scaler.pkl"),
        "temporal": TemporalScaler.load(CHECKPOINTS_DIR / "temporal_scaler.pkl"),
        "global": GlobalScaler.load(CHECKPOINTS_DIR / "global_scaler.pkl"),
    }
    return model, scalers, device


def prepare_input(file_path: str | Path, scalers: Dict) -> Dict:
    y, sr = preprocess_audio(file_path, sr=SAMPLE_RATE, mode="center")
    raw_mel = extract_mel(y, sr=sr)
    n_frames = raw_mel.shape[1]
    t_ref = get_frame_times(n_frames, sr=sr)

    sound = parselmouth.Sound(y.astype(np.float64), sampling_frequency=float(sr))
    raw_temporal = extract_temporal_features(y, sr=sr, t_ref=t_ref, sound=sound)
    raw_global = extract_global_features(y, sr=sr, temporal_features=raw_temporal, sound=sound)

    mel_scaled = scalers["mel"].transform(raw_mel)
    temp_scaled = scalers["temporal"].transform(raw_temporal)
    glob_scaled = scalers["global"].transform(raw_global)

    return {
        "y": y,
        "sr": sr,
        "t_ref": t_ref,
        "raw_mel": raw_mel,
        "raw_temporal": raw_temporal,
        "raw_global": raw_global,
        "mel_tensor": torch.from_numpy(mel_scaled).unsqueeze(0).unsqueeze(0),      # (1, 1, 80, T)
        "temporal_tensor": torch.from_numpy(temp_scaled).unsqueeze(0),            # (1, T, 13)
        "global_tensor": torch.from_numpy(glob_scaled).unsqueeze(0),              # (1, 12)
        "lengths": torch.tensor([n_frames], dtype=torch.long),
        "mask": torch.ones((1, n_frames), dtype=torch.bool),
    }


@torch.no_grad()
def predict_emotion(
    file_path: str | Path,
    model_bundle: Tuple | None = None,
    model_path: str | Path = CHECKPOINTS_DIR / "best_model.pth",
) -> Dict:
    if model_bundle is None:
        model, scalers, device = load_model(model_path)
    else:
        model, scalers, device = model_bundle

    inputs = prepare_input(file_path, scalers)
    logits = model(
        inputs["mel_tensor"].to(device),
        inputs["temporal_tensor"].to(device),
        inputs["global_tensor"].to(device),
        inputs["lengths"].to(device),
        inputs["mask"].to(device),
    )
    probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
    pred_id = int(np.argmax(probs))

    raw_temp = inputs["raw_temporal"]
    raw_glob = inputs["raw_global"]
    voiced = raw_temp[:, 9] > 0.5
    f0_mean = float(np.mean(raw_temp[voiced, 0])) if np.any(voiced) else 0.0
    rms_mean = float(np.mean(raw_temp[:, 1]))

    return {
        "emotion": ID_TO_LABEL[pred_id],
        "probabilities": {ID_TO_LABEL[i]: float(probs[i]) for i in range(NUM_CLASSES)},
        "acoustics": {
            "f0_mean_hz": f0_mean,
            "rms_mean": rms_mean,
            "jitter": float(raw_glob[0]),
            "shimmer": float(raw_glob[1]),
            "hnr_db": float(raw_glob[2]),
            "pause_ratio": float(raw_glob[3]),
        },
        "visuals": {
            "y": inputs["y"],
            "sr": inputs["sr"],
            "t_ref": inputs["t_ref"],
            "mel": inputs["raw_mel"],
            "f0_contour": np.where(voiced, raw_temp[:, 0], np.nan),
            "rms_contour": raw_temp[:, 1],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict Vietnamese speech emotion from WAV file")
    parser.add_argument("wav_path", type=str, help="Path to input WAV file")
    parser.add_argument("--checkpoint", type=str, default=str(CHECKPOINTS_DIR / "best_model.pth"))
    args = parser.parse_args()

    res = predict_emotion(args.wav_path, model_path=args.checkpoint)
    print(f"Predicted Emotion: {res['emotion']}")
    print("Probabilities:")
    for k, v in res["probabilities"].items():
        print(f"  {k:8s}: {v * 100:.2f}%")
    print("Acoustic Summary:", res["acoustics"])


if __name__ == "__main__":
    main()
