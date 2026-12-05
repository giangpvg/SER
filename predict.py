"""Module XII: End-to-end prediction on new WAV audio files (supports upgraded Hybrid SSL and legacy CNN-BiLSTM)."""

import argparse
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import parselmouth
import torch
from transformers import AutoModel

from src.config import (
    CHECKPOINTS_DIR,
    DROPOUT,
    ID_TO_LABEL,
    NUM_CLASSES,
    SAMPLE_RATE,
    SSL_LAYERS,
    SSL_MODEL_NAME,
)
from src.features.global_features import extract_global_features
from src.features.mel_features import extract_mel, get_frame_times
from src.features.normalization import GlobalScaler, MelScaler, TemporalScaler
from src.features.temporal_features import extract_temporal_features
from src.models.hybrid_model import HybridSER
from src.models.hybrid_ssl_model import HybridSSLSER
from src.preprocessing import preprocess_audio


def load_model(
    model_path: str | Path | None = None,
    use_ssl: bool = True,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ssl_ckpt_path = CHECKPOINTS_DIR / "best_hybrid_ssl.pth"
    legacy_ckpt_path = CHECKPOINTS_DIR / "best_model.pth"

    if model_path is None:
        model_path = ssl_ckpt_path if (use_ssl and ssl_ckpt_path.exists()) else legacy_ckpt_path
    model_path = Path(model_path)

    ckpt = torch.load(str(model_path), map_location=device)
    scalers = {
        "mel": MelScaler.load(CHECKPOINTS_DIR / "mel_scaler.pkl"),
        "temporal": TemporalScaler.load(CHECKPOINTS_DIR / "temporal_scaler.pkl"),
        "global": GlobalScaler.load(CHECKPOINTS_DIR / "global_scaler.pkl"),
    }

    if "variant" in ckpt:
        variant = ckpt["variant"]
        model = HybridSSLSER(variant=variant, num_classes=NUM_CLASSES, dropout=DROPOUT).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        ssl_backbone = AutoModel.from_pretrained(SSL_MODEL_NAME).to(device).eval()
        return {"mode": "ssl", "model": model, "ssl_backbone": ssl_backbone, "scalers": scalers, "device": device}

    model_type = ckpt.get("model_type", "hybrid_full")
    model = HybridSER(model_type=model_type, num_classes=NUM_CLASSES, dropout=DROPOUT).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return {"mode": "legacy", "model": model, "ssl_backbone": None, "scalers": scalers, "device": device}


@torch.no_grad()
def prepare_input(file_path: str | Path, bundle: Dict) -> Dict:
    scalers = bundle["scalers"]
    device = bundle["device"]

    y, sr = preprocess_audio(file_path, sr=SAMPLE_RATE, mode="center")
    raw_mel = extract_mel(y, sr=sr)
    n_frames = raw_mel.shape[1]
    t_ref = get_frame_times(n_frames, sr=sr)

    sound = parselmouth.Sound(y.astype(np.float64), sampling_frequency=float(sr))
    raw_temporal = extract_temporal_features(y, sr=sr, t_ref=t_ref, sound=sound)
    raw_global = extract_global_features(y, sr=sr, temporal_features=raw_temporal, sound=sound)

    temp_scaled = scalers["temporal"].transform(raw_temporal)
    glob_scaled = scalers["global"].transform(raw_global)

    out = {
        "y": y,
        "sr": sr,
        "t_ref": t_ref,
        "raw_mel": raw_mel,
        "raw_temporal": raw_temporal,
        "raw_global": raw_global,
        "temporal_tensor": torch.from_numpy(temp_scaled).unsqueeze(0),
        "global_tensor": torch.from_numpy(glob_scaled).unsqueeze(0),
        "lengths": torch.tensor([n_frames], dtype=torch.long),
        "mask": torch.ones((1, n_frames), dtype=torch.bool),
    }

    if bundle["mode"] == "ssl":
        std = float(np.std(y))
        y_norm = (y - float(np.mean(y))) / std if std > 1e-6 else y
        wav_t = torch.from_numpy(y_norm).unsqueeze(0).to(device)
        attn = torch.ones_like(wav_t, dtype=torch.long)
        ssl_out = bundle["ssl_backbone"](wav_t, attention_mask=attn, output_hidden_states=True)
        ssl_feat = torch.stack([ssl_out.hidden_states[li] for li in SSL_LAYERS], dim=1)  # (1, L, T_ssl, 768)
        n_ssl = int(ssl_feat.shape[2])
        out["ssl_feat"] = ssl_feat
        out["ssl_lengths"] = torch.tensor([n_ssl], dtype=torch.long)
        out["ssl_mask"] = torch.ones((1, n_ssl), dtype=torch.bool)
    else:
        mel_scaled = scalers["mel"].transform(raw_mel)
        out["mel_tensor"] = torch.from_numpy(mel_scaled).unsqueeze(0).unsqueeze(0)

    return out


@torch.no_grad()
def predict_emotion(
    file_path: str | Path,
    model_bundle: Dict | None = None,
    model_path: str | Path | None = None,
    use_ssl: bool = True,
) -> Dict:
    bundle = model_bundle if model_bundle is not None else load_model(model_path, use_ssl=use_ssl)
    model = bundle["model"]
    device = bundle["device"]

    inputs = prepare_input(file_path, bundle)
    if bundle["mode"] == "ssl":
        logits = model(
            inputs["ssl_feat"].to(device),
            inputs["ssl_lengths"].to(device),
            inputs["ssl_mask"].to(device),
            inputs["temporal_tensor"].to(device),
            inputs["global_tensor"].to(device),
            inputs["lengths"].to(device),
            inputs["mask"].to(device),
        )
    else:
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
        "model_mode": bundle["mode"],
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
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--legacy", action="store_true", help="Use legacy CNN-BiLSTM model instead of WavLM Hybrid")
    args = parser.parse_args()

    res = predict_emotion(args.wav_path, model_path=args.checkpoint, use_ssl=not args.legacy)
    print(f"Model: {res['model_mode']} | Predicted Emotion: {res['emotion']}")
    print("Probabilities:")
    for k, v in res["probabilities"].items():
        print(f"  {k:8s}: {v * 100:.2f}%")
    print("Acoustic Summary:", res["acoustics"])


if __name__ == "__main__":
    main()
