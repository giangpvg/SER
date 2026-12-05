"""Module XII: End-to-end prediction supporting Unified Ensemble (71.18% F1), WavLM Hybrid, and Legacy CNN-BiLSTM."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Dict

import numpy as np
import parselmouth
import torch
from transformers import AutoModel

from src.config import (
    CHECKPOINTS_DIR,
    DROPOUT,
    ID_TO_LABEL,
    MAX_DURATION,
    NUM_CLASSES,
    PROJECT_ROOT,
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
from src.models.unified_ser import CrossBranchMetaFusion, RegularizedHybridSSL
from src.preprocessing import preprocess_audio

W2V2_VI_MODEL = "nguyenvulebinh/wav2vec2-base-vi-vlsp2020"
W2V2_VI_LAYERS = [5, 9, 12]
E2V_VENV_PY = PROJECT_ROOT / ".venv_e2v" / "Scripts" / "python.exe"
LOCAL_E2V_DIR = PROJECT_ROOT / "pretrained" / "emotion2vec_plus_large"


def _extract_e2v_frames_via_subprocess(y: np.ndarray) -> np.ndarray:
    """Extract frame-level Emotion2Vec (T_e2v, 1024) via .venv_e2v or in-process funasr."""
    model_id = str(LOCAL_E2V_DIR) if LOCAL_E2V_DIR.exists() else "emotion2vec/emotion2vec_plus_large"
    try:
        from emotion2vec_baseline.encoder import Emotion2VecEncoder

        enc = Emotion2VecEncoder(model_id=model_id, device="cuda:0" if torch.cuda.is_available() else "cpu")
        with torch.inference_mode():
            res = enc.backend.generate(input=y, fs=16000, granularity="frame", extract_embedding=True)
        arr = np.asarray(res[0]["feats"], dtype=np.float32)
        return arr[None, :] if arr.ndim == 1 else arr
    except ImportError:
        if not E2V_VENV_PY.exists():
            raise RuntimeError("funasr is not installed and .venv_e2v was not found for Emotion2Vec inference.")
        with tempfile.TemporaryDirectory() as tmpdir:
            wav_npy = Path(tmpdir) / "wav.npy"
            out_npy = Path(tmpdir) / "e2v.npy"
            np.save(str(wav_npy), y)
            code = (
                "import numpy as np, torch; "
                "from emotion2vec_baseline.encoder import Emotion2VecEncoder; "
                f"enc = Emotion2VecEncoder(model_id=r'{model_id}', device='cuda:0' if torch.cuda.is_available() else 'cpu'); "
                f"y = np.load(r'{wav_npy}'); "
                "res = enc.backend.generate(input=y, fs=16000, granularity='frame', extract_embedding=True); "
                "arr = np.asarray(res[0]['feats'], dtype=np.float32); "
                f"np.save(r'{out_npy}', arr[None, :] if arr.ndim == 1 else arr)"
            )
            subprocess.run([str(E2V_VENV_PY), "-c", code], check=True, cwd=str(PROJECT_ROOT))
            return np.load(str(out_npy)).astype(np.float32)


def load_model(
    model_path: str | Path | None = None,
    use_ssl: bool = True,
    mode: str | None = None,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scalers = {
        "mel": MelScaler.load(CHECKPOINTS_DIR / "mel_scaler.pkl"),
        "temporal": TemporalScaler.load(CHECKPOINTS_DIR / "temporal_scaler.pkl"),
        "global": GlobalScaler.load(CHECKPOINTS_DIR / "global_scaler.pkl"),
    }

    if mode is None:
        if model_path is not None:
            mode = "custom"
        elif use_ssl and (CHECKPOINTS_DIR / "best_hybrid_ssl.pth").exists():
            mode = "ssl"
        else:
            mode = "legacy"

    if mode == "unified":
        models = {}
        for name in ("e2v_acoustic", "w2v2_vi_acoustic", "wavlm_reg_acoustic"):
            ckpt = torch.load(str(CHECKPOINTS_DIR / f"best_{name}.pth"), map_location=device)
            spec = ckpt["spec"]
            m = RegularizedHybridSSL(
                ssl_in_dim=spec["in_dim"], num_ssl_layers=spec["num_layers"], num_classes=NUM_CLASSES, dropout=0.35
            ).to(device)
            m.load_state_dict(ckpt["model_state_dict"])
            m.eval()
            models[name] = m

        ssl_ckpt = torch.load(str(CHECKPOINTS_DIR / "best_hybrid_ssl.pth"), map_location=device)
        m_ssl = HybridSSLSER(variant=ssl_ckpt["variant"], num_classes=NUM_CLASSES, dropout=DROPOUT).to(device)
        m_ssl.load_state_dict(ssl_ckpt["model_state_dict"])
        m_ssl.eval()
        models["hybrid_ssl"] = m_ssl

        leg_ckpt = torch.load(str(CHECKPOINTS_DIR / "best_model.pth"), map_location=device)
        m_leg = HybridSER(model_type="hybrid_full", num_classes=NUM_CLASSES, dropout=DROPOUT).to(device)
        m_leg.load_state_dict(leg_ckpt["model_state_dict"])
        m_leg.eval()
        models["hybrid_full"] = m_leg

        meta_ckpt = torch.load(str(CHECKPOINTS_DIR / "meta_fusion_folds.pth"), map_location=device)
        meta_folds = []
        for state in meta_ckpt["fold_states"]:
            mf = CrossBranchMetaFusion(
                branch_dims=meta_ckpt["branch_dims"], d_model=128, num_classes=NUM_CLASSES
            ).to(device)
            mf.load_state_dict(state)
            mf.eval()
            meta_folds.append(mf)

        ensemble_cfg = json.loads((CHECKPOINTS_DIR / "ensemble_config.json").read_text(encoding="utf-8"))
        wavlm_backbone = AutoModel.from_pretrained(SSL_MODEL_NAME).to(device).eval()
        w2v2_vi_backbone = AutoModel.from_pretrained(W2V2_VI_MODEL).to(device).eval()

        return {
            "mode": "unified",
            "models": models,
            "meta_folds": meta_folds,
            "blend_weights": ensemble_cfg["blend_weights"],
            "wavlm_backbone": wavlm_backbone,
            "w2v2_vi_backbone": w2v2_vi_backbone,
            "scalers": scalers,
            "device": device,
        }

    ssl_ckpt_path = CHECKPOINTS_DIR / "best_hybrid_ssl.pth"
    legacy_ckpt_path = CHECKPOINTS_DIR / "best_model.pth"
    if model_path is None:
        model_path = ssl_ckpt_path if (mode == "ssl" and ssl_ckpt_path.exists()) else legacy_ckpt_path
    ckpt = torch.load(str(model_path), map_location=device)

    if "variant" in ckpt:
        model = HybridSSLSER(variant=ckpt["variant"], num_classes=NUM_CLASSES, dropout=DROPOUT).to(device)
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
def _extract_shared_acoustics(file_path: str | Path, scalers: Dict) -> Dict:
    y, sr = preprocess_audio(file_path, sr=SAMPLE_RATE, max_duration=MAX_DURATION, mode="center")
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
        "mel_tensor": torch.from_numpy(mel_scaled).unsqueeze(0).unsqueeze(0),
        "temporal_tensor": torch.from_numpy(temp_scaled).unsqueeze(0),
        "global_tensor": torch.from_numpy(glob_scaled).unsqueeze(0),
        "lengths": torch.tensor([n_frames], dtype=torch.long),
        "mask": torch.ones((1, n_frames), dtype=torch.bool),
    }


@torch.no_grad()
def prepare_input(file_path: str | Path, bundle: Dict) -> Dict:
    out = _extract_shared_acoustics(file_path, bundle["scalers"])
    device = bundle["device"]
    y = out["y"]
    std = float(np.std(y))
    y_norm = (y - float(np.mean(y))) / std if std > 1e-6 else y
    wav_t = torch.from_numpy(y_norm).unsqueeze(0).to(device)
    attn = torch.ones_like(wav_t, dtype=torch.long)

    if bundle["mode"] == "ssl":
        ssl_out = bundle["ssl_backbone"](wav_t, attention_mask=attn, output_hidden_states=True)
        ssl_feat = torch.stack([ssl_out.hidden_states[li] for li in SSL_LAYERS], dim=1)
        n_ssl = int(ssl_feat.shape[2])
        out["ssl_feat"] = ssl_feat
        out["ssl_lengths"] = torch.tensor([n_ssl], dtype=torch.long)
        out["ssl_mask"] = torch.ones((1, n_ssl), dtype=torch.bool)
    elif bundle["mode"] == "unified":
        w_out = bundle["wavlm_backbone"](wav_t, attention_mask=attn, output_hidden_states=True)
        wavlm_feat = torch.stack([w_out.hidden_states[li] for li in SSL_LAYERS], dim=1)
        n_wavlm = int(wavlm_feat.shape[2])
        out["wavlm_feat"] = wavlm_feat
        out["wavlm_lengths"] = torch.tensor([n_wavlm], dtype=torch.long)
        out["wavlm_mask"] = torch.ones((1, n_wavlm), dtype=torch.bool)

        v_out = bundle["w2v2_vi_backbone"](wav_t, attention_mask=attn, output_hidden_states=True)
        w2v2_feat = torch.stack([v_out.hidden_states[li] for li in W2V2_VI_LAYERS], dim=1)
        n_w2v2 = int(w2v2_feat.shape[2])
        out["w2v2_feat"] = w2v2_feat
        out["w2v2_lengths"] = torch.tensor([n_w2v2], dtype=torch.long)
        out["w2v2_mask"] = torch.ones((1, n_w2v2), dtype=torch.bool)

        e2v_np = _extract_e2v_frames_via_subprocess(y)
        out["e2v_feat"] = torch.from_numpy(e2v_np).unsqueeze(0).to(device)
        n_e2v = int(out["e2v_feat"].shape[1])
        out["e2v_lengths"] = torch.tensor([n_e2v], dtype=torch.long)
        out["e2v_mask"] = torch.ones((1, n_e2v), dtype=torch.bool)

    return out


@torch.no_grad()
def predict_emotion(
    file_path: str | Path,
    model_bundle: Dict | None = None,
    model_path: str | Path | None = None,
    use_ssl: bool = True,
    mode: str | None = None,
) -> Dict:
    bundle = model_bundle if model_bundle is not None else load_model(model_path, use_ssl=use_ssl, mode=mode)
    device = bundle["device"]
    inputs = prepare_input(file_path, bundle)

    t_ten = inputs["temporal_tensor"].to(device)
    g_ten = inputs["global_tensor"].to(device)
    t_len = inputs["lengths"].to(device)
    t_msk = inputs["mask"].to(device)

    if bundle["mode"] == "unified":
        models = bundle["models"]
        probs_map = {}
        emb_list = []

        for name, feat_k, len_k, msk_k in (
            ("e2v_acoustic", "e2v_feat", "e2v_lengths", "e2v_mask"),
            ("w2v2_vi_acoustic", "w2v2_feat", "w2v2_lengths", "w2v2_mask"),
            ("wavlm_reg_acoustic", "wavlm_feat", "wavlm_lengths", "wavlm_mask"),
        ):
            m = models[name]
            emb = m.encode_fused(
                inputs[feat_k].to(device), inputs[len_k].to(device), inputs[msk_k].to(device),
                t_ten, g_ten, t_len, t_msk,
            )
            emb_list.append(emb)
            probs_map[name] = torch.softmax(m.classifier(emb), dim=1).squeeze(0).cpu().numpy()

        m_ssl = models["hybrid_ssl"]
        z1s = m_ssl.norm1(m_ssl.branch1(inputs["wavlm_feat"].to(device), inputs["wavlm_lengths"].to(device), inputs["wavlm_mask"].to(device)))
        z2s = m_ssl.norm2(m_ssl.branch2(t_ten, g_ten, t_len, t_msk))
        probs_map["hybrid_ssl"] = torch.softmax(m_ssl.classifier(torch.cat([z1s, z2s], dim=1)), dim=1).squeeze(0).cpu().numpy()

        m_leg = models["hybrid_full"]
        z1l = m_leg.norm1(m_leg.branch1(inputs["mel_tensor"].to(device), t_len, t_msk))
        z2l = m_leg.norm2(m_leg.branch2(t_ten, g_ten, t_len, t_msk))
        leg_emb = torch.cat([z1l, z2l], dim=1)
        emb_list.append(leg_emb)
        probs_map["hybrid_full"] = torch.softmax(m_leg.classifier(leg_emb), dim=1).squeeze(0).cpu().numpy()

        meta_p = np.zeros(NUM_CLASSES, dtype=np.float32)
        for mf in bundle["meta_folds"]:
            meta_p += torch.softmax(mf(emb_list), dim=1).squeeze(0).cpu().numpy() / float(len(bundle["meta_folds"]))
        probs_map["meta_transformer_fusion"] = meta_p

        bw = bundle["blend_weights"]
        probs = sum(bw[k] * probs_map[k] for k in bw)
    elif bundle["mode"] == "ssl":
        logits = bundle["model"](
            inputs["ssl_feat"].to(device),
            inputs["ssl_lengths"].to(device),
            inputs["ssl_mask"].to(device),
            t_ten,
            g_ten,
            t_len,
            t_msk,
        )
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
    else:
        logits = bundle["model"](inputs["mel_tensor"].to(device), t_ten, g_ten, t_len, t_msk)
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
    parser.add_argument("--mode", type=str, default=None, choices=["unified", "ssl", "legacy"])
    parser.add_argument("--legacy", action="store_true", help="Alias for --mode legacy")
    args = parser.parse_args()

    mode = "legacy" if args.legacy else args.mode
    res = predict_emotion(args.wav_path, model_path=args.checkpoint, mode=mode)
    print(f"Model: {res['model_mode']} | Predicted Emotion: {res['emotion']}")
    print("Probabilities:")
    for k, v in res["probabilities"].items():
        print(f"  {k:8s}: {v * 100:.2f}%")
    print("Acoustic Summary:", res["acoustics"])


if __name__ == "__main__":
    main()
