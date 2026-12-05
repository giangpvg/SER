"""Predict a WAV using frozen Hybrid/Emotion2Vec and one Transformer head."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from emotion2vec_baseline.classifier import LABEL_NAMES
from emotion2vec_baseline.data import prepare_audio
from hybrid_emotion2vec_concat.features import HybridFeatures
from hybrid_emotion2vec_concat.model import predict_proba
from hybrid_emotion2vec_fusion.run import file_digest
from hybrid_emotion2vec_transformer.train import HeadConfig, build_model


def load_head(model_dir, device="cpu"):
    directory = Path(model_dir)
    config = json.loads((directory / "transformer.json").read_text())
    if (config["format_version"] != 1 or config["label_names"] != LABEL_NAMES
            or config["architecture"] != "three_token_transformer"
            or config["token_order"] != ["CLS", "Hybrid", "Emotion2Vec"]):
        raise ValueError("Unsupported Transformer format, token order or labels.")
    for name, expected in config["sha256"].items():
        if name not in ("head.pth", "hybrid.pth", "mel_scaler.pkl", "temporal_scaler.pkl", "global_scaler.pkl"):
            raise ValueError("Invalid checkpoint filename.")
        if file_digest(directory / name) != expected:
            raise ValueError(f"Checkpoint/scaler digest mismatch: {name}.")
    saved = torch.load(directory / "head.pth", map_location="cpu", weights_only=True)
    if saved["config"] != config["head_config"]:
        raise ValueError("Transformer head configuration mismatch.")
    head = build_model(HeadConfig(**saved["config"]))
    head.load_state_dict(saved["state_dict"])
    return head.to(device).eval(), config


class TransformerPredictor:
    def __init__(self, model_dir, device="cpu"):
        from emotion2vec_baseline.encoder import Emotion2VecEncoder

        self.device = device
        self.head, self.config = load_head(model_dir, device)
        self.hybrid = HybridFeatures(Path(model_dir) / "hybrid.pth", model_dir, device)
        config = self.config["encoder_config"]
        self.encoder = Emotion2VecEncoder(config["model_id"], config["hub"], device)

    def predict(self, audio):
        waveform = prepare_audio(audio, self.config["encoder_config"]["max_duration"])
        features = self.hybrid.encode_waveform(waveform)[None], self.encoder.encode(waveform)[None]
        probabilities = predict_proba(self.head, features, self.device)[0]
        return {"emotion": LABEL_NAMES[int(np.argmax(probabilities))],
                "probabilities": dict(zip(LABEL_NAMES, probabilities.tolist()))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    predictor = TransformerPredictor(args.model_dir, args.device)
    print(json.dumps(predictor.predict(args.audio), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
