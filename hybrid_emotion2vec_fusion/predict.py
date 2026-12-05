"""Run both frozen models on one WAV and combine their four-class probabilities."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import sklearn

from emotion2vec_baseline.classifier import LABEL_NAMES
from emotion2vec_baseline.data import prepare_audio
from hybrid_emotion2vec_fusion.fusion import blend
from hybrid_emotion2vec_fusion.hybrid import HybridPredictor


class FusionPredictor:
    def __init__(self, model_dir, device="cpu"):
        model_dir = Path(model_dir)
        self.config = json.loads((model_dir / "fusion.json").read_text())
        if self.config["label_names"] != LABEL_NAMES:
            raise ValueError("Fusion label order mismatch.")
        if self.config["sklearn"] != sklearn.__version__:
            raise ValueError(f"Use scikit-learn=={self.config['sklearn']} for this model.")
        self.hybrid, self.encoder, self.emotion = None, None, None
        alpha = self.config["alpha_hybrid"]
        if not 0 <= alpha <= 1:
            raise ValueError("Invalid saved alpha.")
        if alpha > 0:
            self.hybrid = HybridPredictor(model_dir / self.config["hybrid"], model_dir, device)
        if alpha < 1:
            from emotion2vec_baseline.encoder import Emotion2VecEncoder
            bundle = joblib.load(model_dir / self.config["emotion2vec"])
            if bundle["encoder_config"] != self.config["encoder_config"]:
                raise ValueError("Saved Emotion2Vec configuration mismatch.")
            self.emotion = bundle["classifier"]
            config = self.config["encoder_config"]
            self.encoder = Emotion2VecEncoder(config["model_id"], config["hub"], device)

    def predict(self, audio):
        waveform = prepare_audio(audio, self.config["encoder_config"]["max_duration"])
        hybrid = self.hybrid.predict_waveform(waveform) if self.hybrid is not None else None
        emotion = self.emotion.predict_proba(self.encoder.encode(waveform)[None])[0] \
            if self.encoder is not None else None
        if hybrid is None:
            hybrid = emotion
        if emotion is None:
            emotion = hybrid
        probabilities = blend(hybrid[None], emotion[None], self.config["alpha_hybrid"])[0]
        return {"emotion": LABEL_NAMES[int(np.argmax(probabilities))],
                "probabilities": dict(zip(LABEL_NAMES, probabilities.tolist()))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    predictor = FusionPredictor(args.model_dir, args.device)
    print(json.dumps(predictor.predict(args.audio), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
