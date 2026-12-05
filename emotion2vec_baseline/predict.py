"""Predict a WAV using the trained four-class head and its saved encoder settings."""

import argparse
import json
from pathlib import Path

from emotion2vec_baseline.classifier import (
    LABEL_NAMES,
    load_classifier,
    predict_probabilities,
)
from emotion2vec_baseline.data import DEFAULT_RUN, prepare_audio
from emotion2vec_baseline.encoder import Emotion2VecEncoder


def predict_emotion(wav_path, checkpoint, device="cpu"):
    bundle = load_classifier(checkpoint)
    config = bundle["encoder_config"]
    encoder = Emotion2VecEncoder(config["model_id"], config["hub"], device)
    waveform = prepare_audio(wav_path, config["max_duration"])
    embedding = encoder.encode(waveform)
    probabilities = predict_probabilities(bundle, embedding[None, :])[0]
    label = int(probabilities.argmax())
    return {
        "emotion": LABEL_NAMES[label],
        "label": label,
        "probabilities": dict(zip(LABEL_NAMES, probabilities.tolist())),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav_path", type=Path)
    parser.add_argument(
        "--checkpoint", type=Path, default=DEFAULT_RUN / "classifier.joblib"
    )
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    print(
        json.dumps(
            predict_emotion(args.wav_path, args.checkpoint, args.device), indent=2
        )
    )


if __name__ == "__main__":
    main()
