"""Predict audio using an experiment checkpoint and its original encoder config."""

import argparse
from pathlib import Path

import joblib
import numpy as np

from emotion2vec_baseline.classifier import LABEL_NAMES
from emotion2vec_baseline.data import prepare_audio
from emotion2vec_baseline.encoder import Emotion2VecEncoder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    bundle = joblib.load(args.checkpoint)
    config = bundle["encoder_config"]
    encoder = Emotion2VecEncoder(config["model_id"], config["hub"], args.device)
    vector = encoder.encode(prepare_audio(args.audio, config["max_duration"]))
    if vector.size != bundle["embedding_dim"]:
        raise ValueError("Embedding dimension mismatch.")
    estimator = bundle["classifier"]
    features = np.asarray(vector)[None]
    print(LABEL_NAMES[int(estimator.predict(features)[0])])
    if hasattr(estimator, "predict_proba"):
        print(dict(zip(LABEL_NAMES, estimator.predict_proba(features)[0].tolist())))


if __name__ == "__main__":
    main()
