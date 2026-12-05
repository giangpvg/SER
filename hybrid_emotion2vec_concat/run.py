"""Train one classifier over concatenated frozen Hybrid/Emotion2Vec features."""

import argparse
import hashlib
import importlib.metadata
import json
import platform
import shutil
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from emotion2vec_baseline.classifier import LABEL_NAMES
from emotion2vec_baseline.data import AudioSource, PROJECT_ROOT, metadata_digest
from emotion2vec_experiments.common import EmbeddingCache, selection_key, write_evaluation, write_json
from hybrid_emotion2vec_concat.features import FeaturePairs, HybridFeatures
from hybrid_emotion2vec_concat.model import predict_proba
from hybrid_emotion2vec_concat.train import candidates, train_candidate
from hybrid_emotion2vec_fusion.run import file_digest


def source_digest():
    digest = hashlib.sha256()
    for name in ("src", "emotion2vec_baseline", "emotion2vec_experiments",
                 "hybrid_emotion2vec_fusion", "hybrid_emotion2vec_concat"):
        for path in sorted((PROJECT_ROOT / name).rglob("*.py")):
            if "artifacts" not in path.parts:
                digest.update(path.relative_to(PROJECT_ROOT).as_posix().encode())
                digest.update(path.read_bytes())
    return digest.hexdigest()


def export_model(args, model, selection, encoder_config):
    directory = args.output_dir / "model"
    directory.mkdir()
    shutil.copy2(args.hybrid_checkpoint, directory / "hybrid.pth")
    for name in ("mel_scaler.pkl", "temporal_scaler.pkl", "global_scaler.pkl"):
        shutil.copy2(args.scaler_dir / name, directory / name)
    torch.save({"state_dict": model.cpu().state_dict(), "config": selection["config"]},
               directory / "head.pth")
    write_json(directory / "concat.json", {
        "format_version": 1, "label_names": LABEL_NAMES, "encoder_config": encoder_config,
        "hybrid_dim": 288, "emotion_dim": 1024, "hybrid_inference_batch_size": 1,
        "head_config": selection["config"], "selection": selection,
    })


def select_head(training, validation, args):
    rows, best_model, best_selection = [], None, None
    for index, config in enumerate(candidates(), start=1):
        name = f"candidate_{index:02d}"
        print(f"{name}: {asdict(config)}", flush=True)
        model, selection, history = train_candidate(config, training, validation, args)
        pd.DataFrame(history).to_csv(args.output_dir / f"{name}_history.csv", index=False)
        rows.append({"candidate": name, **asdict(config), **{
            key: value for key, value in selection.items() if key != "config"}})
        if best_selection is None or selection_key(selection) > selection_key(best_selection):
            best_model, best_selection = model, {"candidate": name, **selection}
        pd.DataFrame(rows).to_csv(args.output_dir / "validation_search.csv", index=False)
    return best_model, best_selection


def run(args):
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"Use a new output directory: {args.output_dir}")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    with EmbeddingCache(args.cache) as cache, threadpool_limits(limits=2):
        if cache.config["sample_rate"] != 16000 or cache.config["max_duration"] != 6.0:
            raise ValueError("Hybrid requires the existing 16 kHz / 6-second preprocessing.")
        with AudioSource(args.audio_root) as audio:
            for filepath in cache.frame["filepath"]:
                audio.locate(filepath)
        hybrid = HybridFeatures(args.hybrid_checkpoint, args.scaler_dir, args.device)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        write_json(args.output_dir / "run_config.json", {
            "python": platform.python_version(), "source_sha256": source_digest(),
            "versions": {name: importlib.metadata.version(name) for name in
                         ("torch", "numpy", "scikit-learn", "librosa", "praat-parselmouth")},
            "encoder_config": cache.config, "candidates": [asdict(item) for item in candidates()],
            "max_epochs": args.epochs, "patience": args.patience, "batch_size": args.batch_size,
            "device": args.device, "hybrid_inference_batch_size": 1,
            "hybrid_checkpoint_sha256": file_digest(args.hybrid_checkpoint),
            "embedding_cache": str(args.cache.resolve()), "audio_root": str(args.audio_root.resolve()),
            "reuse_features": str(args.reuse_features.resolve()) if args.reuse_features else None,
            "selection": "Validation accuracy, then Macro-F1, then earlier candidate/epoch.",
            "context": "Exploratory comparison on previously inspected test. Frozen backbones; "
                       "scalers and MLP fitted on train only; no train+val refit.",
        })
        pairs = FeaturePairs(args, cache, hybrid)
        print("Preparing train/validation feature pairs; both backbones are frozen.", flush=True)
        training, validation = pairs.split("train"), pairs.split("val")
        model, selection = select_head(training, validation, args)
        write_json(args.output_dir / "selection_locked.json", {
            **selection, "selected_before_test": True,
            "val_sample_digest": metadata_digest(validation[2]),
        })
        export_model(args, model, selection, cache.config)
        model.to(args.device)
        print(f"Locked {selection['candidate']}: val={selection['accuracy']:.4f}. "
              "Now evaluating the selected head on test once.", flush=True)
        test = pairs.split("test")
        rows = []
        for name, (features, labels, frame) in (("val", validation), ("test", test)):
            probabilities = predict_proba(model, features, args.device)
            metrics = write_evaluation(args.output_dir / name, frame,
                                       probabilities.argmax(axis=1), probabilities)
            rows.append({"split": name, **metrics})
        table = pd.DataFrame(rows)
        table.to_csv(args.output_dir / "metrics.csv", index=False)
        print(table.to_string(index=False), flush=True)
        return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=PROJECT_ROOT / "emotion2vec_artifacts.zip")
    parser.add_argument("--audio-root", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--hybrid-checkpoint", type=Path, default=PROJECT_ROOT / "checkpoints/best_model.pth")
    parser.add_argument("--scaler-dir", type=Path, default=PROJECT_ROOT / "checkpoints")
    parser.add_argument("--reuse-features", type=Path, help="Optional verified fusion run's hybrid_features folder")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "artifacts" /
                        datetime.now().strftime("run_%Y%m%d_%H%M%S"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=12)
    args = parser.parse_args()
    if min(args.workers, args.batch_size, args.epochs, args.patience) <= 0:
        parser.error("workers, batch-size, epochs and patience must be positive")
    run(args)


if __name__ == "__main__":
    main()
