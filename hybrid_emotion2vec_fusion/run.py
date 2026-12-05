"""Select Hybrid/Emotion2Vec probability weight on validation, then evaluate test."""

import argparse
import hashlib
import importlib.metadata
import json
import platform
import shutil
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits

from emotion2vec_baseline.classifier import LABEL_NAMES
from emotion2vec_baseline.data import PROJECT_ROOT, AudioSource, metadata_digest
from emotion2vec_experiments.common import EmbeddingCache, write_evaluation, write_json
from hybrid_emotion2vec_fusion.fusion import blend, select_alpha, validate_probabilities
from hybrid_emotion2vec_fusion.hybrid import HybridPredictor, ensure_features


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_digest():
    digest = hashlib.sha256()
    for folder in (PROJECT_ROOT / "src", Path(__file__).parent):
        for path in sorted(folder.rglob("*.py")):
            if "artifacts" not in path.parts:
                digest.update(path.relative_to(PROJECT_ROOT).as_posix().encode())
                digest.update(path.read_bytes())
    return digest.hexdigest()


def load_emotion2vec(path, config):
    sidecar = path.parent.parent / "run_config.json"
    if not sidecar.is_file():
        raise FileNotFoundError(f"Need original run_config.json beside experiment: {sidecar}")
    original = json.loads(sidecar.read_text())
    if original["sklearn"] != sklearn.__version__:
        raise ValueError(f"Use scikit-learn=={original['sklearn']} for this checkpoint.")
    bundle = joblib.load(path)
    if bundle["encoder_config"] != config:
        raise ValueError("Emotion2Vec checkpoint and cache configurations differ.")
    if not np.array_equal(bundle["classifier"].classes_, np.arange(4)):
        raise ValueError("Emotion2Vec class order must be Angry, Happy, Sad, Neutral.")
    if not hasattr(bundle["classifier"], "predict_proba"):
        raise ValueError("Emotion2Vec head must support four-class probabilities.")
    return bundle


def export_models(output_dir, hybrid_checkpoint, scaler_dir, emotion_checkpoint, selection, encoder_config):
    directory = output_dir / "model"
    directory.mkdir()
    shutil.copy2(hybrid_checkpoint, directory / "hybrid.pth")
    for name in ("mel_scaler.pkl", "temporal_scaler.pkl", "global_scaler.pkl"):
        shutil.copy2(scaler_dir / name, directory / name)
    shutil.copy2(emotion_checkpoint, directory / "emotion2vec.joblib")
    write_json(directory / "fusion.json", {
        "format_version": 1, "alpha_hybrid": selection["alpha_hybrid"],
        "label_names": LABEL_NAMES, "encoder_config": encoder_config,
        "sklearn": sklearn.__version__, "hybrid": "hybrid.pth",
        "emotion2vec": "emotion2vec.joblib",
    })


def run(args):
    output_dir = args.output_dir
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Use a new output directory: {output_dir}")
    import torch
    torch.set_num_threads(2)
    with EmbeddingCache(args.cache) as cache, threadpool_limits(limits=2):
        encoder_config = cache.config
        if encoder_config["sample_rate"] != 16000 or encoder_config["max_duration"] != 6.0:
            raise ValueError("Use the same 16 kHz / 6-second preprocessing as the Hybrid checkpoint.")
        bundle = load_emotion2vec(args.emotion_checkpoint, encoder_config)
        selected = cache.frame.loc[cache.frame["split"].isin(("val", "test"))]
        with AudioSource(args.audio_root) as source:
            for filepath in selected["filepath"]:
                source.locate(filepath)
        print(f"Validated {len(selected)} val/test audio paths. No training or scaler fitting.", flush=True)
        hybrid = HybridPredictor(args.hybrid_checkpoint, args.scaler_dir, args.device)
        output_dir.mkdir(parents=True, exist_ok=True)
        versions = {name: importlib.metadata.version(name)
                    for name in ("torch", "librosa", "praat-parselmouth", "numpy", "scikit-learn")}
        write_json(output_dir / "run_config.json", {
            "python": platform.python_version(), "versions": versions,
            "encoder_config": encoder_config, "source_sha256": source_digest(),
            "hybrid_checkpoint_sha256": file_digest(args.hybrid_checkpoint),
            "emotion_checkpoint_sha256": file_digest(args.emotion_checkpoint),
            "scaler_sha256": {name: file_digest(args.scaler_dir / name)
                              for name in ("mel_scaler.pkl", "temporal_scaler.pkl", "global_scaler.pkl")},
            "checkpoint_validation_metrics": hybrid.checkpoint_validation,
            "alpha_grid": [index / 10 for index in range(11)],
            "tie_break": "validation accuracy, Macro-F1, then larger Hybrid weight",
            "batch_size": args.batch_size, "workers": args.workers,
            "audio_root": str(args.audio_root.resolve()),
            "context": "Exploratory fusion on previously inspected test; no retraining.",
        })
        feature_dir = output_dir / "hybrid_features"
        print("Preparing validation only.", flush=True)
        val_x, val_y, val_frame = cache.split("val")
        ensure_features(val_frame, args.audio_root, feature_dir, workers=args.workers)
        hybrid_val = validate_probabilities(hybrid.predict_rows(val_frame, feature_dir, args.batch_size))
        emotion_val = validate_probabilities(bundle["classifier"].predict_proba(val_x))
        selection, history = select_alpha(val_y, hybrid_val, emotion_val)
        pd.DataFrame(history).to_csv(output_dir / "alpha_search.csv", index=False)
        write_json(output_dir / "selection_locked.json", {
            **selection, "selected_before_test": True,
            "val_sample_digest": metadata_digest(val_frame),
        })
        print(f"Selected alpha_hybrid={selection['alpha_hybrid']:.1f}; "
              f"val accuracy={selection['accuracy']:.4f}. Selection locked.", flush=True)
        export_models(output_dir, args.hybrid_checkpoint, args.scaler_dir,
                      args.emotion_checkpoint, selection, encoder_config)
        print("Preparing test for a single reporting pass.", flush=True)
        test_x, _, test_frame = cache.split("test")
        ensure_features(test_frame, args.audio_root, feature_dir, workers=args.workers)
        hybrid_test = validate_probabilities(hybrid.predict_rows(test_frame, feature_dir, args.batch_size))
        emotion_test = validate_probabilities(bundle["classifier"].predict_proba(test_x))
        rows = []
        for name, val_prob, test_prob in (
            ("hybrid", hybrid_val, hybrid_test),
            ("emotion2vec", emotion_val, emotion_test),
            ("fusion", blend(hybrid_val, emotion_val, selection["alpha_hybrid"]),
             blend(hybrid_test, emotion_test, selection["alpha_hybrid"])),
        ):
            val_metrics = write_evaluation(output_dir / name / "val", val_frame,
                                           val_prob.argmax(axis=1), val_prob)
            test_metrics = write_evaluation(output_dir / name / "test", test_frame,
                                            test_prob.argmax(axis=1), test_prob)
            rows.append({"model": name, "val_accuracy": val_metrics["accuracy"],
                         "val_macro_f1": val_metrics["macro_f1"], **test_metrics})
        table = pd.DataFrame(rows)
        table.to_csv(output_dir / "comparison.csv", index=False)
        print(table.to_string(index=False), flush=True)
        return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=PROJECT_ROOT / "emotion2vec_artifacts.zip")
    parser.add_argument("--audio-root", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--hybrid-checkpoint", type=Path, default=PROJECT_ROOT / "checkpoints/best_model.pth")
    parser.add_argument("--scaler-dir", type=Path, default=PROJECT_ROOT / "checkpoints")
    parser.add_argument("--emotion-checkpoint", type=Path, default=PROJECT_ROOT /
                        "emotion2vec_experiments/artifacts/refinement_20261203/soft_voting/model.joblib")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "artifacts" /
                        datetime.now().strftime("run_%Y%m%d_%H%M%S"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.workers <= 0 or args.batch_size <= 0:
        parser.error("workers and batch-size must be positive")
    run(args)


if __name__ == "__main__":
    main()
