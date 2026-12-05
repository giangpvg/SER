"""Select a three-token Transformer on validation, then report its test metrics."""

import argparse
import platform
import shutil
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from emotion2vec_baseline.classifier import LABEL_NAMES
from emotion2vec_baseline.data import PROJECT_ROOT, metadata_digest
from emotion2vec_experiments.common import EmbeddingCache, selection_key, write_evaluation, write_json
from hybrid_emotion2vec_concat.model import predict_proba
from hybrid_emotion2vec_fusion.run import file_digest
from hybrid_emotion2vec_transformer.data import CachedPairs
from hybrid_emotion2vec_transformer.train import candidates, train_candidate


def source_manifest():
    sources = {}
    for name in ("src", "emotion2vec_baseline", "emotion2vec_experiments",
                 "hybrid_emotion2vec_fusion", "hybrid_emotion2vec_concat", "hybrid_emotion2vec_transformer"):
        for path in sorted((PROJECT_ROOT / name).rglob("*.py")):
            if "artifacts" not in path.parts:
                sources[path.relative_to(PROJECT_ROOT).as_posix()] = file_digest(path)
    return sources


def export_model(args, model, selection, encoder_config):
    directory = args.output_dir / "model"
    directory.mkdir()
    for name in ("hybrid.pth", "mel_scaler.pkl", "temporal_scaler.pkl", "global_scaler.pkl"):
        shutil.copy2(args.feature_run / "model" / name, directory / name)
    torch.save({"state_dict": {key: value.cpu() for key, value in model.state_dict().items()},
                "config": selection["config"]}, directory / "head.pth")
    write_json(directory / "transformer.json", {
        "format_version": 1, "architecture": "three_token_transformer", "label_names": LABEL_NAMES,
        "encoder_config": encoder_config, "head_config": selection["config"], "selection": selection,
        "hybrid_inference_batch_size": 1, "token_order": ["CLS", "Hybrid", "Emotion2Vec"],
        "sha256": {path.name: file_digest(path) for path in sorted(directory.iterdir())},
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
        pairs = CachedPairs(args.feature_run, cache)
        training, validation = pairs.split("train"), pairs.split("val")
        args.output_dir.mkdir(parents=True, exist_ok=True)
        write_json(args.output_dir / "run_config.json", {
            "python": platform.python_version(), "torch": torch.__version__,
            "source_files_sha256": source_manifest(), "encoder_config": cache.config,
            "feature_run": str(args.feature_run.resolve()), "cache": str(args.cache.resolve()),
            "train_val_provenance": pairs.provenance,
            "candidates": [asdict(config) for config in candidates()],
            "max_epochs": args.epochs, "early_stopping_patience": args.patience,
            "batch_size": args.batch_size, "device": args.device,
            "scheduler": {"type": "ReduceLROnPlateau", "metric": "val_accuracy", "factor": 0.5,
                          "patience": 5, "min_lr": 0.000003, "threshold": 0.0},
            "selection": "Validation accuracy, Macro-F1, then earlier candidate/epoch.",
            "context": "Exploratory comparison on previously inspected test. Both backbones frozen; "
                       "train-only normalization/projections/Transformer/classifier; one seed 42. "
                       "This run changes both the fusion head and optimization recipe vs concat.",
        })
        model, selection = select_head(training, validation, args)
        write_json(args.output_dir / "selection_locked.json", {
            **selection, "selected_before_test": True,
            "val_sample_digest": metadata_digest(validation[2]),
        })
        export_model(args, model, selection, cache.config)
        print(f"Locked {selection['candidate']}: val={selection['accuracy']:.4f}. "
              "Now reading test vectors for the selected head.", flush=True)
        test = pairs.split("test")
        write_json(args.output_dir / "feature_provenance.json", pairs.provenance)
        rows = []
        for name, (features, _, frame) in (("val", validation), ("test", test)):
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
    parser.add_argument("--feature-run", type=Path, default=PROJECT_ROOT /
                        "hybrid_emotion2vec_concat/artifacts/trial_20261203")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "artifacts" /
                        datetime.now().strftime("run_%Y%m%d_%H%M%S"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--patience", type=int, default=30)
    args = parser.parse_args()
    if min(args.batch_size, args.epochs, args.patience) <= 0:
        parser.error("batch-size, epochs and patience must be positive")
    run(args)


if __name__ == "__main__":
    main()
