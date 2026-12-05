"""Run separate classifier experiments, select on validation, then evaluate test."""

import argparse
import hashlib
import importlib
import itertools
import json
import platform
import shutil
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits

from emotion2vec_baseline.classifier import LABELS, compute_metrics
from emotion2vec_baseline.data import DEFAULT_CACHE, PROJECT_ROOT
from emotion2vec_experiments.common import (
    EmbeddingCache, selection_key, training_mask, write_evaluation, write_json,
)
from emotion2vec_experiments.soft_voting.model import PrefitSoftVoting

METHODS = (
    "logistic_tuned", "knn_cosine", "svm_rbf", "extra_trees", "mlp",
    "lda_shrinkage", "pca_svm", "hist_boosting",
)


def tune_method(method, train, validation, output_dir):
    module = importlib.import_module(f"emotion2vec_experiments.{method}.model")
    train_x, train_y, train_frame = train
    val_x, val_y, val_frame = validation
    directory = output_dir / method
    directory.mkdir(parents=True, exist_ok=True)
    best, best_key, history = None, (-1.0, -1.0), []
    for candidate in module.candidates():
        mask = training_mask(train_frame, candidate.train_policy)
        if set(train_y[mask]) != set(LABELS):
            raise ValueError("Training subset must contain all four labels.")
        print(f"[{method}] {candidate.name} ({mask.sum()} train)", flush=True)
        started = time.monotonic()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            if hasattr(candidate.estimator, "fit_validation"):
                candidate.estimator.fit_validation(train_x[mask], train_y[mask], val_x, val_y)
            else:
                candidate.estimator.fit(train_x[mask], train_y[mask])
        metrics = compute_metrics(val_y, candidate.estimator.predict(val_x))
        record = {
            "candidate": candidate.name, "train_policy": candidate.train_policy,
            "n_train": int(mask.sum()), "seconds": time.monotonic() - started,
            "warnings": " | ".join(str(w.message) for w in caught), **metrics,
        }
        history.append(record)
        pd.DataFrame(history).to_csv(directory / "validation_search.csv", index=False)
        print(f"  val_acc={metrics['accuracy']:.4f} macro_f1={metrics['macro_f1']:.4f} "
              f"time={record['seconds']:.1f}s", flush=True)
        if selection_key(metrics) > best_key:
            best_key = selection_key(metrics)
            best = {"method": method, "selection": record, "classifier": candidate.estimator}
            joblib.dump(best, directory / "model.joblib", compress=3)
    estimator = best["classifier"]
    best["train_metrics"] = compute_metrics(train_y, estimator.predict(train_x))
    write_evaluation(directory / "val", val_frame, estimator.predict(val_x))
    if hasattr(estimator, "history_"):
        pd.DataFrame(estimator.history_).to_csv(directory / "epoch_history.csv", index=False)
    write_json(directory / "selection.json", best["selection"])
    return best


def voting_combinations(eligible, weighted):
    for count in range(2, len(eligible) + 1):
        for components in itertools.combinations(eligible, count):
            yield components, None
            if weighted and count == 2:
                yield components, [0.25, 0.75]
                yield components, [0.75, 0.25]


def tune_ensemble(bundles, validation, output_dir, weighted=False):
    val_x, val_y, val_frame = validation
    eligible = [bundle for bundle in bundles
                if hasattr(bundle["classifier"], "predict_proba")]
    if len(eligible) < 2:
        return None
    directory = output_dir / "soft_voting"
    directory.mkdir(parents=True, exist_ok=True)
    probabilities = {b["method"]: b["classifier"].predict_proba(val_x) for b in eligible}
    best, best_key, history = None, (-1.0, -1.0), []
    for components, weights in voting_combinations(eligible, weighted):
        names = [bundle["method"] for bundle in components]
        predictions = np.average(
            [probabilities[name] for name in names], axis=0, weights=weights,
        ).argmax(axis=1)
        metrics = compute_metrics(val_y, predictions)
        name = "+".join(names)
        if weights is not None:
            name += f";weights={weights}"
        record = {"candidate": name, "weights": weights, **metrics}
        history.append(record)
        if selection_key(metrics) > best_key:
            best_key = selection_key(metrics)
            best = {
                "method": "soft_voting", "selection": record,
                "classifier": PrefitSoftVoting(
                    [bundle["classifier"] for bundle in components], names, weights,
                ),
            }
    pd.DataFrame(history).to_csv(directory / "validation_search.csv", index=False)
    joblib.dump(best, directory / "model.joblib", compress=3)
    write_json(directory / "selection.json", best["selection"])
    write_evaluation(directory / "val", val_frame, best["classifier"].predict(val_x))
    print(f"[soft_voting] {best['selection']}", flush=True)
    return best


def source_digest():
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.rglob("*.py")):
        if "artifacts" not in path.parts:
            digest.update(path.relative_to(Path(__file__).parent).as_posix().encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def load_previous(base_run, current_config, validation, output_dir, new_methods):
    """Reuse trusted local checkpoints only after verifying data and library identity."""
    base_run = Path(base_run)
    previous = json.loads((base_run / "run_config.json").read_text())
    for key in ("encoder_config", "sklearn", "train_embedding_sha256", "val_embedding_sha256"):
        if previous[key] != current_config[key]:
            raise ValueError(f"Previous run differs in {key}; do not reuse its models.")
    locked = json.loads((base_run / "selection_locked.json").read_text())
    bundles = []
    for method in locked["methods"]:
        if method == "soft_voting" or method in new_methods:
            continue
        if method not in METHODS:
            raise ValueError(f"Unknown previous method: {method}")
        bundle = joblib.load(base_run / method / "model.joblib")
        metrics = compute_metrics(validation[1], bundle["classifier"].predict(validation[0]))
        if selection_key(metrics) != selection_key(bundle["selection"]):
            raise ValueError(f"Previous validation predictions changed for {method}.")
        bundle["reused_from"] = str(base_run.resolve())
        directory = output_dir / method
        directory.mkdir(parents=True, exist_ok=True)
        write_json(directory / "selection.json", bundle["selection"])
        for name in ("validation_search.csv", "epoch_history.csv"):
            source = base_run / method / name
            if source.is_file():
                shutil.copy2(source, directory / name)
        write_evaluation(directory / "val", validation[2], bundle["classifier"].predict(validation[0]))
        bundles.append(bundle)
    return bundles


def run(cache_path, output_dir, methods=METHODS, base_run=None, weighted_voting=False):
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Use a new output directory; refusing to overwrite {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    with EmbeddingCache(cache_path) as cache, threadpool_limits(limits=2):
        print("Loading train and val embeddings; test is deferred.", flush=True)
        train, validation = cache.split("train"), cache.split("val")
        for split in (train, validation):
            if set(split[1]) != set(LABELS):
                raise ValueError("Train and validation must contain all four labels.")
        run_config = {
            "cache_path": str(Path(cache_path).resolve()), "encoder_config": cache.config,
            "selection_metric": "validation accuracy, then validation Macro-F1",
            "methods": list(methods), "seed": 42, "threads": 2,
            "python": platform.python_version(), "sklearn": sklearn.__version__,
            "numpy": np.__version__, "source_sha256": source_digest(),
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "train_embedding_sha256": hashlib.sha256(train[0].tobytes()).hexdigest(),
            "val_embedding_sha256": hashlib.sha256(validation[0].tobytes()).hexdigest(),
            "base_run": str(Path(base_run).resolve()) if base_run is not None else None,
            "weighted_voting": weighted_voting,
            "evaluation_context": "Exploratory continuation; historical test results have been seen.",
        }
        bundles = []
        if base_run is not None:
            bundles = load_previous(base_run, run_config, validation, output_dir, methods)
        run_config["reused_methods"] = [bundle["method"] for bundle in bundles]
        write_json(output_dir / "run_config.json", run_config)
        bundles.extend(tune_method(method, train, validation, output_dir) for method in methods)
        ensemble = tune_ensemble(bundles, validation, output_dir, weighted_voting)
        if ensemble is not None:
            bundles.append(ensemble)
        # Freeze all settings and the final recommendation BEFORE loading test vectors.
        recommended = max(bundles, key=lambda b: selection_key(b["selection"]))["method"]
        write_json(output_dir / "selection_locked.json", {
            "recommended_method": recommended,
            "selected_before_test": True,
            "methods": {b["method"]: b["selection"] for b in bundles},
        })
        print(f"Selection locked: {recommended}. Loading test once for reporting.", flush=True)
        test_x, _, test_frame = cache.split("test")
        rows = []
        for bundle in bundles:
            method, estimator = bundle["method"], bundle["classifier"]
            probabilities = estimator.predict_proba(test_x) if hasattr(estimator, "predict_proba") else None
            metrics = write_evaluation(output_dir / method / "test", test_frame,
                                       estimator.predict(test_x), probabilities)
            row = {
                "method": method, "recommended_by_validation": method == recommended,
                "val_accuracy": bundle["selection"]["accuracy"],
                "val_macro_f1": bundle["selection"]["macro_f1"],
                **{f"test_{key}": value for key, value in metrics.items()},
            }
            rows.append(row)
            bundle.update({"encoder_config": cache.config, "embedding_dim": train[0].shape[1]})
            joblib.dump(bundle, output_dir / method / "model.joblib", compress=3)
        table = pd.DataFrame(rows).sort_values(
            ["val_accuracy", "val_macro_f1"], ascending=False, kind="stable",
        )
        table.to_csv(output_dir / "comparison.csv", index=False)
        print(table.to_string(index=False), flush=True)
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_cache = DEFAULT_CACHE if DEFAULT_CACHE.is_dir() else PROJECT_ROOT / "emotion2vec_artifacts.zip"
    parser.add_argument("--cache", type=Path, default=default_cache,
                        help="Embedding folder or exported emotion2vec_artifacts.zip")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "artifacts" /
                        datetime.now().strftime("run_%Y%m%d_%H%M%S"))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--base-run", type=Path,
                        help="Reuse trusted checkpoints on exactly the same cache/library")
    parser.add_argument("--weighted-voting", action="store_true",
                        help="Also test 25/75 and 75/25 probability blends on validation")
    args = parser.parse_args()
    run(args.cache, args.output_dir, tuple(dict.fromkeys(args.methods)),
        args.base_run, args.weighted_voting)


if __name__ == "__main__":
    main()
