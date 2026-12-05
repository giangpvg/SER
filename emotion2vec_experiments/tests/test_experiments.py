"""Protocol tests: original-only filtering, scaling, and validation-only selection."""

import io
import json
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier

from emotion2vec_baseline.data import embedding_path, metadata_digest
from emotion2vec_experiments import run as runner
from emotion2vec_experiments.common import Candidate, EmbeddingCache, training_mask
from emotion2vec_experiments.mlp.model import ValidationMLP
from emotion2vec_experiments.soft_voting.model import PrefitSoftVoting


@pytest.fixture
def cache(tmp_path):
    directory = tmp_path / "cache"
    directory.mkdir()
    rows = []
    for split, counts in (("train", [5, 5, 5, 5]), ("val", [12, 2, 2, 2]),
                          ("test", [2, 12, 2, 2])):
        for label, (emotion, count) in enumerate(zip(
            ("Angry", "Happy", "Sad", "Neutral"), counts,
        )):
            for index in range(count):
                sample_id = f"{split}_{label}_{index}"
                rows.append({
                    "sample_id": sample_id, "filepath": f"train/{sample_id}.wav",
                    "source_id": sample_id, "split": split, "emotion": emotion,
                    "label": str(label), "augmented": "False",
                })
                path = embedding_path(directory, sample_id)
                path.parent.mkdir(exist_ok=True)
                np.savez(path, sample_id=sample_id,
                         embedding=np.eye(4, dtype=np.float32)[label])
    frame = pd.DataFrame(rows)
    frame.to_csv(directory / "metadata.csv", index=False)
    (directory / "config.json").write_text(json.dumps({
        "metadata_digest": metadata_digest(frame), "model_id": "fake",
        "hub": "hf", "sample_rate": 16000, "max_duration": 6,
    }))
    return directory


def test_zip_cache_matches_folder_without_extracting(cache, tmp_path):
    archive_path = tmp_path / "cache.zip"
    with ZipFile(archive_path, "w") as archive:
        for path in cache.rglob("*"):
            if path.is_file():
                archive.write(path, f"artifacts/embeddings/{path.relative_to(cache).as_posix()}")
    with EmbeddingCache(cache) as folder, EmbeddingCache(archive_path) as zipped:
        expected, labels, _ = folder.split("train")
        actual, zip_labels, _ = zipped.split("train")
        np.testing.assert_array_equal(expected, actual)
        np.testing.assert_array_equal(labels, zip_labels)
    assert not (tmp_path / "artifacts").exists()


def test_original_filter_keeps_original_sources_and_rejects_unknown_flags():
    frame = pd.DataFrame({"augmented": ["False", "True", "0", "yes"]})
    assert training_mask(frame, "originals").tolist() == [True, False, True, False]
    frame.loc[0, "augmented"] = "unknown"
    with pytest.raises(ValueError, match="Unrecognized"):
        training_mask(frame, "originals")


def test_mlp_scaler_fits_train_only_and_restores_validation_checkpoint():
    train_x = np.tile(np.eye(4, dtype=np.float32), (5, 1))
    train_y = np.tile(np.arange(4), 5)
    val_x = train_x + 100
    estimator = ValidationMLP(hidden=(8,), max_epochs=3, patience=2)
    estimator.fit_validation(train_x, train_y, val_x, train_y)
    np.testing.assert_allclose(estimator.scaler_.mean_, train_x.mean(axis=0))
    assert estimator.best_epoch_ in range(1, 4)
    assert estimator.network_.n_iter_ == estimator.best_epoch_
    assert estimator.predict_proba(train_x).shape == (20, 4)


def test_test_is_loaded_only_after_validation_selection_is_locked(cache, tmp_path, monkeypatch):
    output = tmp_path / "run"

    def candidates():
        yield Candidate("predict_angry", DummyClassifier(strategy="constant", constant=0))
        yield Candidate("predict_happy", DummyClassifier(strategy="constant", constant=1))

    monkeypatch.setattr(runner.importlib, "import_module",
                        lambda name: SimpleNamespace(candidates=candidates))
    original = EmbeddingCache.split

    def split(self, name):
        if name == "test":
            locked = json.loads((output / "selection_locked.json").read_text())
            assert locked["methods"]["logistic_tuned"]["candidate"] == "predict_angry"
            assert locked["selected_before_test"] is True
        return original(self, name)

    monkeypatch.setattr(EmbeddingCache, "split", split)
    table = runner.run(cache, output, methods=("logistic_tuned",))
    assert table.iloc[0]["val_accuracy"] > table.iloc[0]["test_accuracy"]
    assert bool(table.iloc[0]["recommended_by_validation"])
    with pytest.raises(FileExistsError):
        runner.run(cache, output, methods=("logistic_tuned",))


def test_weighted_voting_and_legacy_checkpoint_behavior():
    features = np.eye(4)
    labels = np.arange(4)
    angry = DummyClassifier(strategy="constant", constant=0).fit(features, labels)
    happy = DummyClassifier(strategy="constant", constant=1).fit(features, labels)
    weighted = PrefitSoftVoting([angry, happy], ["angry", "happy"], [0.25, 0.75])
    np.testing.assert_allclose(weighted.predict_proba(features)[0], [0.25, 0.75, 0, 0])
    assert (weighted.predict(features) == 1).all()
    del weighted.weights  # Old checkpoints have no weights attribute.
    np.testing.assert_allclose(weighted.predict_proba(features)[0], [0.5, 0.5, 0, 0])
    with pytest.raises(ValueError, match="Voting weights"):
        PrefitSoftVoting([angry, happy], ["angry", "happy"], [-1, 2])


@pytest.mark.parametrize("mismatch", [
    "encoder_config", "sklearn", "train_embedding_sha256", "val_embedding_sha256",
])
def test_previous_run_identity_is_checked_before_loading_checkpoints(tmp_path, mismatch):
    previous = {
        "encoder_config": {"metadata_digest": "old"}, "sklearn": "same-version",
        "train_embedding_sha256": "train", "val_embedding_sha256": "val",
    }
    current = dict(previous)
    current[mismatch] = "changed"
    (tmp_path / "run_config.json").write_text(json.dumps(previous))
    with pytest.raises(ValueError, match=mismatch):
        runner.load_previous(tmp_path, current, None, tmp_path / "new", ())


def test_reuse_keeps_old_models_and_fits_only_new_method(cache, tmp_path, monkeypatch):
    calls = []

    def module(name):
        def candidates():
            calls.append(name)
            yield Candidate("constant", DummyClassifier(strategy="constant", constant=0))
        return SimpleNamespace(candidates=candidates)

    monkeypatch.setattr(runner.importlib, "import_module", module)
    base = tmp_path / "base"
    runner.run(cache, base, methods=("logistic_tuned",))
    calls.clear()
    continued = tmp_path / "continued"
    table = runner.run(cache, continued, methods=("lda_shrinkage",),
                       base_run=base, weighted_voting=True)
    assert calls == ["emotion2vec_experiments.lda_shrinkage.model"]
    assert set(table["method"]) == {"logistic_tuned", "lda_shrinkage", "soft_voting"}
    config = json.loads((continued / "run_config.json").read_text())
    assert config["reused_methods"] == ["logistic_tuned"]
