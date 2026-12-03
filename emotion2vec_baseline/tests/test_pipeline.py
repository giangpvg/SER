"""Offline regression tests; encoder doubles are not SER performance benchmarks."""

import io
import json
import sys
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from emotion2vec_baseline import predict
from emotion2vec_baseline.classifier import load_classifier, predict_probabilities
from emotion2vec_baseline.data import (
    LABEL_MAP,
    AudioSource,
    embedding_path,
    load_cache,
    load_split,
    metadata_digest,
    prepare_audio,
    read_metadata,
)
from emotion2vec_baseline.encoder import Emotion2VecEncoder, parse_embedding
from emotion2vec_baseline.evaluate import evaluate
from emotion2vec_baseline.extract import extract_embeddings
from emotion2vec_baseline.train import train_classifier


def metadata_row(sample_id, split="train", emotion="Angry"):
    return {
        "sample_id": sample_id,
        "filepath": f"train/{sample_id}.wav",
        "source_id": sample_id,
        "split": split,
        "emotion": emotion,
        "label": str(LABEL_MAP[emotion]),
        "augmented": "False",
        "gender": "Female",
        "region": "mien_bac",
    }


def wav_bytes(sample_rate=16000, stereo=False):
    samples = 0.2 * np.sin(2 * np.pi * 220 * np.arange(sample_rate) / sample_rate)
    if stereo:
        samples = np.column_stack((samples, samples * 0.5))
    output = io.BytesIO()
    sf.write(output, samples, sample_rate, format="WAV", subtype="FLOAT")
    return output.getvalue()


@pytest.fixture
def cached_data(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    rng = np.random.default_rng(42)
    rows = []
    vectors = {}
    for split, count in (("train", 8), ("val", 3), ("test", 3)):
        for emotion, label in LABEL_MAP.items():
            for index in range(count):
                sample_id = f"{split}_{label}_{index}"
                rows.append(metadata_row(sample_id, split, emotion))
                vectors[sample_id] = (
                    np.eye(4)[label] * 5 + rng.normal(0, 0.05, 4)
                ).astype(np.float32)
    frame = pd.DataFrame(rows)
    frame.to_csv(cache / "metadata.csv", index=False)
    config = {
        "format_version": 1,
        "model_id": "test-encoder",
        "hub": "hf",
        "sample_rate": 16000,
        "max_duration": 6.0,
        "metadata_digest": metadata_digest(frame),
    }
    (cache / "config.json").write_text(json.dumps(config))
    for row in frame.itertuples(index=False):
        # Training must succeed without access to test embeddings.
        if row.split != "test":
            path = embedding_path(cache, row.sample_id)
            path.parent.mkdir(exist_ok=True)
            np.savez(path, sample_id=row.sample_id, embedding=vectors[row.sample_id])
    return cache, frame, vectors


def test_training_does_not_read_test_and_scaler_uses_train_only(cached_data, tmp_path):
    cache, frame, vectors = cached_data
    bundle = train_classifier(cache, tmp_path / "run", c_values=[0.01, 1.0])
    train_vectors = np.stack(
        [vectors[sid] for sid in frame.loc[frame.split == "train", "sample_id"]]
    )
    np.testing.assert_allclose(
        bundle["classifier"][0].mean_, train_vectors.mean(axis=0), rtol=1e-6
    )
    loaded = load_classifier(tmp_path / "run/classifier.joblib")
    np.testing.assert_allclose(
        predict_probabilities(bundle, train_vectors),
        predict_probabilities(loaded, train_vectors),
    )


def test_train_evaluate_predict_roundtrip(cached_data, tmp_path, monkeypatch):
    cache, frame, vectors = cached_data
    run = tmp_path / "run"
    train_classifier(cache, run, c_values=[0.1])
    for row in frame.loc[frame.split == "test"].itertuples(index=False):
        np.savez(
            embedding_path(cache, row.sample_id),
            sample_id=row.sample_id,
            embedding=vectors[row.sample_id],
        )
    metrics = evaluate(cache, run / "classifier.joblib", run / "test")
    assert metrics["accuracy"] == 1.0
    assert metrics["n_samples"] == 12
    predictions = pd.read_csv(run / "test/predictions.csv")
    np.testing.assert_allclose(predictions.filter(like="prob_").sum(axis=1), 1.0)
    assert (run / "test/confusion_matrix.csv").is_file()
    assert (run / "test/subgroup_metrics.csv").is_file()

    class FakeEncoder:
        def __init__(self, model_id, hub, device):
            assert model_id == "test-encoder"

        def encode(self, waveform):
            assert waveform.ndim == 1 and len(waveform) == 16000
            return vectors["test_0_0"]

    monkeypatch.setattr(predict, "Emotion2VecEncoder", FakeEncoder)
    wav_path = tmp_path / "sample.wav"
    wav_path.write_bytes(wav_bytes())
    result = predict.predict_emotion(wav_path, run / "classifier.joblib")
    assert result["emotion"] == "Angry"
    assert list(result["probabilities"]) == list(LABEL_MAP)


@pytest.mark.parametrize("problem", ["leakage", "duplicate", "label", "augmented_test"])
def test_metadata_rejects_invalid_protocols(tmp_path, problem):
    rows = [metadata_row("one"), metadata_row("two", "test")]
    if problem == "leakage":
        rows[1]["source_id"] = "one"
    elif problem == "duplicate":
        rows[1]["sample_id"] = "one"
    elif problem == "label":
        rows[0]["label"] = "2"
    else:
        rows[1]["augmented"] = "True"
    path = tmp_path / "metadata.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    with pytest.raises(ValueError):
        read_metadata(path)


def test_metadata_tampering_is_detected(cached_data):
    cache, _, _ = cached_data
    frame = pd.read_csv(cache / "metadata.csv")
    frame.loc[0, "gender"] = "Male"
    frame.to_csv(cache / "metadata.csv", index=False)
    with pytest.raises(ValueError, match="metadata changed"):
        load_cache(cache)


def test_zip_and_folder_audio_are_identical(tmp_path):
    raw = wav_bytes(stereo=True)
    (tmp_path / "data").mkdir()
    with ZipFile(tmp_path / "data/train.zip", "w") as archive:
        archive.writestr("train/sample.wav", raw)
    with AudioSource(tmp_path) as source:
        zipped = source.read("train/sample.wav")
        (tmp_path / "train").mkdir()
        (tmp_path / "train/sample.wav").write_bytes(raw)
        local = source.read("train/sample.wav")
        np.testing.assert_array_equal(zipped, local)
        assert local.ndim == 1 and abs(local.mean()) < 1e-6
        with pytest.raises(ValueError, match="relative"):
            source.locate("../escape.wav")
        with pytest.raises(FileNotFoundError):
            source.locate("train/missing.wav")


def test_audio_in_data_subdirectory_and_explicit_audio_root(tmp_path):
    relative_path = "train/Female/mien_bac/Angry/aug_sample.wav"
    local = tmp_path / "data" / relative_path
    local.parent.mkdir(parents=True)
    local.write_bytes(wav_bytes(stereo=True))
    with AudioSource(tmp_path) as default, AudioSource(tmp_path / "data") as explicit:
        assert default.locate(relative_path) == local
        assert explicit.locate(relative_path) == local
        np.testing.assert_array_equal(
            default.read(relative_path), explicit.read(relative_path)
        )
        with pytest.raises(FileNotFoundError, match="Checked WAV paths") as error:
            default.locate("train/missing.wav")
        assert str((tmp_path / "data/train/missing.wav").resolve()) in str(error.value)

    # Both extracted layouts take precedence over ZIPs; root/train wins ties.
    with ZipFile(tmp_path / "data/train.zip", "w") as archive:
        archive.writestr(relative_path, wav_bytes())
    with AudioSource(tmp_path) as source:
        assert source.locate(relative_path) == local
        direct = tmp_path / relative_path
        direct.parent.mkdir(parents=True)
        direct.write_bytes(wav_bytes())
        assert source.locate(relative_path) == direct


@pytest.mark.parametrize("present", [None, "config.json", "metadata.csv"])
def test_uninitialized_cache_explains_extraction_prerequisite(tmp_path, present):
    if present:
        (tmp_path / present).write_text("")
    with pytest.raises(
        FileNotFoundError, match="Run python -m emotion2vec_baseline.extract"
    ):
        load_cache(tmp_path)


def test_resampling_and_duration_limit():
    waveform = prepare_audio(io.BytesIO(wav_bytes(sample_rate=8000)), max_duration=0.5)
    assert waveform.shape == (8000,)
    assert waveform.dtype == np.float32


def test_embedding_api_uses_features_instead_of_scores():
    vector = np.arange(16, dtype=np.float32)
    np.testing.assert_array_equal(
        parse_embedding([{"feats": vector[None], "scores": [0.1] * 9}]), vector
    )
    for result in (
        [{"scores": [0.1] * 9}],
        [{"feats": np.ones((3, 16))}],
        [{"feats": [np.nan]}],
    ):
        with pytest.raises(ValueError):
            parse_embedding(result)


def test_funasr_adapter_freezes_encoder_and_requests_embeddings(monkeypatch):
    import torch

    class FakeAutoModel:
        def __init__(self, **kwargs):
            assert kwargs["hub"] == "hf"
            self.model = torch.nn.Linear(2, 2)

        def generate(self, **kwargs):
            assert not self.model.training
            assert not any(
                parameter.requires_grad for parameter in self.model.parameters()
            )
            assert not torch.is_grad_enabled()
            assert (
                kwargs["granularity"] == "utterance"
                and kwargs["extract_embedding"] is True
            )
            return [{"feats": np.ones(16), "scores": [0.1] * 9}]

    monkeypatch.setitem(sys.modules, "funasr", SimpleNamespace(AutoModel=FakeAutoModel))
    assert Emotion2VecEncoder().encode(np.zeros(16000)).shape == (16,)


def test_extraction_resumes_without_recomputing(tmp_path):
    frame = pd.DataFrame([metadata_row("sample")])

    class FakeSource:
        def read(self, path, max_duration):
            return np.zeros(16000, dtype=np.float32)

    class CountingEncoder:
        calls = 0

        def encode(self, waveform):
            self.calls += 1
            return np.ones(8, dtype=np.float32)

    encoder = CountingEncoder()
    for _ in range(2):
        assert extract_embeddings(frame, FakeSource(), tmp_path, encoder) == 8
    assert encoder.calls == 1


def test_dimension_mismatch_is_rejected(cached_data, tmp_path):
    cache, frame, _ = cached_data
    bundle = train_classifier(cache, tmp_path / "run", c_values=[0.1])
    with pytest.raises(ValueError, match="dimension"):
        predict_probabilities(bundle, np.ones((1, 5)))
    with pytest.raises(FileNotFoundError):
        load_split(cache, frame, "test")
