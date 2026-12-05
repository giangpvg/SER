"""Fusion correctness, original preprocessing parity, and validation-only selection."""

import json
from argparse import Namespace
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from emotion2vec_baseline.data import AudioSource, PROJECT_ROOT, prepare_audio
from hybrid_emotion2vec_fusion import run as runner
from hybrid_emotion2vec_fusion.fusion import blend, select_alpha
from hybrid_emotion2vec_fusion.hybrid import HybridPredictor, extract_features


def test_blend_matches_example_and_endpoints():
    hybrid = np.array([[0.4, 0.35, 0.15, 0.1]])
    emotion = np.array([[0.15, 0.65, 0.1, 0.1]])
    np.testing.assert_allclose(blend(hybrid, emotion, 0.6), [[0.3, 0.47, 0.13, 0.1]])
    np.testing.assert_allclose(blend(hybrid, emotion, 1), hybrid)
    np.testing.assert_allclose(blend(hybrid, emotion, 0), emotion)


@pytest.mark.parametrize("bad", [
    [[0.5, 0.5]], [[0.2, 0.2, 0.2, 0.2]], [[-0.1, 0.5, 0.5, 0.1]],
    [[float("nan"), 0, 0, 1]],
])
def test_invalid_probabilities_are_rejected(bad):
    with pytest.raises(ValueError):
        blend(bad, [[0.25] * 4], 0.5)


def test_weight_selection_prefers_hybrid_when_predictions_tie():
    probabilities = np.eye(4)
    selected, history = select_alpha(np.arange(4), probabilities, probabilities)
    assert selected["alpha_hybrid"] == 1
    assert len(history) == 11


def test_original_hybrid_preprocessing_and_inference_are_preserved(tmp_path):
    import torch
    from predict import prepare_input

    torch.set_num_threads(2)
    time = np.arange(16000) / 16000
    waveform = (0.1 * np.sin(2 * np.pi * 220 * time)).astype(np.float32)
    audio = tmp_path / "sample.wav"
    sf.write(audio, waveform, 16000, subtype="PCM_16")
    predictor = HybridPredictor(PROJECT_ROOT / "checkpoints/best_model.pth",
                                PROJECT_ROOT / "checkpoints")
    scalers = dict(zip(("mel", "temporal", "global"), predictor.scalers))
    original = prepare_input(audio, scalers)
    waveform = prepare_audio(audio)
    arrays = extract_features(waveform)
    for actual, key in zip(arrays, ("raw_mel", "raw_temporal", "raw_global")):
        np.testing.assert_allclose(actual, original[key], rtol=1e-6, atol=1e-6)
    with torch.inference_mode():
        logits = predictor.model(original["mel_tensor"], original["temporal_tensor"],
                                 original["global_tensor"], original["lengths"], original["mask"])
        expected = torch.softmax(logits, dim=1).numpy()
    np.testing.assert_allclose(predictor._predict_batch([arrays]), expected)


def test_test_audio_is_not_processed_until_weight_is_locked(tmp_path, monkeypatch):
    output = tmp_path / "run"
    frame = pd.DataFrame({
        "sample_id": ["a", "b", "c", "d"], "filepath": [f"train/{i}.wav" for i in range(4)],
        "label": ["0", "1", "2", "3"], "split": ["val"] * 4,
    })
    probabilities = np.eye(4) * 0.8 + 0.05

    class FakeCache:
        config = {"sample_rate": 16000, "max_duration": 6.0}

        def __init__(self, path):
            self.frame = frame

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def split(self, split):
            if split == "test":
                locked = json.loads((output / "selection_locked.json").read_text())
                assert locked["selected_before_test"] is True
                assert locked["alpha_hybrid"] == 1
            selected = frame.copy()
            selected["split"] = split
            return probabilities, np.arange(4), selected

    class FakeHybrid:
        checkpoint_validation = {}

        def __init__(self, *args):
            pass

        def predict_rows(self, selected, *args):
            if selected.iloc[0]["split"] == "test":
                # Test now favors Emotion2Vec; it must not change selected alpha.
                return probabilities[:, ::-1]
            return probabilities

    class FakeHead:
        def predict_proba(self, values):
            return values

    def ensure(selected, *args, **kwargs):
        if selected.iloc[0]["split"] == "test":
            assert (output / "selection_locked.json").is_file()

    checkpoint = tmp_path / "hybrid.pth"
    checkpoint.write_bytes(b"fake checkpoint")
    emotion = tmp_path / "emotion.joblib"
    emotion.write_bytes(b"fake head")
    for name in ("mel_scaler.pkl", "temporal_scaler.pkl", "global_scaler.pkl"):
        (tmp_path / name).write_bytes(b"fake scaler")
    monkeypatch.setattr(runner, "EmbeddingCache", FakeCache)
    monkeypatch.setattr(runner, "HybridPredictor", FakeHybrid)
    monkeypatch.setattr(runner, "load_emotion2vec", lambda *args: {"classifier": FakeHead()})
    monkeypatch.setattr(runner, "ensure_features", ensure)
    monkeypatch.setattr(AudioSource, "locate", lambda self, path: tmp_path / path)
    monkeypatch.setattr(runner.importlib.metadata, "version", lambda name: "test")
    args = Namespace(output_dir=output, cache=tmp_path, audio_root=tmp_path,
                     emotion_checkpoint=emotion, hybrid_checkpoint=checkpoint,
                     scaler_dir=tmp_path, device="cpu", workers=1, batch_size=16)
    table = runner.run(args)
    assert json.loads((output / "model/fusion.json").read_text())["alpha_hybrid"] == 1
    assert table.loc[table["model"] == "fusion", "accuracy"].iloc[0] == 0
    assert table.loc[table["model"] == "emotion2vec", "accuracy"].iloc[0] == 1
