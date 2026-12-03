"""Latent parity, train-only normalization, checkpoint round-trip and test isolation."""

import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from emotion2vec_baseline.data import PROJECT_ROOT, AudioSource
from hybrid_emotion2vec_concat import run as runner
from hybrid_emotion2vec_concat.features import HybridFeatures
from hybrid_emotion2vec_concat.model import ConcatMLP, predict_proba
from hybrid_emotion2vec_concat.predict import load_head
from hybrid_emotion2vec_concat.train import HeadConfig, train_candidate
from hybrid_emotion2vec_fusion.hybrid import extract_features


def test_latent_matches_original_classifier_input_and_backbone_is_frozen():
    torch.set_num_threads(2)
    extractor = HybridFeatures(PROJECT_ROOT / "checkpoints/best_model.pth",
                               PROJECT_ROOT / "checkpoints")
    waveform = (np.sin(np.arange(8000) * 0.08) * 0.1).astype(np.float32)
    arrays = extract_features(waveform)
    captured = []
    handle = extractor.model.classifier.register_forward_pre_hook(
        lambda module, inputs: captured.append(inputs[0].detach().cpu().numpy()))
    original = extractor._predict_batch([arrays])
    handle.remove()
    actual = extractor.encode_arrays(arrays)
    np.testing.assert_allclose(actual, captured[0][0], rtol=1e-6, atol=1e-6)
    with torch.inference_mode():
        probabilities = extractor.model.classifier(torch.from_numpy(actual[None])).softmax(dim=1).numpy()
    np.testing.assert_allclose(probabilities, original, atol=1e-7)
    assert not extractor.model.training
    assert not any(parameter.requires_grad for parameter in extractor.model.parameters())


def synthetic_data(count=32):
    generator = np.random.default_rng(42)
    features = (generator.normal(size=(count, 288)).astype(np.float32),
                generator.normal(size=(count, 1024)).astype(np.float32))
    frame = pd.DataFrame({"augmented": [False] * (count // 2) + [True] * (count - count // 2)})
    return features, np.arange(count) % 4, frame


def test_only_selected_training_rows_fit_scalers_and_best_epoch_is_restored(monkeypatch):
    import hybrid_emotion2vec_concat.train as trainer

    torch.set_num_threads(2)
    training = synthetic_data()
    validation = synthetic_data(8)
    validation[0][0][:] += 100
    # Later validation epochs get worse: the saved model must match epoch one.
    snapshots = []
    def score(model, features, device):
        snapshots.append({key: value.clone() for key, value in model.state_dict().items()})
        return np.eye(4)[validation[1] if len(snapshots) == 1 else (validation[1] + 1) % 4]
    monkeypatch.setattr(trainer, "predict_proba", score)
    args = Namespace(device="cpu", epochs=10, batch_size=16, patience=2)
    model, selected, history = train_candidate(HeadConfig("originals", 64, 0.001),
                                             training, validation, args)
    assert selected["best_epoch"] == 1
    assert selected["training_samples"] == 16
    assert len(history) == 3
    np.testing.assert_allclose(model.hybrid_mean.numpy(), training[0][0][:16].mean(axis=0), atol=1e-6)
    for name, tensor in model.state_dict().items():
        torch.testing.assert_close(tensor, snapshots[0][name])


def test_export_and_reload_preserve_probabilities_and_single_file_batching(tmp_path):
    features, _, _ = synthetic_data(8)
    model = ConcatMLP(64)
    model.fit_scalers(features)
    checkpoint = tmp_path / "original.pth"
    checkpoint.write_bytes(b"placeholder backbone")
    for name in ("mel_scaler.pkl", "temporal_scaler.pkl", "global_scaler.pkl"):
        (tmp_path / name).write_bytes(b"placeholder scaler")
    selection = {"config": {"projection_dim": 64, "dropout": 0.3}}
    args = Namespace(output_dir=tmp_path, hybrid_checkpoint=checkpoint, scaler_dir=tmp_path)
    expected = predict_proba(model, features)
    runner.export_model(args, model, selection, {"max_duration": 6.0})
    restored, _ = load_head(tmp_path / "model")
    np.testing.assert_allclose(predict_proba(restored, features), expected, atol=1e-7)
    individually = np.concatenate([predict_proba(restored, tuple(values[i:i+1] for values in features))
                                   for i in range(len(features[0]))])
    np.testing.assert_allclose(individually, expected, atol=1e-7)


def test_test_pairs_cannot_be_read_before_model_is_locked(tmp_path, monkeypatch):
    output = tmp_path / "run"
    data = synthetic_data(8)
    frame = pd.DataFrame({"sample_id": [str(i) for i in range(8)], "label": data[1],
                          "filepath": [f"train/{i}.wav" for i in range(8)]})
    class Cache:
        config = {"sample_rate": 16000, "max_duration": 6.0}
        def __init__(self, *args): self.frame = frame
        def __enter__(self): return self
        def __exit__(self, *args): pass
    class Pairs:
        def __init__(self, *args): pass
        def split(self, name):
            if name == "test":
                assert json.loads((output / "selection_locked.json").read_text())["selected_before_test"]
                assert (output / "model/head.pth").is_file()
            return data[0], data[1], frame
    monkeypatch.setattr(runner, "EmbeddingCache", Cache)
    monkeypatch.setattr(runner, "HybridFeatures", lambda *args: None)
    monkeypatch.setattr(runner, "FeaturePairs", Pairs)
    monkeypatch.setattr(runner, "select_head", lambda *args: (ConcatMLP(64), {
        "candidate": "test", "accuracy": 0.5, "config": {"projection_dim": 64, "dropout": 0.3}}))
    monkeypatch.setattr(AudioSource, "locate", lambda *args: None)
    args = Namespace(output_dir=output, cache=tmp_path, audio_root=tmp_path,
                     hybrid_checkpoint=PROJECT_ROOT / "checkpoints/best_model.pth",
                     scaler_dir=PROJECT_ROOT / "checkpoints", device="cpu", epochs=1,
                     patience=1, batch_size=8, reuse_features=None)
    table = runner.run(args)
    assert table["split"].tolist() == ["val", "test"]
