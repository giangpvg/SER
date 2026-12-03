"""Token shape, train-only normalization, restored checkpoints and split isolation."""

import json
from argparse import Namespace
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from emotion2vec_baseline.data import PROJECT_ROOT, metadata_digest
from hybrid_emotion2vec_concat.model import predict_proba
from hybrid_emotion2vec_transformer import run as runner
from hybrid_emotion2vec_transformer import train as trainer
from hybrid_emotion2vec_transformer.data import CachedPairs
from hybrid_emotion2vec_transformer.model import BranchTransformer
from hybrid_emotion2vec_transformer.predict import load_head
from hybrid_emotion2vec_transformer.train import HeadConfig
from hybrid_emotion2vec_fusion.run import file_digest


def synthetic(count=16):
    generator = np.random.default_rng(42)
    features = tuple(generator.normal(size=(count, size)).astype(np.float32) for size in (288, 1024))
    frame = pd.DataFrame({"sample_id": [str(index) for index in range(count)],
                          "label": np.arange(count) % 4, "augmented": [False, True] * (count // 2)})
    return features, frame["label"].to_numpy().copy(), frame


def test_three_tokens_and_independent_layers_receive_gradients():
    torch.set_num_threads(2)
    model = BranchTransformer(64, 2)
    features, labels, _ = synthetic()
    model.fit_scalers(features)
    tensors = [torch.from_numpy(values) for values in features]
    assert model.branch_tokens(*tensors).shape == (16, 3, 64)
    assert not torch.equal(model.encoder.layers[0].self_attn.in_proj_weight,
                           model.encoder.layers[1].self_attn.in_proj_weight)
    torch.nn.functional.cross_entropy(model(*tensors), torch.from_numpy(labels)).backward()
    for parameter in (model.cls_token, model.type_embedding,
                      model.hybrid_projection[0].weight, model.emotion_projection[0].weight):
        assert parameter.grad is not None and parameter.grad.abs().sum() > 0


def test_best_epoch_restoration_train_scalers_and_scheduler(monkeypatch):
    torch.set_num_threads(2)
    training, validation = synthetic(), synthetic(8)
    states = []
    def score(model, features, device):
        states.append({key: value.detach().clone() for key, value in model.state_dict().items()})
        return np.eye(4)[validation[1] if len(states) == 1 else (validation[1] + 1) % 4]
    monkeypatch.setattr(trainer, "predict_proba", score)
    args = Namespace(device="cpu", epochs=15, batch_size=8, patience=8)
    model, selection, history = trainer.train_candidate(HeadConfig("originals", 64, 1),
                                                       training, validation, args)
    assert selection["best_epoch"] == 1 and len(history) == 9
    assert history[-1]["learning_rate"] < history[0]["learning_rate"]
    assert selection["training_samples"] == 8
    np.testing.assert_allclose(model.hybrid_mean.numpy(), training[0][0][::2].mean(0), atol=1e-6)
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, states[0][name])


def test_checkpoint_roundtrip_and_individual_predictions(tmp_path):
    model = BranchTransformer(64, 2)
    features, _, _ = synthetic(8)
    model.fit_scalers(features)
    expected = predict_proba(model, features)
    args = Namespace(output_dir=tmp_path, feature_run=PROJECT_ROOT /
                     "hybrid_emotion2vec_concat/artifacts/trial_20261203")
    runner.export_model(args, model, {"config": asdict(HeadConfig("all", 64, 2))}, {"max_duration": 6.0})
    restored, _ = load_head(tmp_path / "model")
    np.testing.assert_allclose(predict_proba(restored, features), expected, rtol=1e-5, atol=1e-6)
    individually = np.concatenate([predict_proba(restored, tuple(values[i:i+1] for values in features))
                                   for i in range(8)])
    np.testing.assert_allclose(individually, expected, rtol=1e-5, atol=1e-6)
    with (tmp_path / "model/head.pth").open("ab") as stream:
        stream.write(b"modified")
    with pytest.raises(ValueError, match="digest mismatch"):
        load_head(tmp_path / "model")


def test_cached_pairs_rejects_swapped_rows(tmp_path):
    features, labels, frame = synthetic(8)
    frame["split"] = "train"
    directory = tmp_path / "features"
    directory.mkdir()
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "hybrid.pth").write_bytes(b"backbone")
    (tmp_path / "run_config.json").write_text(json.dumps({"encoder_config": {"key": "same"}}))
    manifest = {"metadata_digest": metadata_digest(frame), "hybrid_inference_batch_size": 1,
                "hybrid_dim": 288, "emotion_dim": 1024,
                "hybrid_checkpoint_sha256": file_digest(model_dir / "hybrid.pth"), "scaler_sha256": {}}
    (directory / "train.json").write_text(json.dumps(manifest))
    np.savez(directory / "train.npz", hybrid=features[0], emotion=features[1], labels=labels,
             sample_ids=frame["sample_id"].to_numpy(dtype=str)[::-1])
    cache = Namespace(config={"key": "same"}, frame=frame)
    with pytest.raises(ValueError, match="row order/labels"):
        CachedPairs(tmp_path, cache).split("train")


def test_test_vectors_are_read_only_after_selection_and_export(tmp_path, monkeypatch):
    output = tmp_path / "run"
    data = synthetic(8)
    class Cache:
        config = {"sample_rate": 16000, "max_duration": 6.0}
        def __init__(self, *args): pass
        def __enter__(self): return self
        def __exit__(self, *args): pass
    class Pairs:
        provenance = {}
        def __init__(self, *args): pass
        def split(self, name):
            if name == "test":
                assert json.loads((output / "selection_locked.json").read_text())["selected_before_test"]
                assert (output / "model/head.pth").is_file()
            return data
    monkeypatch.setattr(runner, "EmbeddingCache", Cache)
    monkeypatch.setattr(runner, "CachedPairs", Pairs)
    monkeypatch.setattr(runner, "select_head", lambda *args: (BranchTransformer(64), {
        "candidate": "test", "accuracy": 0.5, "config": asdict(HeadConfig("all", 64, 1))}))
    args = Namespace(output_dir=output, cache=tmp_path, feature_run=PROJECT_ROOT /
                     "hybrid_emotion2vec_concat/artifacts/trial_20261203", device="cpu",
                     epochs=1, patience=1, batch_size=8)
    assert runner.run(args)["split"].tolist() == ["val", "test"]
