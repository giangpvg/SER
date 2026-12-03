"""Reuse aligned frozen vectors, validating IDs, labels and backbone provenance."""

import json

import numpy as np

from emotion2vec_baseline.data import metadata_digest
from hybrid_emotion2vec_fusion.run import file_digest


class CachedPairs:
    def __init__(self, feature_run, cache):
        self.run_dir, self.cache = feature_run, cache
        self.config = json.loads((feature_run / "run_config.json").read_text())
        if self.config["encoder_config"] != cache.config:
            raise ValueError("Paired features and Emotion2Vec metadata configurations differ.")
        self.model_dir = feature_run / "model"
        self.provenance = {}

    def split(self, name):
        frame = self.cache.frame.loc[self.cache.frame["split"] == name].reset_index(drop=True)
        path = self.run_dir / "features" / f"{name}.npz"
        manifest = json.loads(path.with_suffix(".json").read_text())
        if (manifest["metadata_digest"] != metadata_digest(frame)
                or manifest["hybrid_inference_batch_size"] != 1
                or manifest["hybrid_dim"] != 288 or manifest["emotion_dim"] != 1024):
            raise ValueError(f"Feature metadata/dimensions/preprocessing mismatch: {name}.")
        if manifest["hybrid_checkpoint_sha256"] != file_digest(self.model_dir / "hybrid.pth"):
            raise ValueError("Hybrid checkpoint does not match cached vectors.")
        for filename, expected in manifest["scaler_sha256"].items():
            if file_digest(self.model_dir / filename) != expected:
                raise ValueError(f"Scaler does not match cached vectors: {filename}.")
        with np.load(path, allow_pickle=False) as saved:
            if (not np.array_equal(saved["sample_ids"], frame["sample_id"].to_numpy(dtype=str))
                    or not np.array_equal(saved["labels"], frame["label"].to_numpy(dtype=int))):
                raise ValueError(f"Paired feature row order/labels mismatch: {name}.")
            features = saved["hybrid"].astype(np.float32), saved["emotion"].astype(np.float32)
        for values, width in zip(features, (288, 1024)):
            if values.shape != (len(frame), width) or not len(frame) or not np.isfinite(values).all():
                raise ValueError(f"Invalid {name} feature arrays.")
        self.provenance[name] = {"vectors_sha256": file_digest(path), "manifest": manifest}
        return features, frame["label"].to_numpy(dtype=int), frame
