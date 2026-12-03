"""Aligned feature pairs; Hybrid always runs one utterance at a time."""

import json
from pathlib import Path

import numpy as np
import torch

from emotion2vec_baseline.data import metadata_digest
from emotion2vec_experiments.common import write_json
from hybrid_emotion2vec_fusion.hybrid import (
    HybridPredictor, ensure_features, extract_features, feature_path, read_features,
)
from hybrid_emotion2vec_fusion.run import file_digest


class HybridFeatures(HybridPredictor):
    """Reuse the trained branch LayerNorms, discarding only the old classifier."""

    def __init__(self, checkpoint, scaler_dir, device="cpu"):
        super().__init__(checkpoint, scaler_dir, device)
        self.model.requires_grad_(False)

    def encode_arrays(self, arrays):
        from src.dataset import collate_fn

        batch = collate_fn([self._scaled(arrays)])
        mel = batch["mel"].to(self.device)
        temporal = batch["temporal"].to(self.device)
        global_feat = batch["global_feat"].to(self.device)
        lengths, mask = batch["lengths"], batch["mask"].to(self.device)
        with torch.inference_mode():
            spectral = self.model.norm1(self.model.branch1(mel, lengths, mask))
            acoustic = self.model.norm2(self.model.branch2(temporal, global_feat, lengths, mask))
            vector = torch.cat((spectral, acoustic), dim=1)[0].cpu().numpy()
        if vector.shape != (288,) or not np.isfinite(vector).all():
            raise ValueError("Expected a finite 288-dimensional Hybrid vector.")
        return vector

    def encode_waveform(self, waveform):
        return self.encode_arrays(extract_features(waveform))


class FeaturePairs:
    def __init__(self, args, cache, hybrid):
        self.args, self.cache, self.hybrid = args, cache, hybrid
        self.directory = args.output_dir / "features"
        self.directory.mkdir(parents=True)
        self.reuse = args.reuse_features
        if self.reuse is not None:
            # Only reuse raw acoustic arrays from the verified preceding experiment.
            manifest = json.loads((self.reuse.parent / "run_config.json").read_text())
            if manifest["encoder_config"] != cache.config:
                raise ValueError("Raw feature cache preprocessing does not match.")
            from hybrid_emotion2vec_fusion.run import source_digest
            if manifest["source_sha256"] != source_digest():
                raise ValueError("Raw feature extractor source changed; omit --reuse-features.")

    def split(self, name):
        emotion, labels, frame = self.cache.split(name)
        if emotion.shape[1] != 1024:
            raise ValueError("Expected 1024-dimensional Emotion2Vec embeddings.")
        missing = frame if self.reuse is None else frame.loc[
            [not feature_path(self.reuse, sid).is_file() for sid in frame["sample_id"]]
        ]
        raw_dir = self.directory / "raw"
        if not missing.empty:
            ensure_features(missing, self.args.audio_root, raw_dir, workers=self.args.workers)
        vectors = []
        for index, sid in enumerate(frame["sample_id"]):
            local = feature_path(raw_dir, sid)
            path = local if local.is_file() else feature_path(self.reuse, sid)
            vectors.append(self.hybrid.encode_arrays(read_features(path, sid)))
            if index == 0 or (index + 1) % 200 == 0 or index + 1 == len(frame):
                print(f"  {name}: Hybrid vectors {index + 1}/{len(frame)}", flush=True)
        hybrid = np.stack(vectors)
        np.savez_compressed(self.directory / f"{name}.npz", hybrid=hybrid, emotion=emotion,
                            labels=labels, sample_ids=frame["sample_id"].to_numpy(dtype=str))
        write_json(self.directory / f"{name}.json", {
            "metadata_digest": metadata_digest(frame), "hybrid_dim": 288, "emotion_dim": 1024,
            "hybrid_checkpoint_sha256": file_digest(self.args.hybrid_checkpoint),
            "scaler_sha256": {name: file_digest(self.args.scaler_dir / name)
                              for name in ("mel_scaler.pkl", "temporal_scaler.pkl", "global_scaler.pkl")},
            "hybrid_inference_batch_size": 1,
        })
        return (hybrid, emotion), labels, frame
