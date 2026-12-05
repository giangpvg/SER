"""Hybrid inference with its saved scalers and the project's original features."""

import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from emotion2vec_baseline.data import AudioSource, MAX_DURATION, SAMPLE_RATE, prepare_audio

_WORKER_SOURCE = None


def extract_features(waveform):
    import parselmouth
    from src.features.global_features import extract_global_features
    from src.features.mel_features import extract_mel, get_frame_times
    from src.features.temporal_features import extract_temporal_features

    mel = extract_mel(waveform, sr=SAMPLE_RATE)
    times = get_frame_times(mel.shape[1], sr=SAMPLE_RATE)
    sound = parselmouth.Sound(waveform.astype(np.float64), sampling_frequency=float(SAMPLE_RATE))
    temporal = extract_temporal_features(waveform, sr=SAMPLE_RATE, t_ref=times, sound=sound)
    global_feat = extract_global_features(waveform, sr=SAMPLE_RATE,
                                          temporal_features=temporal, sound=sound)
    return mel, temporal, global_feat


def feature_path(directory, sample_id):
    return Path(directory) / f"{hashlib.sha256(sample_id.encode()).hexdigest()}.npz"


def read_features(path, sample_id):
    with np.load(path, allow_pickle=False) as saved:
        if str(saved["sample_id"].item()) != sample_id:
            raise ValueError("Hybrid feature sample ID mismatch.")
        arrays = tuple(saved[key].astype(np.float32) for key in ("mel", "temporal", "global_feat"))
    mel, temporal, global_feat = arrays
    if (mel.ndim != 2 or mel.shape[0] != 80 or mel.shape[1] == 0
            or temporal.shape != (mel.shape[1], 13) or global_feat.shape != (12,)
            or not all(np.isfinite(array).all() for array in arrays)):
        raise ValueError(f"Invalid Hybrid features for {sample_id}.")
    return arrays


def _extract_one(task, source):
    sample_id, filepath, directory, max_duration = task
    path = feature_path(directory, sample_id)
    if path.is_file():
        read_features(path, sample_id)
        return sample_id
    arrays = extract_features(source.read(filepath, max_duration))
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, sample_id=sample_id, mel=arrays[0],
                            temporal=arrays[1], global_feat=arrays[2])
    temporary.replace(path)
    return sample_id


def _init_worker(audio_root):
    global _WORKER_SOURCE
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=1)
    _WORKER_SOURCE = AudioSource(Path(audio_root))
    _WORKER_SOURCE.__enter__()


def _worker(task):
    return _extract_one(task, _WORKER_SOURCE)


def ensure_features(frame, audio_root, directory, max_duration=MAX_DURATION, workers=2):
    """Only cache the requested split; no fitting or training occurs here."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    tasks = [(row.sample_id, row.filepath, str(directory), max_duration)
             for row in frame.itertuples(index=False)]
    completed = 0

    def progress(iterator):
        nonlocal completed
        for _ in iterator:
            completed += 1
            if completed == 1 or completed % 100 == 0 or completed == len(tasks):
                print(f"  Hybrid features: {completed}/{len(tasks)}", flush=True)

    if workers == 1:
        with AudioSource(Path(audio_root)) as source:
            progress(_extract_one(task, source) for task in tasks)
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                                 initargs=(str(audio_root),)) as executor:
            progress(executor.map(_worker, tasks, chunksize=8))


class HybridPredictor:
    def __init__(self, checkpoint, scaler_dir, device="cpu"):
        import torch
        from src.features.normalization import GlobalScaler, MelScaler, TemporalScaler
        from src.models.hybrid_model import HybridSER

        self.device = torch.device(device)
        # These files are the user's own trained project checkpoint and scalers.
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if saved.get("model_type") != "hybrid_full" or saved.get("ablation_name"):
            raise ValueError("This experiment requires the complete Hybrid Full checkpoint.")
        self.checkpoint_validation = saved.get("val_metrics", {})
        self.model = HybridSER(model_type="hybrid_full")
        self.model.load_state_dict(saved["model_state_dict"])
        self.model.to(self.device).eval()
        scaler_dir = Path(scaler_dir)
        self.scalers = (
            MelScaler.load(scaler_dir / "mel_scaler.pkl"),
            TemporalScaler.load(scaler_dir / "temporal_scaler.pkl"),
            GlobalScaler.load(scaler_dir / "global_scaler.pkl"),
        )

    def _scaled(self, arrays):
        import torch
        mel, temporal, global_feat = (scaler.transform(array)
                                     for scaler, array in zip(self.scalers, arrays))
        return {"mel": torch.from_numpy(mel), "temporal": torch.from_numpy(temporal),
                "global_feat": torch.from_numpy(global_feat), "length": mel.shape[1], "label": 0}

    def _predict_batch(self, arrays):
        import torch
        from src.dataset import collate_fn
        batch = collate_fn([self._scaled(values) for values in arrays])
        with torch.inference_mode():
            logits = self.model(batch["mel"].to(self.device), batch["temporal"].to(self.device),
                                batch["global_feat"].to(self.device), batch["lengths"],
                                batch["mask"].to(self.device))
            return torch.softmax(logits, dim=1).cpu().numpy()

    def predict_rows(self, frame, feature_dir, batch_size=16):
        probabilities = []
        for start in range(0, len(frame), batch_size):
            selected = frame.iloc[start:start + batch_size]
            arrays = [read_features(feature_path(feature_dir, sid), sid)
                      for sid in selected["sample_id"]]
            probabilities.append(self._predict_batch(arrays))
            if start == 0 or start % 320 == 0 or start + batch_size >= len(frame):
                print(f"  Hybrid inference: {min(start + batch_size, len(frame))}/{len(frame)}", flush=True)
        return np.concatenate(probabilities)

    def predict_waveform(self, waveform):
        return self._predict_batch([extract_features(waveform)])[0]
