"""Module 2: Audio loading, quality validation, DC offset removal, and duration limiting."""

from pathlib import Path
from typing import Tuple

import librosa
import numpy as np
import soundfile as sf

from src.config import MAX_DURATION, SAMPLE_RATE


def load_audio(file_path: str | Path, sr: int = SAMPLE_RATE) -> Tuple[np.ndarray, int]:
    """Load WAV via soundfile (supports PCM & IEEE Float), convert to mono, and resample."""
    y, orig_sr = sf.read(str(file_path), dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = np.mean(y, axis=1, dtype=np.float32)
    if orig_sr != sr:
        y = librosa.resample(y, orig_sr=orig_sr, target_sr=sr).astype(np.float32)
    return y.astype(np.float32), sr


def remove_dc_offset(y: np.ndarray) -> np.ndarray:
    """Subtract mean to remove DC component without altering AC energy."""
    if len(y) == 0:
        return y
    return (y - np.mean(y)).astype(np.float32)


def check_audio_quality(y: np.ndarray, sr: int) -> dict:
    """Inspect waveform for NaN/Inf, clipping, and near-silence."""
    if len(y) == 0:
        return {"ok": False, "reason": "empty", "clipping_ratio": 0.0, "peak": 0.0}
    has_nan = bool(np.isnan(y).any() or np.isinf(y).any())
    clean_y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
    peak = float(np.max(np.abs(clean_y)))
    clip_ratio = float(np.mean(np.abs(clean_y) >= 0.999))
    return {
        "ok": (not has_nan) and peak > 1e-6,
        "has_nan": has_nan,
        "clipping_ratio": clip_ratio,
        "peak": peak,
        "duration": float(len(clean_y) / sr),
    }


def limit_duration(
    y: np.ndarray,
    sr: int = SAMPLE_RATE,
    max_duration: float = MAX_DURATION,
    mode: str = "center",
) -> np.ndarray:
    """Limit outlier durations (e.g. >6s) to prevent excessive batch padding."""
    max_samples = int(sr * max_duration)
    if len(y) <= max_samples:
        return y
    if mode == "random":
        start = int(np.random.randint(0, len(y) - max_samples + 1))
    else:
        start = (len(y) - max_samples) // 2
    return y[start : start + max_samples].astype(np.float32)


def preprocess_audio(
    file_path: str | Path,
    sr: int = SAMPLE_RATE,
    max_duration: float = MAX_DURATION,
    mode: str = "center",
) -> Tuple[np.ndarray, int]:
    """Full preprocessing pipeline shared by Branch 1 and Branch 2."""
    y, sr = load_audio(file_path, sr=sr)
    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    y = remove_dc_offset(y)
    if max_duration is not None and max_duration > 0:
        y = limit_duration(y, sr=sr, max_duration=max_duration, mode=mode)
    return y, sr
