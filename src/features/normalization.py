"""Module 8: Train-only standardization scalers for Log-Mel, Temporal, and Global features."""

from pathlib import Path
from typing import Iterable, Tuple

import joblib
import numpy as np


class MelScaler:
    """Per-frequency-bin (80, 1) standardization for Log-Mel spectrograms."""

    def __init__(self, n_mels: int = 80, eps: float = 1e-6):
        self.n_mels = n_mels
        self.eps = eps
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit_from_arrays(self, mel_iter: Iterable[np.ndarray]) -> "MelScaler":
        sum_x = np.zeros(self.n_mels, dtype=np.float64)
        sum_x2 = np.zeros(self.n_mels, dtype=np.float64)
        count = 0
        for mel in mel_iter:
            # mel shape: (80, T)
            sum_x += mel.sum(axis=1, dtype=np.float64)
            sum_x2 += (mel.astype(np.float64) ** 2).sum(axis=1)
            count += mel.shape[1]
        mean = sum_x / max(1, count)
        var = np.maximum(sum_x2 / max(1, count) - mean ** 2, 0.0)
        self.mean_ = mean.astype(np.float32)[:, None]
        self.std_ = np.maximum(np.sqrt(var), self.eps).astype(np.float32)[:, None]
        return self

    def transform(self, mel: np.ndarray) -> np.ndarray:
        return ((mel - self.mean_) / self.std_).astype(np.float32)

    def save(self, path: str | Path) -> None:
        joblib.dump(self, str(path))

    @staticmethod
    def load(path: str | Path) -> "MelScaler":
        return joblib.load(str(path))


class TemporalScaler:
    """Standardize 9 continuous temporal features on valid frames; keep 4 flags and zero out invalid after scaling."""

    # Map continuous column index -> validity flag column index (None = always valid)
    VALID_FLAG_MAP = {
        0: 9,   # f0 -> voiced_flag
        1: None,
        2: None,
        3: None,
        4: None,
        5: None,
        6: 10,  # f1 -> f1_valid
        7: 11,  # f2 -> f2_valid
        8: 12,  # f3 -> f3_valid
    }

    def __init__(self, n_cont: int = 9, eps: float = 1e-6):
        self.n_cont = n_cont
        self.eps = eps
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit_from_arrays(self, temp_iter: Iterable[np.ndarray]) -> "TemporalScaler":
        sum_x = np.zeros(self.n_cont, dtype=np.float64)
        sum_x2 = np.zeros(self.n_cont, dtype=np.float64)
        counts = np.zeros(self.n_cont, dtype=np.int64)

        for arr in temp_iter:
            for col in range(self.n_cont):
                flag_col = self.VALID_FLAG_MAP[col]
                if flag_col is None:
                    vals = arr[:, col].astype(np.float64)
                else:
                    mask = arr[:, flag_col] > 0.5
                    vals = arr[mask, col].astype(np.float64)
                if len(vals) > 0:
                    sum_x[col] += vals.sum()
                    sum_x2[col] += (vals ** 2).sum()
                    counts[col] += len(vals)

        mean = sum_x / np.maximum(counts, 1)
        var = np.maximum(sum_x2 / np.maximum(counts, 1) - mean ** 2, 0.0)
        self.mean_ = mean.astype(np.float32)
        self.std_ = np.maximum(np.sqrt(var), self.eps).astype(np.float32)
        return self

    def transform(self, arr: np.ndarray) -> np.ndarray:
        out = arr.copy().astype(np.float32)
        out[:, : self.n_cont] = (out[:, : self.n_cont] - self.mean_) / self.std_
        for col, flag_col in self.VALID_FLAG_MAP.items():
            if flag_col is not None:
                invalid = out[:, flag_col] <= 0.5
                out[invalid, col] = 0.0
        return out

    def save(self, path: str | Path) -> None:
        joblib.dump(self, str(path))

    @staticmethod
    def load(path: str | Path) -> "TemporalScaler":
        return joblib.load(str(path))


class GlobalScaler:
    """Standardize 8 continuous global features on valid entries; keep 4 flags and zero out invalid after scaling."""

    VALID_FLAG_MAP = {
        0: 8,   # jitter -> jitter_valid
        1: 9,   # shimmer -> shimmer_valid
        2: 10,  # hnr_mean -> hnr_valid
        3: None,  # pause_ratio
        4: 11,  # log_f0_mean -> f0_valid
        5: 11,  # log_f0_std -> f0_valid
        6: None,  # log_rms_mean
        7: None,  # log_rms_std
    }

    def __init__(self, n_cont: int = 8, eps: float = 1e-6):
        self.n_cont = n_cont
        self.eps = eps
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, global_matrix: np.ndarray) -> "GlobalScaler":
        # global_matrix shape: (N, 12)
        mean = np.zeros(self.n_cont, dtype=np.float32)
        std = np.ones(self.n_cont, dtype=np.float32)
        for col in range(self.n_cont):
            flag_col = self.VALID_FLAG_MAP[col]
            if flag_col is None:
                vals = global_matrix[:, col].astype(np.float64)
            else:
                mask = global_matrix[:, flag_col] > 0.5
                vals = global_matrix[mask, col].astype(np.float64)
            if len(vals) > 0:
                mean[col] = float(np.mean(vals))
                std[col] = max(float(np.std(vals)), self.eps)
        self.mean_ = mean
        self.std_ = std
        return self

    def transform(self, vec: np.ndarray) -> np.ndarray:
        out = vec.copy().astype(np.float32)
        if out.ndim == 1:
            out[: self.n_cont] = (out[: self.n_cont] - self.mean_) / self.std_
            for col, flag_col in self.VALID_FLAG_MAP.items():
                if flag_col is not None and out[flag_col] <= 0.5:
                    out[col] = 0.0
        else:
            out[:, : self.n_cont] = (out[:, : self.n_cont] - self.mean_) / self.std_
            for col, flag_col in self.VALID_FLAG_MAP.items():
                if flag_col is not None:
                    invalid = out[:, flag_col] <= 0.5
                    out[invalid, col] = 0.0
        return out

    def save(self, path: str | Path) -> None:
        joblib.dump(self, str(path))

    @staticmethod
    def load(path: str | Path) -> "GlobalScaler":
        return joblib.load(str(path))
