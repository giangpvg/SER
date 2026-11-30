"""Module VIII: PyTorch Dataset, SpecAugment, and masked padding Collate Function."""

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.config import PROJECT_ROOT
from src.features.normalization import GlobalScaler, MelScaler, TemporalScaler


def apply_spec_augment(
    mel: np.ndarray,
    freq_mask_param: int = 12,
    time_mask_param: int = 30,
    num_freq_masks: int = 2,
    num_time_masks: int = 2,
) -> np.ndarray:
    """Apply SpecAugment (frequency & time masking) on standardized (80, T) Log-Mel."""
    out = mel.copy()
    n_mels, n_frames = out.shape

    for _ in range(num_freq_masks):
        f = int(np.random.randint(0, min(freq_mask_param, n_mels) + 1))
        if f > 0:
            f0 = int(np.random.randint(0, n_mels - f + 1))
            out[f0 : f0 + f, :] = 0.0

    for _ in range(num_time_masks):
        max_t = min(time_mask_param, max(1, n_frames // 4))
        t = int(np.random.randint(0, max_t + 1))
        if t > 0 and n_frames > t:
            t0 = int(np.random.randint(0, n_frames - t + 1))
            out[:, t0 : t0 + t] = 0.0

    return out


class SpeechEmotionDataset(Dataset):
    """Dataset loading pre-extracted .npz features and applying train-fitted scalers before padding."""

    def __init__(
        self,
        metadata: pd.DataFrame,
        mel_scaler: Optional[MelScaler] = None,
        temporal_scaler: Optional[TemporalScaler] = None,
        global_scaler: Optional[GlobalScaler] = None,
        augment: bool = False,
        cache_in_memory: bool = True,
    ):
        self.df = metadata.reset_index(drop=True)
        self.mel_scaler = mel_scaler
        self.temporal_scaler = temporal_scaler
        self.global_scaler = global_scaler
        self.augment = augment
        self.cache: Optional[List[Dict]] = None

        if cache_in_memory:
            self.cache = [self._load_and_scale(i) for i in range(len(self.df))]

    def _load_and_scale(self, idx: int) -> Dict:
        row = self.df.iloc[idx]
        feat_path = PROJECT_ROOT / row["feature_path"]
        data = np.load(str(feat_path))

        mel = data["mel"].astype(np.float32)                 # (80, T)
        temporal = data["temporal"].astype(np.float32)       # (T, 13)
        global_feat = data["global_feat"].astype(np.float32) # (12,)
        label = int(data["label"])

        if self.mel_scaler is not None:
            mel = self.mel_scaler.transform(mel)
        if self.temporal_scaler is not None:
            temporal = self.temporal_scaler.transform(temporal)
        if self.global_scaler is not None:
            global_feat = self.global_scaler.transform(global_feat)

        return {
            "mel": mel,
            "temporal": temporal,
            "global_feat": global_feat,
            "length": int(mel.shape[1]),
            "label": label,
        }

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor | int]:
        item = self.cache[idx] if self.cache is not None else self._load_and_scale(idx)
        mel = apply_spec_augment(item["mel"]) if self.augment else item["mel"]

        return {
            "mel": torch.from_numpy(mel),
            "temporal": torch.from_numpy(item["temporal"]),
            "global_feat": torch.from_numpy(item["global_feat"]),
            "length": item["length"],
            "label": item["label"],
        }


def collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    """Pad variable-length sequences to batch max T with 0.0 and generate boolean mask."""
    batch_size = len(batch)
    lengths = torch.tensor([item["length"] for item in batch], dtype=torch.long)
    max_len = int(lengths.max().item())

    n_mels = batch[0]["mel"].shape[0]
    temp_dim = batch[0]["temporal"].shape[1]

    mels = torch.zeros((batch_size, 1, n_mels, max_len), dtype=torch.float32)
    temporals = torch.zeros((batch_size, max_len, temp_dim), dtype=torch.float32)
    globals_t = torch.stack([item["global_feat"] for item in batch], dim=0)
    labels = torch.tensor([item["label"] for item in batch], dtype=torch.long)
    mask = torch.zeros((batch_size, max_len), dtype=torch.bool)

    for i, item in enumerate(batch):
        t = item["length"]
        mels[i, 0, :, :t] = item["mel"]
        temporals[i, :t, :] = item["temporal"]
        mask[i, :t] = True

    return {
        "mel": mels,
        "temporal": temporals,
        "global_feat": globals_t,
        "lengths": lengths,
        "mask": mask,
        "label": labels,
    }
