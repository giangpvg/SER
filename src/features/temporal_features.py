"""Module 7 (Stream A): Frame-level temporal acoustic & prosodic feature extraction."""

from typing import Optional, Tuple

import librosa
import numpy as np
import parselmouth

from src.config import (
    FORMANT_WINDOW,
    HOP_LENGTH,
    MAX_FORMANTS,
    MAX_FORMANT_HZ,
    N_FFT,
    PITCH_CEILING,
    PITCH_FLOOR,
    SAMPLE_RATE,
    WIN_LENGTH,
)


def _match_length(arr: np.ndarray, n_frames: int, pad_value: float = 0.0) -> np.ndarray:
    if len(arr) == n_frames:
        return arr.astype(np.float32)
    if len(arr) > n_frames:
        return arr[:n_frames].astype(np.float32)
    pad = np.full(n_frames - len(arr), pad_value, dtype=np.float32)
    return np.concatenate([arr.astype(np.float32), pad])


def extract_pitch(
    sound: parselmouth.Sound,
    t_ref: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract Pitch F0 aligned onto t_ref and voiced_flag (0/1)."""
    pitch = sound.to_pitch(
        time_step=0.01,
        pitch_floor=PITCH_FLOOR,
        pitch_ceiling=PITCH_CEILING,
    )
    f0 = np.array([pitch.get_value_at_time(float(t)) for t in t_ref], dtype=np.float32)
    voiced_flag = (np.isfinite(f0) & (f0 > 0.0)).astype(np.float32)
    f0 = np.where(voiced_flag > 0.0, f0, 0.0).astype(np.float32)
    return f0, voiced_flag


def extract_rms(y: np.ndarray, n_frames: int) -> np.ndarray:
    """Extract frame-level RMS energy aligned to n_frames."""
    rms = librosa.feature.rms(
        y=y, frame_length=WIN_LENGTH, hop_length=HOP_LENGTH, center=True
    )[0]
    return _match_length(rms, n_frames)


def extract_zcr(y: np.ndarray, n_frames: int) -> np.ndarray:
    """Extract frame-level Zero Crossing Rate aligned to n_frames."""
    zcr = librosa.feature.zero_crossing_rate(
        y, frame_length=WIN_LENGTH, hop_length=HOP_LENGTH, center=True
    )[0]
    return _match_length(zcr, n_frames)


def extract_spectral_features(
    y: np.ndarray,
    sr: int,
    n_frames: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract Spectral Centroid, Spectral Rolloff (85%), and normalized Spectral Flux."""
    stft_mag = np.abs(
        librosa.stft(y, n_fft=N_FFT, win_length=WIN_LENGTH, hop_length=HOP_LENGTH, center=True)
    )
    centroid = librosa.feature.spectral_centroid(S=stft_mag, sr=sr)[0]
    rolloff = librosa.feature.spectral_rolloff(S=stft_mag, sr=sr, roll_percent=0.85)[0]

    norm_mag = stft_mag / (stft_mag.sum(axis=0, keepdims=True) + 1e-8)
    flux = np.sqrt(np.sum(np.diff(norm_mag, axis=1) ** 2, axis=0))
    flux = np.insert(flux, 0, 0.0)

    return (
        _match_length(centroid, n_frames),
        _match_length(rolloff, n_frames),
        _match_length(flux, n_frames),
    )


def extract_formants(
    sound: parselmouth.Sound,
    t_ref: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract Formants F1, F2, F3 via Praat Burg aligned onto t_ref with validity flags."""
    formant = sound.to_formant_burg(
        time_step=0.01,
        max_number_of_formants=MAX_FORMANTS,
        maximum_formant=MAX_FORMANT_HZ,
        window_length=FORMANT_WINDOW,
    )
    outputs = []
    flags = []
    for idx in (1, 2, 3):
        vals = np.array(
            [formant.get_value_at_time(idx, float(t)) for t in t_ref],
            dtype=np.float32,
        )
        valid = (np.isfinite(vals) & (vals > 0.0)).astype(np.float32)
        vals = np.where(valid > 0.0, vals, 0.0).astype(np.float32)
        outputs.append(vals)
        flags.append(valid)
    return outputs[0], outputs[1], outputs[2], flags[0], flags[1], flags[2]


def extract_temporal_features(
    y: np.ndarray,
    sr: int = SAMPLE_RATE,
    t_ref: Optional[np.ndarray] = None,
    sound: Optional[parselmouth.Sound] = None,
) -> np.ndarray:
    """Extract temporal feature matrix of shape (T, 13) aligned with Log-Mel frames."""
    if t_ref is None:
        rms_tmp = librosa.feature.rms(y=y, frame_length=WIN_LENGTH, hop_length=HOP_LENGTH, center=True)[0]
        n_frames = len(rms_tmp)
        t_ref = librosa.frames_to_time(np.arange(n_frames), sr=sr, hop_length=HOP_LENGTH)
    else:
        n_frames = len(t_ref)

    if sound is None:
        sound = parselmouth.Sound(y.astype(np.float64), sampling_frequency=float(sr))

    f0, voiced_flag = extract_pitch(sound, t_ref)
    rms = extract_rms(y, n_frames)
    zcr = extract_zcr(y, n_frames)
    centroid, rolloff, flux = extract_spectral_features(y, sr, n_frames)
    f1, f2, f3, f1_valid, f2_valid, f3_valid = extract_formants(sound, t_ref)

    temporal = np.stack(
        [
            f0,
            rms,
            zcr,
            centroid,
            rolloff,
            flux,
            f1,
            f2,
            f3,
            voiced_flag,
            f1_valid,
            f2_valid,
            f3_valid,
        ],
        axis=1,
    ).astype(np.float32)
    return temporal
