"""Module 3: Log-Mel spectrogram extraction for Branch 1."""

import librosa
import numpy as np

from src.config import FMAX, FMIN, HOP_LENGTH, N_FFT, N_MELS, SAMPLE_RATE, WIN_LENGTH


def extract_mel(y: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Extract Log-Mel spectrogram of shape (80, T) in float32."""
    mel = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_fft=N_FFT,
        win_length=WIN_LENGTH,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        fmin=FMIN,
        fmax=FMAX,
        power=2.0,
        center=True,
    )
    log_mel = librosa.power_to_db(mel, ref=1.0, top_db=None)
    return log_mel.astype(np.float32)


def get_frame_times(n_frames: int, sr: int = SAMPLE_RATE, hop_length: int = HOP_LENGTH) -> np.ndarray:
    """Return master frame timestamp grid (seconds) matching librosa center=True."""
    return librosa.frames_to_time(np.arange(n_frames), sr=sr, hop_length=hop_length)
