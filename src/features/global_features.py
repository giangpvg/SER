"""Module 7 (Stream B): Utterance-level global voice quality and prosody features."""

from typing import Optional, Tuple

import numpy as np
import parselmouth
from parselmouth.praat import call

from src.config import (
    HNR_SILENCE_THRESHOLD,
    HOP_LENGTH,
    PITCH_CEILING,
    PITCH_FLOOR,
    SAMPLE_RATE,
    VAD_MIN_PAUSE_SEC,
)


def extract_voice_quality(
    sound: parselmouth.Sound,
) -> Tuple[float, float, float, float, float, float]:
    """Extract Jitter, Shimmer, HNR mean (filtering -200 dB silent frames), and valid flags."""
    jitter_val, jitter_valid = 0.0, 0.0
    shimmer_val, shimmer_valid = 0.0, 0.0
    hnr_mean, hnr_valid = 0.0, 0.0

    try:
        point_process = call(
            sound,
            "To PointProcess (periodic, cc)",
            PITCH_FLOOR,
            PITCH_CEILING,
        )
        j = call(point_process, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)
        if np.isfinite(j):
            jitter_val = float(j)
            jitter_valid = 1.0

        s = call([sound, point_process], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
        if np.isfinite(s):
            shimmer_val = float(s)
            shimmer_valid = 1.0
    except Exception:
        pass

    try:
        harmonicity = sound.to_harmonicity_cc(
            time_step=0.01,
            minimum_pitch=PITCH_FLOOR,
            silence_threshold=HNR_SILENCE_THRESHOLD,
            periods_per_window=1.0,
        )
        hnr_values = harmonicity.values[0]
        # Praat assigns -200 dB to silent/unvoiced frames; exclude them before averaging
        valid_hnr = hnr_values[np.isfinite(hnr_values) & (hnr_values > -200.0)]
        if len(valid_hnr) > 0:
            hnr_mean = float(np.mean(valid_hnr))
            hnr_valid = 1.0
    except Exception:
        pass

    return jitter_val, shimmer_val, hnr_mean, jitter_valid, shimmer_valid, hnr_valid


def extract_pause_ratio(
    rms: np.ndarray,
    sr: int = SAMPLE_RATE,
    hop_length: int = HOP_LENGTH,
    min_pause_sec: float = VAD_MIN_PAUSE_SEC,
) -> float:
    """Estimate internal pause ratio using adaptive energy VAD over active utterance bounds."""
    if len(rms) == 0:
        return 0.0
    frame_sec = hop_length / float(sr)
    # Adaptive threshold: 10% of 90th-percentile RMS (or at least 1e-4)
    ref_rms = float(np.percentile(rms, 90))
    thresh = max(ref_rms * 0.10, 1e-4)
    speech_mask = rms > thresh

    active_idx = np.where(speech_mask)[0]
    if len(active_idx) < 2:
        return 0.0

    # Measure pauses inside [first_speech, last_speech] so trailing silence margins are excluded
    inner_mask = speech_mask[active_idx[0] : active_idx[-1] + 1]
    min_pause_frames = max(1, int(round(min_pause_sec / frame_sec)))

    pause_frames = 0
    run_len = 0
    for is_speech in inner_mask:
        if not is_speech:
            run_len += 1
        else:
            if run_len >= min_pause_frames:
                pause_frames += run_len
            run_len = 0
    if run_len >= min_pause_frames:
        pause_frames += run_len

    return float(pause_frames / max(1, len(inner_mask)))


def extract_global_features(
    y: np.ndarray,
    sr: int = SAMPLE_RATE,
    temporal_features: Optional[np.ndarray] = None,
    sound: Optional[parselmouth.Sound] = None,
) -> np.ndarray:
    """Extract 12D utterance-level global feature vector."""
    if sound is None:
        sound = parselmouth.Sound(y.astype(np.float64), sampling_frequency=float(sr))

    jitter_val, shimmer_val, hnr_mean, jitter_valid, shimmer_valid, hnr_valid = extract_voice_quality(sound)

    if temporal_features is not None:
        f0 = temporal_features[:, 0]
        rms = temporal_features[:, 1]
        voiced_flag = temporal_features[:, 9] > 0.5
    else:
        import librosa
        from src.config import WIN_LENGTH

        rms = librosa.feature.rms(y=y, frame_length=WIN_LENGTH, hop_length=HOP_LENGTH, center=True)[0]
        pitch = sound.to_pitch(time_step=0.01, pitch_floor=PITCH_FLOOR, pitch_ceiling=PITCH_CEILING)
        f0_raw = pitch.selected_array["frequency"]
        voiced_flag = np.isfinite(f0_raw) & (f0_raw > 0.0)
        f0 = f0_raw

    pause_ratio = extract_pause_ratio(rms, sr=sr, hop_length=HOP_LENGTH)

    valid_f0 = f0[voiced_flag & (f0 > 0.0)]
    if len(valid_f0) > 0:
        log_f0 = np.log(valid_f0)
        log_f0_mean = float(np.mean(log_f0))
        log_f0_std = float(np.std(log_f0))
        f0_valid = 1.0
    else:
        log_f0_mean = 0.0
        log_f0_std = 0.0
        f0_valid = 0.0

    log_rms = np.log(np.maximum(rms, 1e-8))
    log_rms_mean = float(np.mean(log_rms))
    log_rms_std = float(np.std(log_rms))

    return np.array(
        [
            jitter_val,
            shimmer_val,
            hnr_mean,
            pause_ratio,
            log_f0_mean,
            log_f0_std,
            log_rms_mean,
            log_rms_std,
            jitter_valid,
            shimmer_valid,
            hnr_valid,
            f0_valid,
        ],
        dtype=np.float32,
    )
