"""Centralized configuration for the Vietnamese Speech Emotion Recognition project."""

from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_TRAIN_DIR = PROJECT_ROOT / "train"
RAW_TEST_DIR = PROJECT_ROOT / "test"

DATA_DIR = PROJECT_ROOT / "data"
FEATURES_DIR = DATA_DIR / "features"
SSL_FEATURES_DIR = DATA_DIR / "ssl_features"
METADATA_PATH = DATA_DIR / "metadata.csv"

SSL_MODEL_NAME = "microsoft/wavlm-base-plus"
SSL_LAYERS = [3, 6, 9, 11, 12]
SSL_HIDDEN_DIM = 768

CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

# Label mapping
LABEL_MAP = {
    "Angry": 0,
    "Happy": 1,
    "Sad": 2,
    "Neutral": 3,
}
ID_TO_LABEL = {v: k for k, v in LABEL_MAP.items()}
NUM_CLASSES = len(LABEL_MAP)

# Audio & STFT / Log-Mel settings
SAMPLE_RATE = 16000
N_FFT = 512
WIN_LENGTH = 400       # 25 ms
HOP_LENGTH = 160       # 10 ms
N_MELS = 80
FMIN = 0.0
FMAX = 8000.0
MAX_DURATION = 6.0     # seconds (covers >99% of dataset, clips 24.7s outliers)
MAX_SAMPLES = int(SAMPLE_RATE * MAX_DURATION)

# Acoustic / Praat settings
PITCH_FLOOR = 60.0
PITCH_CEILING = 600.0
MAX_FORMANTS = 5
MAX_FORMANT_HZ = 5500.0
FORMANT_WINDOW = 0.025
HNR_SILENCE_THRESHOLD = 0.1
VAD_MIN_PAUSE_SEC = 0.15

# Temporal feature column definitions (13 total: 9 continuous + 4 validity flags)
TEMPORAL_CONT_COLS = [
    "f0",
    "rms",
    "zcr",
    "centroid",
    "rolloff",
    "flux",
    "f1",
    "f2",
    "f3",
]
TEMPORAL_FLAG_COLS = [
    "voiced_flag",
    "f1_valid",
    "f2_valid",
    "f3_valid",
]
TEMPORAL_COLS = TEMPORAL_CONT_COLS + TEMPORAL_FLAG_COLS
TEMPORAL_DIM = len(TEMPORAL_COLS)  # 13

# Global feature column definitions (12 total: 8 continuous + 4 validity flags)
GLOBAL_CONT_COLS = [
    "jitter",
    "shimmer",
    "hnr_mean",
    "pause_ratio",
    "log_f0_mean",
    "log_f0_std",
    "log_rms_mean",
    "log_rms_std",
]
GLOBAL_FLAG_COLS = [
    "jitter_valid",
    "shimmer_valid",
    "hnr_valid",
    "f0_valid",
]
GLOBAL_COLS = GLOBAL_CONT_COLS + GLOBAL_FLAG_COLS
GLOBAL_DIM = len(GLOBAL_COLS)  # 12

# Ablation configurations (Section XI.4): indices to KEEP from TEMPORAL_COLS (13) and GLOBAL_COLS (12)
# TEMPORAL_COLS: 0:f0, 1:rms, 2:zcr, 3:centroid, 4:rolloff, 5:flux, 6:f1, 7:f2, 8:f3, 9:voiced_flag, 10:f1_valid, 11:f2_valid, 12:f3_valid
# GLOBAL_COLS:   0:jitter, 1:shimmer, 2:hnr_mean, 3:pause_ratio, 4:log_f0_mean, 5:log_f0_std, 6:log_rms_mean, 7:log_rms_std, 8:jitter_valid, 9:shimmer_valid, 10:hnr_valid, 11:f0_valid
ABLATION_CONFIGS = {
    "no_pitch": {
        "desc": "Experiment A: Remove Pitch (F0, voiced_flag, log_f0_mean/std, f0_valid)",
        "temporal_idx": [1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12],
        "global_idx": [0, 1, 2, 3, 6, 7, 8, 9, 10],
    },
    "no_rms": {
        "desc": "Experiment B: Remove RMS (rms, log_rms_mean/std)",
        "temporal_idx": [0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
        "global_idx": [0, 1, 2, 3, 4, 5, 8, 9, 10, 11],
    },
    "no_spectral": {
        "desc": "Experiment C: Remove Spectral (zcr, centroid, rolloff, flux)",
        "temporal_idx": [0, 1, 6, 7, 8, 9, 10, 11, 12],
        "global_idx": list(range(12)),
    },
    "no_voice_quality": {
        "desc": "Experiment D: Remove Voice Quality (jitter, shimmer, hnr + flags)",
        "temporal_idx": list(range(13)),
        "global_idx": [3, 4, 5, 6, 7, 11],
    },
    "no_formant": {
        "desc": "Experiment E: Remove Formants (F1, F2, F3 + flags)",
        "temporal_idx": [0, 1, 2, 3, 4, 5, 9],
        "global_idx": list(range(12)),
    },
    "no_pause": {
        "desc": "Experiment F: Remove Pause Ratio",
        "temporal_idx": list(range(13)),
        "global_idx": [0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11],
    },
}

# Training hyperparameters
SEED = 42
BATCH_SIZE = 16
EPOCHS = 50
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
DROPOUT = 0.3
EARLY_STOPPING_PATIENCE = 10
GRAD_CLIP = 1.0

# Split ratios (by source_id group)
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
