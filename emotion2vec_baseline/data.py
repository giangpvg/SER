"""Metadata validation, audio access, and portable embedding caches."""

import hashlib
import io
import json
from contextlib import ExitStack
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
import pandas as pd
import soundfile as sf

from src.config import LABEL_MAP, MAX_DURATION, PROJECT_ROOT, SAMPLE_RATE

DEFAULT_CACHE = PROJECT_ROOT / "emotion2vec_baseline" / "artifacts" / "embeddings"
DEFAULT_RUN = PROJECT_ROOT / "emotion2vec_baseline" / "artifacts" / "linear"
SPLITS = ("train", "val", "test", "val_aug", "test_aug")


def read_metadata(path: Path) -> pd.DataFrame:
    """Reject inconsistent labels and source groups crossing dataset partitions."""
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = {"sample_id", "filepath", "source_id", "split", "emotion", "label"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing metadata columns: {sorted(missing)}")
    frame = frame.loc[frame["split"] != "invalid"].copy()
    if frame.empty:
        raise ValueError("Metadata has no valid samples.")
    if frame[list(required)].eq("").any().any():
        raise ValueError("Required metadata fields cannot be empty.")
    if frame["sample_id"].duplicated().any() or frame["filepath"].duplicated().any():
        raise ValueError("sample_id and filepath must each be unique.")
    if not frame["split"].isin(SPLITS).all():
        raise ValueError(f"Supported splits: {SPLITS}")
    expected = frame["emotion"].map(
        {name: str(label) for name, label in LABEL_MAP.items()}
    )
    if not expected.eq(frame["label"]).all():
        raise ValueError(f"Emotion labels must follow {LABEL_MAP}")
    partitions = frame["split"].str.removesuffix("_aug")
    if partitions.groupby(frame["source_id"]).nunique().gt(1).any():
        raise ValueError("Data leakage: a source_id appears in multiple partitions.")
    if "augmented" in frame:
        augmented = frame["augmented"].str.lower().isin(("true", "1", "yes"))
        if (augmented & frame["split"].isin(("val", "test"))).any():
            raise ValueError(
                "Primary val/test splits must contain original audio only."
            )
    return frame.reset_index(drop=True)


def metadata_digest(frame: pd.DataFrame) -> str:
    return hashlib.sha256(
        frame.to_csv(index=False, lineterminator="\n").encode()
    ).hexdigest()


class AudioSource:
    """Read WAV folders or split ZIPs under root or root/data without extraction."""

    def __init__(self, root: Path):
        self.root = root
        self.stack = ExitStack()
        self.archives = {}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return self.stack.__exit__(*args)

    def locate(self, relative_path: str):
        path = PurePosixPath(relative_path.replace("\\", "/"))
        if path.is_absolute() or ".." in path.parts or ":" in relative_path:
            raise ValueError("Audio filepath must be relative to --audio-root.")
        local_paths = (
            self.root.joinpath(*path.parts),
            self.root.joinpath("data", *path.parts),
        )
        for local in local_paths:
            if local.is_file():
                return local
        archive_paths = (
            self.root / "data" / f"{path.parts[0]}.zip",
            self.root / f"{path.parts[0]}.zip",
        )
        for archive_path in archive_paths:
            if not archive_path.is_file():
                continue
            if archive_path not in self.archives:
                self.archives[archive_path] = self.stack.enter_context(
                    ZipFile(archive_path)
                )
            archive = self.archives[archive_path]
            try:
                archive.getinfo(path.as_posix())
            except KeyError:
                continue
            return archive, path.as_posix()
        raise FileNotFoundError(
            f"Audio not found: {relative_path}\n"
            f"Audio root: {self.root.resolve()}\n"
            f"Checked WAV paths: {', '.join(str(p.resolve()) for p in local_paths)}\n"
            f"Checked ZIPs for member '{path.as_posix()}': "
            f"{', '.join(str(p.resolve()) for p in archive_paths)}\n"
            "Set --audio-root to the directory containing train/ and test/ "
            "(or their ZIPs). Ensure all metadata audio, including augmented "
            "WAVs, has been uploaded or mounted."
        )

    def read(
        self, relative_path: str, max_duration: float = MAX_DURATION
    ) -> np.ndarray:
        location = self.locate(relative_path)
        if isinstance(location, tuple):
            archive, member = location
            location = io.BytesIO(archive.read(member))
        return prepare_audio(location, max_duration)


def prepare_audio(source, max_duration: float = MAX_DURATION) -> np.ndarray:
    """Match the project's mono, 16 kHz, DC-removal, center-crop preprocessing."""
    if not np.isfinite(max_duration) or max_duration <= 0:
        raise ValueError("max_duration must be positive and finite.")
    waveform, sample_rate = sf.read(source, dtype="float32", always_2d=True)
    waveform = waveform.mean(axis=1)
    if not len(waveform) or not np.isfinite(waveform).all():
        raise ValueError("Audio must be nonempty and contain only finite samples.")
    if sample_rate != SAMPLE_RATE:
        import librosa

        waveform = librosa.resample(
            waveform, orig_sr=sample_rate, target_sr=SAMPLE_RATE
        )
    waveform = waveform - waveform.mean()
    max_samples = int(SAMPLE_RATE * max_duration)
    start = max(0, (len(waveform) - max_samples) // 2)
    waveform = waveform[start : start + max_samples]
    if len(waveform) < 400:
        raise ValueError("Audio must contain at least 25 ms after preprocessing.")
    return np.ascontiguousarray(waveform, dtype=np.float32)


def embedding_path(cache_dir: Path, sample_id: str) -> Path:
    key = hashlib.sha256(sample_id.encode()).hexdigest()
    return cache_dir / "vectors" / f"{key}.npz"


def read_vector(path: Path, sample_id: str) -> np.ndarray:
    with np.load(path, allow_pickle=False) as saved:
        if str(saved["sample_id"].item()) != sample_id:
            raise ValueError("Embedding sample ID mismatch.")
        vector = saved["embedding"].astype(np.float32)
    if vector.ndim != 1 or not vector.size or not np.isfinite(vector).all():
        raise ValueError(f"Invalid embedding for sample {sample_id}.")
    return vector


def load_cache(cache_dir: Path):
    missing = [
        name
        for name in ("config.json", "metadata.csv")
        if not (cache_dir / name).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            f"Embedding cache is not initialized at {cache_dir}: "
            f"missing {', '.join(missing)}. "
            "Run python -m emotion2vec_baseline.extract successfully with the "
            "correct --audio-root and this --cache-dir before train/evaluate. "
            "--check-only does not create a cache."
        )
    config = json.loads((cache_dir / "config.json").read_text())
    frame = read_metadata(cache_dir / "metadata.csv")
    if metadata_digest(frame) != config["metadata_digest"]:
        raise ValueError("Cached metadata changed; extract into a new cache directory.")
    return frame, config


def load_split(cache_dir: Path, frame: pd.DataFrame, split: str):
    selected = frame.loc[frame["split"] == split].reset_index(drop=True)
    if selected.empty:
        raise ValueError(f"No samples for split '{split}'.")
    vectors = [
        read_vector(embedding_path(cache_dir, sample_id), sample_id)
        for sample_id in selected["sample_id"]
    ]
    return np.stack(vectors), selected["label"].to_numpy(dtype=np.int64), selected
