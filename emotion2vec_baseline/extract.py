"""Extract resumable utterance embeddings using the existing group split."""

import argparse
import json
from pathlib import Path

import numpy as np
from tqdm import tqdm

from emotion2vec_baseline.data import (
    DEFAULT_CACHE,
    MAX_DURATION,
    PROJECT_ROOT,
    SAMPLE_RATE,
    SPLITS,
    AudioSource,
    embedding_path,
    metadata_digest,
    read_metadata,
    read_vector,
)
from emotion2vec_baseline.encoder import DEFAULT_MODEL, Emotion2VecEncoder


def extract_embeddings(
    frame, source, cache_dir, encoder, max_duration=MAX_DURATION, overwrite=False
):
    dimension = None
    for row in tqdm(
        frame.itertuples(index=False), total=len(frame), desc="Emotion2Vec"
    ):
        path = embedding_path(cache_dir, row.sample_id)
        if path.exists() and not overwrite:
            vector = read_vector(path, row.sample_id)
        else:
            waveform = source.read(row.filepath, max_duration)
            vector = encoder.encode(waveform)
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".tmp")
            with temporary.open("wb") as output:
                np.savez_compressed(output, sample_id=row.sample_id, embedding=vector)
            temporary.replace(path)
        if dimension is not None and vector.size != dimension:
            raise ValueError(f"Embedding dimension changed at {row.sample_id}.")
        dimension = vector.size
    return dimension


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metadata", type=Path, default=PROJECT_ROOT / "data/metadata.csv"
    )
    parser.add_argument(
        "--audio-root",
        type=Path,
        default=PROJECT_ROOT,
        help="Directory containing train/ and test/ or their ZIPs; also searches data/",
    )
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--model-id", default=DEFAULT_MODEL)
    parser.add_argument("--hub", choices=("hf", "ms"), default="hf")
    parser.add_argument("--device", default="cpu", help="cpu or cuda:0")
    parser.add_argument("--max-duration", type=float, default=MAX_DURATION)
    parser.add_argument(
        "--splits", nargs="+", choices=SPLITS, default=["train", "val", "test"]
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Smoke extraction only; use a separate cache directory",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Validate paths without loading Emotion2Vec",
    )
    args = parser.parse_args()
    if not np.isfinite(args.max_duration) or args.max_duration <= 0:
        parser.error("--max-duration must be positive and finite")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    frame = read_metadata(args.metadata)
    frame = frame.loc[frame["split"].isin(args.splits)].reset_index(drop=True)
    if args.limit is not None:
        frame = frame.head(args.limit)
    if frame.empty:
        parser.error("No samples selected")
    config = {
        "format_version": 1,
        "model_id": args.model_id,
        "hub": args.hub,
        "sample_rate": SAMPLE_RATE,
        "max_duration": args.max_duration,
        "metadata_digest": metadata_digest(frame),
    }
    with AudioSource(args.audio_root) as source:
        for filepath in frame["filepath"]:
            source.locate(filepath)
        print(
            f"Validated {len(frame)} audio paths: {frame['split'].value_counts().to_dict()}"
        )
        if args.check_only:
            return
        config_path = args.cache_dir / "config.json"
        if config_path.exists() and json.loads(config_path.read_text()) != config:
            raise ValueError("Cache configuration differs; use a new --cache-dir.")
        args.cache_dir.mkdir(parents=True, exist_ok=True)
        config_path.write_text(json.dumps(config, indent=2) + "\n")
        frame.to_csv(args.cache_dir / "metadata.csv", index=False, lineterminator="\n")
        encoder = Emotion2VecEncoder(args.model_id, args.hub, args.device)
        dimension = extract_embeddings(
            frame, source, args.cache_dir, encoder, args.max_duration, args.overwrite
        )
    print(f"Finished: {len(frame)} embeddings, dimension={dimension}.")


if __name__ == "__main__":
    main()
