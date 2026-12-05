"""Small adapter for FunASR's official Emotion2Vec embedding API."""

import numpy as np

DEFAULT_MODEL = "emotion2vec/emotion2vec_plus_large"


def parse_embedding(results) -> np.ndarray:
    """Use learned embeddings, never the pretrained nine-class emotion scores."""
    if not isinstance(results, list) or len(results) != 1 or "feats" not in results[0]:
        raise ValueError("Emotion2Vec must return one result containing 'feats'.")
    vector = np.asarray(results[0]["feats"], dtype=np.float32)
    if vector.ndim == 2 and vector.shape[0] == 1:
        vector = vector[0]
    if vector.ndim != 1 or not vector.size or not np.isfinite(vector).all():
        raise ValueError("Expected a finite utterance-level embedding vector.")
    return vector


class Emotion2VecEncoder:
    """A frozen encoder; downloads its checkpoint only when instantiated."""

    def __init__(self, model_id=DEFAULT_MODEL, hub="hf", device="cpu"):
        try:
            from funasr import AutoModel
        except ImportError as error:
            raise ImportError(
                "Install dependencies: python -m pip install -r emotion2vec_baseline/requirements.txt"
            ) from error
        self.backend = AutoModel(
            model=model_id,
            hub=hub,
            device=device,
            disable_update=True,
            disable_pbar=True,
        )
        self.backend.model.eval()
        self.backend.model.requires_grad_(False)

    def encode(self, waveform: np.ndarray) -> np.ndarray:
        import torch

        with torch.inference_mode():
            results = self.backend.generate(
                input=waveform,
                fs=16000,
                granularity="utterance",
                extract_embedding=True,
            )
        return parse_embedding(results)
