"""Sentence embeddings for scenario descriptions and queries."""

from collections.abc import Callable

import numpy as np

Encoder = Callable[[list[str]], np.ndarray]
MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_encoder(name: str = MODEL) -> Encoder:
    """Load a small sentence model. Needs ``pip install -e .[text]``."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(name, device="cpu")

    def encode(texts: list[str]) -> np.ndarray:
        return np.asarray(model.encode(texts, normalize_embeddings=True, batch_size=64), dtype=np.float32)

    return encode
