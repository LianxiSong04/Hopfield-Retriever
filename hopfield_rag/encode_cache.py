from __future__ import annotations

from pathlib import Path

import numpy as np

from .embedder import DenseEmbedder


def model_slug(model_name: str) -> str:
    return model_name.replace("/", "__")


def encode_cached(
    embedder: DenseEmbedder,
    texts: list[str],
    cache_path: str | Path,
    batch_size: int = 128,
) -> np.ndarray:
    """Encode texts once and keep the unit-norm float32 matrix on disk."""
    cache_path = Path(cache_path)
    if cache_path.exists():
        vectors = np.load(cache_path)
        if vectors.shape[0] == len(texts):
            return vectors
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    vectors = embedder.transform(texts, batch_size=batch_size, show_progress_bar=False)
    np.save(cache_path, vectors)
    return vectors
