from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer


class DenseEmbedder:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model: SentenceTransformer | None = None

    def _get_model(self) -> SentenceTransformer:
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def fit_transform(self, texts: list[str]) -> np.ndarray:
        # Dense encoders are pre-trained; fit is equivalent to transform.
        return self.transform(texts)

    def transform(self, texts: list[str]) -> np.ndarray:
        model = self._get_model()
        vectors = model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vectors.astype(np.float32)

    def __getstate__(self) -> dict:
        # Avoid pickling large runtime model objects into index artifacts.
        return {"model_name": self.model_name}

    def __setstate__(self, state: dict) -> None:
        self.model_name = state["model_name"]
        self._model = None
