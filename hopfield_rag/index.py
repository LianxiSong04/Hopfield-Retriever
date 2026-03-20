from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .chunking import Chunk, Document, chunk_documents
from .embedder import DenseEmbedder
from .hopfield import ModernHopfieldNetwork, RetrievalResult


@dataclass
class IndexedChunk:
    chunk_id: str
    doc_id: str
    text: str


class RagIndex:
    def __init__(
        self,
        embedder: DenseEmbedder,
        hopfield: ModernHopfieldNetwork,
        chunks: list[IndexedChunk],
        memory_matrix: np.ndarray,
    ) -> None:
        self.embedder = embedder
        self.hopfield = hopfield
        self.chunks = chunks
        self.memory_matrix = memory_matrix

    @classmethod
    def build(
        cls,
        documents: list[Document],
        chunk_size: int = 400,
        overlap: int = 80,
        beta: float = 8.0,
    ) -> "RagIndex":
        raw_chunks: list[Chunk] = chunk_documents(documents, chunk_size=chunk_size, overlap=overlap)
        if not raw_chunks:
            raise ValueError("No chunks were produced from the provided documents")

        indexed_chunks = [
            IndexedChunk(chunk_id=chunk.chunk_id, doc_id=chunk.doc_id, text=chunk.text)
            for chunk in raw_chunks
        ]

        embedder = DenseEmbedder()
        memory_matrix = embedder.fit_transform([chunk.text for chunk in indexed_chunks])

        hopfield = ModernHopfieldNetwork(beta=beta)
        hopfield.fit(memory_matrix)

        return cls(
            embedder=embedder,
            hopfield=hopfield,
            chunks=indexed_chunks,
            memory_matrix=memory_matrix,
        )

    def retrieve(self, query: str, top_k: int = 5) -> list[tuple[IndexedChunk, RetrievalResult]]:
        query_vector = self.embedder.transform([query])[0]
        results = self.hopfield.retrieve(query_vector=query_vector, top_k=top_k)
        return [(self.chunks[result.index], result) for result in results]

    def save(self, path: str) -> None:
        path_obj = Path(path)
        path_obj.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "embedder": self.embedder,
            "hopfield": self.hopfield,
            "chunks": self.chunks,
            "memory_matrix": self.memory_matrix,
        }

        with path_obj.open("wb") as f:
            pickle.dump(payload, f)

    @classmethod
    def load(cls, path: str) -> "RagIndex":
        path_obj = Path(path)
        with path_obj.open("rb") as f:
            payload = pickle.load(f)

        return cls(
            embedder=payload["embedder"],
            hopfield=payload["hopfield"],
            chunks=payload["chunks"],
            memory_matrix=payload["memory_matrix"],
        )
