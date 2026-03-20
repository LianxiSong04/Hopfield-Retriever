from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Iterable


@dataclass
class Document:
    doc_id: str
    text: str


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str


def load_text_documents(paths: Iterable[str]) -> list[Document]:
    docs: list[Document] = []
    for path_str in paths:
        path = Path(path_str)
        text = path.read_text(encoding="utf-8")
        docs.append(Document(doc_id=path.name, text=text))
    return docs


def _word_count(text: str) -> int:
    return len(text.split())


def _split_sentences(paragraph: str) -> list[str]:
    # Simple rule-based splitter to avoid external NLP dependencies.
    parts = re.split(r"(?<=[.!?])\s+", paragraph.strip())
    return [part.strip() for part in parts if part.strip()]


def _split_long_unit(unit: str, max_words: int) -> list[str]:
    words = unit.split()
    if len(words) <= max_words:
        return [unit]

    segments: list[str] = []
    for start in range(0, len(words), max_words):
        segments.append(" ".join(words[start : start + max_words]))
    return segments


def _build_units(text: str, chunk_size: int) -> list[str]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    units: list[str] = []

    for paragraph in paragraphs:
        sentences = _split_sentences(paragraph)
        if not sentences:
            sentences = [paragraph]

        for sentence in sentences:
            units.extend(_split_long_unit(sentence, max_words=chunk_size))

    return units


def _pack_units(units: list[str], chunk_size: int, overlap: int) -> list[str]:
    if not units:
        return []

    chunks: list[str] = []
    idx = 0

    while idx < len(units):
        cursor = idx
        current_units: list[str] = []
        current_words = 0

        while cursor < len(units):
            unit = units[cursor]
            unit_words = _word_count(unit)

            if current_units and current_words + unit_words > chunk_size:
                break

            current_units.append(unit)
            current_words += unit_words
            cursor += 1

        chunk_text_value = " ".join(current_units).strip()
        if not chunk_text_value:
            break

        chunks.append(chunk_text_value)

        if cursor >= len(units):
            break

        if overlap <= 0:
            idx = cursor
            continue

        overlap_words = 0
        back = cursor - 1
        while back >= idx and overlap_words < overlap:
            overlap_words += _word_count(units[back])
            back -= 1

        # Ensure forward progress even when overlap is very large.
        idx = max(back + 1, idx + 1)

    return chunks


def chunk_text(doc: Document, chunk_size: int = 400, overlap: int = 80) -> list[Chunk]:
    if not doc.text.strip():
        return []

    safe_chunk_size = max(20, chunk_size)
    safe_overlap = max(0, overlap)

    units = _build_units(doc.text, chunk_size=safe_chunk_size)
    packed = _pack_units(units, chunk_size=safe_chunk_size, overlap=safe_overlap)

    return [
        Chunk(chunk_id=f"{doc.doc_id}::{i}", doc_id=doc.doc_id, text=text)
        for i, text in enumerate(packed)
    ]


def chunk_documents(documents: Iterable[Document], chunk_size: int = 400, overlap: int = 80) -> list[Chunk]:
    all_chunks: list[Chunk] = []
    for doc in documents:
        all_chunks.extend(chunk_text(doc, chunk_size=chunk_size, overlap=overlap))
    return all_chunks
