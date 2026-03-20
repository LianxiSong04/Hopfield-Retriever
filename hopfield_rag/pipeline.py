from __future__ import annotations

from dataclasses import dataclass

from .index import RagIndex


@dataclass
class RagResponse:
    question: str
    answer: str
    context: list[str]


class HopfieldRAG:
    def __init__(self, index: RagIndex) -> None:
        self.index = index

    def ask(self, question: str, top_k: int = 3) -> RagResponse:
        retrieved = self.index.retrieve(question, top_k=top_k)
        context = [
            f"[{chunk.doc_id}] score={result.score:.4f}\n{chunk.text}"
            for chunk, result in retrieved
        ]

        # This baseline returns extractive context and a synthetic summary.
        answer_lines = [
            "Retrieved evidence using Modern Hopfield associative updates:",
            *[f"- {line.splitlines()[0]}" for line in context],
        ]
        answer = "\n".join(answer_lines)

        return RagResponse(question=question, answer=answer, context=context)
