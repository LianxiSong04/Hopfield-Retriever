from __future__ import annotations

import argparse
from pathlib import Path

from .chunking import load_text_documents
from .index import RagIndex
from .pipeline import HopfieldRAG


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="RAG with Modern Hopfield retrieval")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest = subparsers.add_parser("ingest", help="Ingest text files into a Hopfield index")
    ingest.add_argument("inputs", nargs="+", help="Paths to .txt/.md files")
    ingest.add_argument("--index-path", default=".rag/index.pkl", help="Where to store the index")
    ingest.add_argument("--chunk-size", type=int, default=400)
    ingest.add_argument("--overlap", type=int, default=80)
    ingest.add_argument("--beta", type=float, default=8.0)

    ask = subparsers.add_parser("ask", help="Query an existing Hopfield index")
    ask.add_argument("question", help="Question to query")
    ask.add_argument("--index-path", default=".rag/index.pkl", help="Path to an existing index")
    ask.add_argument("--top-k", type=int, default=3)

    return parser


def cmd_ingest(args: argparse.Namespace) -> None:
    inputs = [str(Path(p)) for p in args.inputs]
    documents = load_text_documents(inputs)

    index = RagIndex.build(
        documents=documents,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        beta=args.beta,
    )
    index.save(args.index_path)

    print(f"Indexed {len(index.chunks)} chunks from {len(documents)} files -> {args.index_path}")


def cmd_ask(args: argparse.Namespace) -> None:
    index = RagIndex.load(args.index_path)
    rag = HopfieldRAG(index)
    response = rag.ask(args.question, top_k=args.top_k)

    print("\n=== Answer ===")
    print(response.answer)

    print("\n=== Retrieved Context ===")
    for i, block in enumerate(response.context, start=1):
        print(f"\n[{i}]\n{block}")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "ingest":
        cmd_ingest(args)
    elif args.command == "ask":
        cmd_ask(args)
    else:
        raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()
