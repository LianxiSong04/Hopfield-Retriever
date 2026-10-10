"""Download BEIR datasets (parquet corpus/queries + tsv qrels) from the Hugging Face Hub into data/beir."""
from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=["scifact", "nfcorpus", "arguana", "fiqa"])
    parser.add_argument("--root", default="data/beir")
    args = parser.parse_args()

    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    for name in args.datasets:
        for repo, sub in [(f"BeIR/{name}", name), (f"BeIR/{name}-qrels", f"{name}-qrels")]:
            path = snapshot_download(repo_id=repo, repo_type="dataset", local_dir=str(root / sub))
            print(f"{repo} -> {path}")


if __name__ == "__main__":
    main()
