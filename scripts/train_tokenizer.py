"""Train and benchmark optional SentencePiece tokenizers from the train split only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from lionai.tokenizer import train_and_benchmark

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "lionai/data/scratch/split_manifest.json")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "lionai/data/scratch")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts/tokenizer")
    parser.add_argument("--vocab-sizes", default="8000,12000")
    parser.add_argument("--model-types", default="unigram,bpe")
    args = parser.parse_args()
    report = train_and_benchmark(
        args.manifest,
        args.data_dir,
        args.output_dir,
        [int(value) for value in args.vocab_sizes.split(",")],
        args.model_types.split(","),
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
