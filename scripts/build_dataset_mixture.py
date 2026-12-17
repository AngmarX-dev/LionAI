from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lionai.data.dataset_mixer import build_mixed_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a curated/weak LionAI training mixture.")
    parser.add_argument("--curated-dir", required=True)
    parser.add_argument("--weak-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--weak-per-curated", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261217)
    args = parser.parse_args()
    report = build_mixed_dataset(
        args.curated_dir, args.weak_dir, args.output_dir,
        weak_per_curated=args.weak_per_curated, seed=args.seed,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
