"""Train LionAI's experimental decoder-only model from random initialization."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from lionai.training import train_scratch_model

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, required=True, help="SentencePiece .model file")
    parser.add_argument("--manifest", type=Path, default=ROOT / "lionai/data/scratch/split_manifest.json")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "lionai/data/scratch")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts/scratch-model")
    # The former 4.7M-parameter profile was useful for pipeline tests but too small
    # to learn reliable conditional project-tree generation from this corpus.
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1.5e-4)
    parser.add_argument("--context-size", type=int, default=512)
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=None, help="Optional optimizer-step cap for bounded CPU runs")
    parser.add_argument("--patience", type=int, default=3, help="Stop after this many validation checks without improvement")
    parser.add_argument("--resume-from", type=Path, default=None, help="Resume from checkpoint-last.pt")
    parser.add_argument("--checkpoint-every-steps", type=int, default=100, help="Persist a resumable checkpoint every N optimizer steps")
    parser.add_argument("--min-delta", type=float, default=0.001, help="Minimum validation-loss improvement to reset patience")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                        help="Use CUDA when available, otherwise CPU")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    report = train_scratch_model(
        args.tokenizer, args.manifest, args.data_dir, args.output_dir,
        epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.learning_rate,
        context_size=args.context_size, d_model=args.d_model, n_heads=args.heads,
        n_layers=args.layers, num_threads=args.threads, seed=args.seed, max_steps=args.max_steps,
        device=args.device, patience=args.patience, min_delta=args.min_delta,
        resume_from=args.resume_from, checkpoint_every_steps=args.checkpoint_every_steps,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
