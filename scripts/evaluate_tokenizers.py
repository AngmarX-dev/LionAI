from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lionai.data.tokenizer_evaluation import evaluate_tokenizers


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure candidate tokenizer lengths for LionAI.")
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    report = evaluate_tokenizers(args.input_dir)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Recommended configuration:", report["recommended_configuration"])
    for vocab, candidate in report["candidates"].items():
        holdout = candidate["splits"]["holdout"]["combined_sequence_tokens"]
        print(
            f"vocab={vocab} actual={candidate['actual_vocab_size']} "
            f"model_bytes={candidate['tokenizer_model_bytes']} "
            f"holdout_p95={holdout['p95']} holdout_p99={holdout['p99']} "
            f"max={holdout['max']} overflow_2048={holdout['context_overflow']['2048']['rate']} "
            f"overflow_4096={holdout['context_overflow']['4096']['rate']}"
        )
    print("Training gate:", report["training_gate"])


if __name__ == "__main__":
    main()
