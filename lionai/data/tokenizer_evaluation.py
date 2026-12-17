"""Train candidate SentencePiece tokenizers on train only and measure sequence lengths."""
from __future__ import annotations

import gzip
import json
import statistics
import tempfile
from pathlib import Path
from typing import Any


def _read_split(path: Path) -> list[dict[str, Any]]:
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            rows.append(json.loads(line))
    return rows


def _percentile(values: list[int], q: float) -> int:
    if not values:
        return 0
    values = sorted(values)
    index = min(len(values) - 1, max(0, round((len(values) - 1) * q)))
    return values[index]


def _length_report(values: list[int], contexts: tuple[int, ...]) -> dict[str, Any]:
    return {
        "count": len(values),
        "min": min(values, default=0),
        "p50": _percentile(values, 0.50),
        "p90": _percentile(values, 0.90),
        "p95": _percentile(values, 0.95),
        "p99": _percentile(values, 0.99),
        "max": max(values, default=0),
        "mean": round(statistics.mean(values), 2) if values else 0,
        "context_overflow": {
            str(size): {
                "count": sum(value > size for value in values),
                "rate": round(sum(value > size for value in values) / len(values), 5) if values else 0,
            }
            for size in contexts
        },
    }


def evaluate_tokenizers(dataset_dir: str | Path, vocab_sizes=(2048, 4096, 8192),
                        contexts=(512, 1024, 2048, 4096, 8192)) -> dict[str, Any]:
    try:
        import sentencepiece as spm
    except ImportError as exc:
        raise RuntimeError("Install sentencepiece to run tokenizer evaluation") from exc

    root = Path(dataset_dir)
    splits = {name: _read_split(root / f"{name}.jsonl.gz")
              for name in ("train", "validation", "holdout")}

    with tempfile.TemporaryDirectory(prefix="lionai-spm-") as temp_dir:
        temp = Path(temp_dir)
        train_text = temp / "tokenizer-training.txt"
        with train_text.open("w", encoding="utf-8", newline="\n") as out:
            for row in splits["train"]:
                out.write(row["prompt"].replace("\n", " ") + "\n")
                out.write(row["target"].replace("\n", " ") + "\n")

        candidates = {}
        for vocab_size in vocab_sizes:
            prefix = temp / f"lionai-bpe-{vocab_size}"
            spm.SentencePieceTrainer.train(
                input=str(train_text),
                model_prefix=str(prefix),
                model_type="bpe",
                vocab_size=int(vocab_size),
                character_coverage=1.0,
                hard_vocab_limit=False,
                pad_id=0,
                unk_id=1,
                bos_id=2,
                eos_id=3,
                num_threads=2,
                shuffle_input_sentence=False,
                minloglevel=2,
            )
            processor = spm.SentencePieceProcessor(model_file=str(prefix) + ".model")
            per_split = {}
            for split_name, rows in splits.items():
                prompt_lengths = []
                target_lengths = []
                combined_lengths = []
                for row in rows:
                    prompt_ids = processor.encode(row["prompt"], out_type=int)
                    target_ids = processor.encode(row["target"], out_type=int)
                    prompt_lengths.append(len(prompt_ids))
                    target_lengths.append(len(target_ids))
                    combined_lengths.append(len(prompt_ids) + len(target_ids) + 8)
                per_split[split_name] = {
                    "prompt_tokens": _length_report(prompt_lengths, tuple(contexts)),
                    "target_tokens": _length_report(target_lengths, tuple(contexts)),
                    "combined_sequence_tokens": _length_report(combined_lengths, tuple(contexts)),
                }
            candidates[str(vocab_size)] = {
                "actual_vocab_size": processor.get_piece_size(),
                "tokenizer_model_bytes": Path(str(prefix) + ".model").stat().st_size,
                "splits": per_split,
            }

    eligible = []
    for vocab_size in map(str, vocab_sizes):
        holdout = candidates[vocab_size]["splits"]["holdout"]["combined_sequence_tokens"]
        for context in contexts:
            if holdout["context_overflow"][str(context)]["rate"] <= 0.01:
                eligible.append({
                    "vocab_size": int(vocab_size),
                    "context_length": int(context),
                    "overflow_rate": holdout["context_overflow"][str(context)]["rate"],
                })
                break

    # Prefer the smallest context that meets the holdout coverage threshold,
    # then the smallest vocabulary at that context.
    recommended = None
    if eligible:
        recommended = min(eligible, key=lambda x: (x["context_length"], x["vocab_size"]))

    return {
        "schema_version": 1,
        "method": "SentencePiece BPE; tokenizer trained only on train split; validation/holdout used only for measurement",
        "vocab_candidates": list(vocab_sizes),
        "context_candidates": list(contexts),
        "candidates": candidates,
        "eligible_configurations": eligible,
        "recommended_configuration": recommended,
        "recommendation_note": (
            "Smallest context, then smallest vocabulary, with <=1% holdout sequence overflow."
            if recommended else
            "No tested configuration meets <=1% holdout sequence overflow; revise data limits or expand context candidates."
        ),
        "training_gate": "REQUIRES_REVIEW_AND_INDEPENDENT_REQUIREMENT_EVALUATION",
    }
