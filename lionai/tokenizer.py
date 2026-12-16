"""SentencePiece tokenizer training and held-out benchmarking for LionAI scratch data."""
from __future__ import annotations

import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any


def normalize_text(value: str) -> str:
    """Apply NFKC while retaining Persian ZWNJ (U+200C)."""
    return unicodedata.normalize("NFKC", value)


def normalize_instruction_output(value: dict[str, Any]) -> dict[str, Any]:
    """Convert legacy split path lists into the canonical {path, kind} schema."""
    files = value.get("files", [])
    directories = value.get("directories", [])
    if files and all(isinstance(entry, dict) for entry in files):
        entries = list(files)
        if isinstance(directories, list):
            entries.extend({"path": path, "kind": "directory"} for path in directories)
    elif (
        isinstance(files, list)
        and all(isinstance(entry, str) for entry in files)
        and isinstance(directories, list)
        and all(isinstance(entry, str) for entry in directories)
    ):
        entries = (
            [{"path": path, "kind": "directory"} for path in directories]
            + [{"path": path, "kind": "file"} for path in files]
        )
    else:
        raise ValueError("instruction expected_output must contain path objects or separate path lists")

    normalized = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("instruction output path entries must be objects")
        path, kind = entry.get("path"), entry.get("kind")
        if not isinstance(path, str) or not path.strip() or kind not in {"file", "directory"}:
            raise ValueError(f"invalid project path entry: {entry!r}")
        normalized.append({"path": path, "kind": kind})
    if not normalized:
        raise ValueError("instruction expected_output has no file or directory paths")
    by_path = {item["path"]: item for item in normalized}
    for item in list(normalized):
        parent = item["path"].rpartition("/")[0]
        while parent:
            if parent not in by_path:
                parent_entry = {"path": parent, "kind": "directory"}
                normalized.append(parent_entry)
                by_path[parent] = parent_entry
            parent = parent.rpartition("/")[0]
    normalized.sort(key=lambda item: item["path"].casefold())
    return {
        "project_name": value.get("project_name", ""),
        "summary": value.get("summary", ""),
        "files": normalized,
    }


def _format_record(record: dict[str, Any], row: dict[str, Any]) -> dict[str, str]:
    """Build the canonical training text for one manifest-selected record."""
    if row["kind"] == "instruction":
        prompt = record.get("input")
        target = record.get("expected_output")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"instruction {row['id']} has no usable input")
        if not isinstance(target, dict):
            raise ValueError(f"instruction {row['id']} has no structured expected_output")
        normalized_target = normalize_instruction_output(target)
        serialized_target = json.dumps(normalized_target, ensure_ascii=False, sort_keys=True)
        text = f"<|user|>\n{prompt.strip()}\n<|assistant|>\n{serialized_target}"
    else:
        text = record.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"record {row['id']} has no usable text")
    return {
        "id": row["id"],
        "text": normalize_text(text),
        "language": str(row.get("language") or "unspecified"),
        "kind": str(row.get("kind") or "unknown"),
    }


def iter_split_texts(manifest_path: Path, data_dir: Path, split: str):
    """Yield split records while streaming each JSONL source file line-by-line."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("evaluation_file_included") is not False:
        raise ValueError("manifest must explicitly exclude evaluation files")
    selected: dict[str, dict[str, dict[str, Any]]] = {}
    for row in manifest.get("records_manifest", []):
        if row.get("split") != split:
            continue
        filename = row.get("source_file")
        if not isinstance(filename, str) or Path(filename).name != filename:
            raise ValueError(f"unsafe or missing source_file: {filename!r}")
        record_id = row.get("id")
        if not isinstance(record_id, str) or not record_id:
            raise ValueError(f"invalid manifest record ID: {record_id!r}")
        bucket = selected.setdefault(filename, {})
        if record_id in bucket:
            raise ValueError(f"duplicate manifest ID {record_id!r} in {filename}")
        bucket[record_id] = row
    if not selected:
        raise ValueError(f"split '{split}' is empty")

    for filename, wanted in selected.items():
        path = data_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"manifest source file not found: {path}")
        found: set[str] = set()
        with path.open("r", encoding="utf-8") as source:
            for line_no, line in enumerate(source, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"invalid JSON in {filename}:{line_no}: {exc.msg}") from exc
                if not isinstance(record, dict):
                    raise ValueError(f"record in {filename}:{line_no} must be an object")
                record_id = record.get("id")
                if not isinstance(record_id, str):
                    raise ValueError(f"invalid record ID in {filename}:{line_no}")
                if record_id not in wanted:
                    continue
                if record_id in found:
                    raise ValueError(f"duplicate ID {record_id!r} in {filename}:{line_no}")
                found.add(record_id)
                yield _format_record(record, wanted[record_id])
        missing = set(wanted) - found
        if missing:
            raise ValueError(f"manifest IDs missing from {filename}: {sorted(missing)[:5]}")


def load_split_texts(manifest_path: Path, data_dir: Path, split: str) -> list[dict[str, str]]:
    """Compatibility wrapper for callers that explicitly need an in-memory list."""
    return list(iter_split_texts(manifest_path, data_dir, split))


def fertility(processor: Any, rows) -> dict[str, Any]:
    """Compute mean tokenizer fertility incrementally without storing all samples."""
    totals: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    for row in rows:
        pieces = processor.encode(row["text"], out_type=int)
        words = max(1, len(row["text"].split()))
        ratio = len(pieces) / words
        for key in (row["language"], row["kind"], "all"):
            totals[key][0] += ratio
            totals[key][1] += 1
    return {
        key: {
            "samples": int(values[1]),
            "mean_pieces_per_whitespace_word": round(values[0] / values[1], 4),
        }
        for key, values in sorted(totals.items())
    }


def _train_sentencepiece_with_vocab_fallback(spm: Any, trainer_args: dict[str, Any]) -> tuple[int, int]:
    """Retry with a larger vocabulary when the corpus alphabet cannot fit."""
    requested = int(trainer_args["vocab_size"])
    current = requested
    for attempt in range(3):
        trainer_args["vocab_size"] = current
        try:
            spm.SentencePieceTrainer.train(**trainer_args)
            return requested, current
        except RuntimeError as exc:
            match = re.search(r"(?:Vocabulary size is smaller than required_chars[.] )?([0-9]+) vs ([0-9]+)", str(exc))
            if not match or attempt == 2:
                raise
            required = int(match.group(2))
            if required <= current:
                raise
            current = max(required + 64, current * 2)
    raise RuntimeError("SentencePiece vocabulary retry limit exceeded")


def train_and_benchmark(
    manifest_path: Path,
    data_dir: Path,
    output_dir: Path,
    vocab_sizes: list[int],
    model_types: list[str],
) -> dict[str, Any]:
    try:
        import sentencepiece as spm
    except ImportError as exc:
        raise RuntimeError(
            "SentencePiece is optional. Install it with: pip install -e '.[tokenizer]'"
        ) from exc

    output_dir.mkdir(parents=True, exist_ok=True)
    corpus = output_dir / "train.normalized.txt"
    train_records = 0
    with corpus.open("w", encoding="utf-8", newline="\n") as target:
        for row in iter_split_texts(manifest_path, data_dir, "train"):
            target.write(row["text"].replace("\n", " "))
            target.write("\n")
            train_records += 1
    if train_records == 0:
        raise ValueError("split 'train' is empty")
    validation_records = sum(
        1 for _ in iter_split_texts(manifest_path, data_dir, "validation")
    )
    if validation_records == 0:
        raise ValueError("split 'validation' is empty")

    results: list[dict[str, Any]] = []
    for model_type in model_types:
        if model_type not in {"unigram", "bpe"}:
            raise ValueError(f"unsupported model type: {model_type}")
        for vocab_size in vocab_sizes:
            if vocab_size < 300:
                raise ValueError("vocab size must be at least 300 when byte fallback is enabled")
            prefix = output_dir / f"lionai-{model_type}-{vocab_size}"
            trainer_args = {
                "input": str(corpus),
                "model_prefix": str(prefix),
                "model_type": model_type,
                "vocab_size": vocab_size,
                "character_coverage": 1.0,
                "byte_fallback": True,
                "normalization_rule_name": "identity",
                "add_dummy_prefix": False,
                "remove_extra_whitespaces": False,
                "hard_vocab_limit": False,
                "pad_id": 0,
                "bos_id": 1,
                "eos_id": 2,
                "unk_id": 3,
                "pad_piece": "<pad>",
                "bos_piece": "<s>",
                "eos_piece": "</s>",
                "unk_piece": "<unk>",
                "user_defined_symbols": ["<|user|>", "<|assistant|>", "<|project|>"],
                "shuffle_input_sentence": False,
                "num_threads": 1,
            }
            requested_vocab, effective_vocab = _train_sentencepiece_with_vocab_fallback(
                spm, trainer_args
            )
            processor = spm.SentencePieceProcessor(model_file=str(prefix) + ".model")
            results.append({
                "model_type": model_type,
                "requested_vocab_size": requested_vocab,
                "effective_vocab_size": effective_vocab,
                "actual_vocab_size": processor.get_piece_size(),
                "model_file": prefix.name + ".model",
                "vocab_file": prefix.name + ".vocab",
                "train_records": train_records,
                "validation_records": validation_records,
                "validation_fertility": fertility(
                    processor, iter_split_texts(manifest_path, data_dir, "validation")
                ),
                "normalization": "NFKC pre-normalization + SentencePiece identity",
                "zwnj_preserved": True,
                "byte_fallback": True,
            })
    report = {
        "format_version": 2,
        "dataset_manifest": str(manifest_path),
        "train_records": len(train_rows),
        "validation_records": len(validation_rows),
        "evaluation_file_used": False,
        "instruction_targets_included": True,
        "results": results,
        "warning": "Experimental tokenizer measurements; these are not model-quality results.",
        "vocabulary_auto_expansion": "Retry up to twice when the corpus character alphabet exceeds the requested vocabulary.",
    }
    (output_dir / "benchmark.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report
