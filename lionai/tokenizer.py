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


def load_split_texts(
    manifest_path: Path,
    data_dir: Path,
    split: str,
) -> list[dict[str, str]]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("evaluation_file_included") is not False:
        raise ValueError("manifest must explicitly exclude evaluation files")
    rows = [row for row in manifest.get("records_manifest", []) if row.get("split") == split]
    if not rows:
        raise ValueError(f"split '{split}' is empty")
    cache: dict[str, dict[str, dict[str, Any]]] = {}
    texts: list[dict[str, str]] = []
    for row in rows:
        filename = row.get("source_file")
        if not isinstance(filename, str) or Path(filename).name != filename:
            raise ValueError(f"unsafe or missing source_file: {filename!r}")
        if filename not in cache:
            path = data_dir / filename
            records: dict[str, dict[str, Any]] = {}
            for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if not line.strip():
                    continue
                record = json.loads(line)
                record_id = record.get("id")
                if not isinstance(record_id, str) or record_id in records:
                    raise ValueError(f"invalid or duplicate ID in {filename}:{line_no}")
                records[record_id] = record
            cache[filename] = records
        record = cache[filename].get(row["id"])
        if record is None:
            raise ValueError(f"manifest ID {row['id']!r} missing from {filename}")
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
        texts.append({
            "id": row["id"],
            "text": normalize_text(text),
            "language": str(row.get("language") or "unspecified"),
            "kind": str(row.get("kind") or "unknown"),
        })
    return texts


def fertility(processor: Any, rows: list[dict[str, str]]) -> dict[str, Any]:
    buckets: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        pieces = processor.encode(row["text"], out_type=int)
        words = max(1, len(row["text"].split()))
        buckets[row["language"]].append(len(pieces) / words)
        buckets[row["kind"]].append(len(pieces) / words)
        buckets["all"].append(len(pieces) / words)
    return {
        key: {"samples": len(values), "mean_pieces_per_whitespace_word": round(sum(values) / len(values), 4)}
        for key, values in sorted(buckets.items())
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

    train_rows = load_split_texts(manifest_path, data_dir, "train")
    validation_rows = load_split_texts(manifest_path, data_dir, "validation")
    output_dir.mkdir(parents=True, exist_ok=True)
    corpus = output_dir / "train.normalized.txt"
    corpus.write_text("\n".join(row["text"].replace("\n", " ") for row in train_rows) + "\n", encoding="utf-8")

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
                "train_records": len(train_rows),
                "validation_records": len(validation_rows),
                "validation_fertility": fertility(processor, validation_rows),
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
