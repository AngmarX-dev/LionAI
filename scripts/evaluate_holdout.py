"""Evaluate project-tree generation on the untouched holdout split."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import sentencepiece as spm
import torch

from lionai.scratch_model import LionDecoder, ScratchConfig
from lionai.tokenizer import load_split_texts

ROOT = Path(__file__).resolve().parents[1]


def extract_json(text: str) -> dict[str, Any] | None:
    """Parse exactly one JSON object; reject prefixes, suffixes and truncation."""
    try:
        value = json.loads(text.strip())
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def valid_relative_path(path: Any) -> bool:
    if not isinstance(path, str) or not path or "\\" in path or path.startswith(("/", "\\")):
        return False
    return all(part not in {"", ".", ".."} for part in path.replace("\\", "/").split("/"))


def generate(model: Any, processor: Any, prompt: str, context_size: int,
             max_new_tokens: int, device: Any) -> tuple[str, str, int]:
    ids = processor.encode(prompt, out_type=int) or [processor.bos_id()]
    generated: list[int] = []
    stop_reason = "max_new_tokens"
    model.eval()
    with torch.no_grad():
        for _ in range(max_new_tokens):
            input_ids = torch.tensor([ids[-context_size:]], dtype=torch.long, device=device)
            next_id = int(model(input_ids)[0, -1].argmax().item())
            if next_id == processor.eos_id():
                stop_reason = "eos"
                break
            generated.append(next_id)
            ids.append(next_id)
    return processor.decode(generated), stop_reason, len(generated)


def score_prediction(prediction: dict[str, Any] | None, expected: dict[str, Any]) -> dict[str, Any]:
    if prediction is None:
        return {"json_valid": False, "schema_valid": False, "name_match": False,
                "path_precision": 0.0, "path_recall": 0.0, "path_f1": 0.0,
                "parent_consistency": False}
    entries = prediction.get("files")
    paths = [item.get("path") for item in entries if isinstance(item, dict)] if isinstance(entries, list) else []
    schema_valid = (
        isinstance(prediction.get("project_name"), str) and bool(prediction["project_name"].strip())
        and isinstance(prediction.get("summary"), str) and bool(prediction["summary"].strip())
        and isinstance(entries, list) and bool(entries)
        and len(paths) == len(set(paths))
        and all(isinstance(item, dict) and valid_relative_path(item.get("path"))
                and item.get("kind") in {"file", "directory"} for item in entries)
    )
    pred_pairs = {(item["path"], item["kind"]) for item in entries
                  if isinstance(item, dict) and valid_relative_path(item.get("path"))
                  and item.get("kind") in {"file", "directory"}}
    true_pairs = {(item["path"], item["kind"]) for item in expected.get("files", [])}
    overlap = len(pred_pairs & true_pairs)
    precision = overlap / max(1, len(pred_pairs))
    recall = overlap / max(1, len(true_pairs))
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    pred_dirs = {path for path, kind in pred_pairs if kind == "directory"}
    parent_ok = True
    for path, _ in pred_pairs:
        parts = path.split("/")
        for index in range(1, len(parts)):
            if "/".join(parts[:index]) not in pred_dirs:
                parent_ok = False
                break
    return {
        "json_valid": True,
        "schema_valid": schema_valid,
        "name_match": str(prediction.get("project_name", "")).casefold()
                      == str(expected.get("project_name", "")).casefold(),
        "path_precision": precision,
        "path_recall": recall,
        "path_f1": f1,
        "parent_consistency": parent_ok,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "artifacts/scratch-model/checkpoint-best.pt")
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=ROOT / "lionai/data/scratch/split_manifest.json")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "lionai/data/scratch")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/evaluation/holdout-report.json")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device_name = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device_name == "auto":
        device_name = "cpu"
    device = torch.device(device_name)

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = ScratchConfig(**checkpoint["config"])
    model = LionDecoder(config)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device)
    processor = spm.SentencePieceProcessor(model_file=str(args.tokenizer))

    rows = [row for row in load_split_texts(args.manifest, args.data_dir, "holdout")
            if row.get("kind") == "instruction"]
    if args.limit > 0:
        rows = rows[:args.limit]
    if not rows:
        raise RuntimeError("No instruction examples found in the holdout split")

    results = []
    for row in rows:
        if "<|assistant|>" not in row["text"]:
            continue
        prompt, expected_text = row["text"].split("<|assistant|>", 1)
        expected = extract_json(expected_text)
        generated, stop_reason, generated_tokens = generate(
            model, processor, prompt + "<|assistant|>\n", config.context_size,
            args.max_new_tokens, device
        )
        prediction = extract_json(generated)
        metrics = score_prediction(prediction, expected or {})
        json_diagnostic = {
            "has_opening_brace": "{" in generated,
            "starts_with_json": generated.lstrip().startswith("{"),
            "json_parseable": prediction is not None,
            "generated_characters": len(generated),
            "generated_tokens": generated_tokens,
            "stop_reason": stop_reason,
            "hit_token_limit": stop_reason == "max_new_tokens",
            "likely_truncated": stop_reason == "max_new_tokens" and prediction is None,
        }
        if generated.lstrip().startswith("{"):
            try:
                _, end = json.JSONDecoder().raw_decode(generated.lstrip())
                json_diagnostic["trailing_non_whitespace"] = bool(generated.lstrip()[end:].strip())
            except json.JSONDecodeError:
                json_diagnostic["trailing_non_whitespace"] = None
        else:
            json_diagnostic["trailing_non_whitespace"] = None
        results.append({
            "id": row["id"],
            "metrics": metrics,
            "diagnostics": json_diagnostic,
            "prompt": prompt,
            "expected_output": expected,
            "generated_output": generated[:16000],
        })

    keys = ("json_valid", "schema_valid", "name_match", "path_precision",
            "path_recall", "path_f1", "parent_consistency")
    aggregate = {
        key: round(sum(float(item["metrics"][key]) for item in results) / max(1, len(results)), 4)
        for key in keys
    }
    report = {
        "model_type": checkpoint.get("model_type"),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "split": "holdout",
        "samples_evaluated": len(results),
        "device": device_name,
        "metrics": aggregate,
        "results": results,
        "warning": "Held-out benchmark only; results do not establish broad general-purpose capability.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "results"},
                     ensure_ascii=False, indent=2))
    print(f"Full report: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
