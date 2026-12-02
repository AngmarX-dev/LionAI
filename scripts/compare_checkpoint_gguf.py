"""Compare PyTorch checkpoint and GGUF runtime on identical greedy prompts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
from typing import Any

import sentencepiece as spm
import torch

from lionai.scratch_model import LionDecoder, ScratchConfig
from lionai.tokenizer import normalize_text
from lionai.structure_validation import extract_json_object, validate_project_tree

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = [
    ("python-web", "Create a Python Flask web platform with authentication, database, REST API, tests, Docker, and documentation."),
    ("rust-cli", "Create a cross-platform Rust command-line backup utility with configuration, file scanning, restore support, tests, and documentation."),
    ("godot-game", "Create a 2D cooperative puzzle game in Godot 4 with scenes, scripts, assets, audio, UI, and automated tests."),
]


def generate_torch(model: Any, processor: Any, prompt: str, context_size: int,
                   max_tokens: int, device: Any) -> tuple[str, int, str]:
    full_prompt = normalize_text("<|user|>\n" + prompt + "\n<|assistant|>\n")
    ids = processor.encode(full_prompt, out_type=int)
    generated: list[int] = []
    stop_reason = "max_tokens"
    model.eval()
    with torch.no_grad():
        for _ in range(max_tokens):
            inputs = torch.tensor([ids[-context_size:]], dtype=torch.long, device=device)
            token_id = int(model(inputs)[0, -1].argmax().item())
            if token_id == processor.eos_id():
                stop_reason = "eos"
                break
            generated.append(token_id)
            ids.append(token_id)
    return processor.decode(generated), len(generated), stop_reason


def generate_gguf(cli: Path, model: Path, prompt: str, context_size: int,
                  max_tokens: int, threads: int) -> tuple[str, int, str]:
    full_prompt = normalize_text("<|user|>\n" + prompt + "\n<|assistant|>\n")
    command = [
        str(cli), "--model", str(model), "--prompt", full_prompt,
        "--n-predict", str(max_tokens), "--ctx-size", str(context_size),
        "--temp", "0", "--top-k", "1", "--top-p", "1",
        "--threads", str(threads), "--no-display-prompt", "--single-turn",
    ]
    completed = subprocess.run(command, capture_output=True, text=True, timeout=180, check=False)
    return completed.stdout, completed.returncode, completed.stderr[-2000:]


def parse_and_validate(text: str) -> tuple[dict[str, Any] | None, str, str | None]:
    """Classify generation failures without conflating truncation and bad schemas."""
    try:
        payload = extract_json_object(text)
    except json.JSONDecodeError as exc:
        return None, "malformed_json", str(exc)
    except ValueError as exc:
        message = str(exc)
        if "incomplete JSON object" in message:
            return None, "incomplete_json", message
        return None, "no_json", message

    try:
        validate_project_tree(payload)
    except ValueError as exc:
        return payload, "schema_invalid", str(exc)
    return payload, "valid", None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--llama-cli", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=448,
                        help="Generation budget; default leaves room inside the 512-token context.")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/evaluation/checkpoint-gguf-comparison.json")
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

    results = []
    for case_id, prompt in PROMPTS:
        torch_text, torch_generated_tokens, torch_stop_reason = generate_torch(
            model, processor, prompt, config.context_size, args.max_tokens, device
        )
        gguf_text, returncode, stderr = generate_gguf(
            args.llama_cli, args.gguf, prompt, config.context_size,
            args.max_tokens, args.threads,
        )
        torch_payload, torch_status, torch_error = parse_and_validate(torch_text)
        if returncode == 0:
            gguf_payload, gguf_status, gguf_error = parse_and_validate(gguf_text)
        else:
            gguf_payload, gguf_status, gguf_error = None, "runtime_error", "llama.cpp process failed"
        # llama-cli does not expose a stable machine-readable stop reason in this invocation.
        # Keep that uncertainty explicit instead of labeling every incomplete response truncated.
        gguf_stop_reason = "unknown"
        torch_paths = {(item["path"], item["kind"]) for item in torch_payload["files"]} if torch_status == "valid" else set()
        gguf_paths = {(item["path"], item["kind"]) for item in gguf_payload["files"]} if gguf_status == "valid" else set()
        union = torch_paths | gguf_paths
        results.append({
            "case_id": case_id,
            "llama_cli_returncode": returncode,
            "torch_json_valid": torch_status == "valid",
            "gguf_json_valid": gguf_status == "valid",
            "torch_status": torch_status,
            "gguf_status": gguf_status,
            "torch_generated_tokens": torch_generated_tokens,
            "torch_stop_reason": torch_stop_reason,
            "torch_token_limit_reached": torch_stop_reason == "max_tokens",
            "gguf_stop_reason": gguf_stop_reason,
            "same_project_name": bool(torch_payload and gguf_payload and
                                      torch_payload["project_name"] == gguf_payload["project_name"]),
            "same_json_structure": bool(torch_payload and gguf_payload and torch_payload == gguf_payload),
            "path_set_jaccard": len(torch_paths & gguf_paths) / max(1, len(union)),
            "torch_error": torch_error,
            "gguf_error": gguf_error,
            "llama_stderr_tail": stderr,
            "torch_output": torch_text[-8000:],
            "gguf_output": gguf_text[-8000:],
        })

    report = {
        "checkpoint_epoch": checkpoint.get("epoch"),
        "device": device_name,
        "decoding": "greedy (temperature 0, top-k 1)",
        "cases": results,
        "summary": {
            "total": len(results),
            "both_valid": sum(item["torch_json_valid"] and item["gguf_json_valid"] for item in results),
            "identical_json": sum(item["same_json_structure"] for item in results),
            "mean_path_jaccard": round(sum(item["path_set_jaccard"] for item in results) / max(1, len(results)), 4),
        },
        "note": ("Outputs are classified as valid, incomplete_json, malformed_json, no_json, "
                 "schema_invalid, or runtime_error. incomplete_json is not automatically proof "
                 "of a token-limit hit. PyTorch reports its exact stop reason; llama-cli stop "
                 "reason remains unknown in this invocation. Small numeric differences may "
                 "change greedy token choices near ties."),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    print(f"Full report: {args.output}")
    return 0 if report["summary"]["both_valid"] == len(results) else 2


if __name__ == "__main__":
    raise SystemExit(main())
