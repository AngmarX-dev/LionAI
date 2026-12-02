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
from lionai.structure_validation import extract_json_object, validate_project_tree

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = [
    ("python-web", "Create a Python Flask web platform with authentication, database, REST API, tests, Docker, and documentation."),
    ("rust-cli", "Create a cross-platform Rust command-line backup utility with configuration, file scanning, restore support, tests, and documentation."),
    ("godot-game", "Create a 2D cooperative puzzle game in Godot 4 with scenes, scripts, assets, audio, UI, and automated tests."),
]


def generate_torch(model: Any, processor: Any, prompt: str, context_size: int,
                   max_tokens: int, device: Any) -> str:
    ids = processor.encode("<|user|>\n" + prompt + "\n<|assistant|>\n", out_type=int)
    generated: list[int] = []
    model.eval()
    with torch.no_grad():
        for _ in range(max_tokens):
            inputs = torch.tensor([ids[-context_size:]], dtype=torch.long, device=device)
            token_id = int(model(inputs)[0, -1].argmax().item())
            if token_id == processor.eos_id():
                break
            generated.append(token_id)
            ids.append(token_id)
    return processor.decode(generated)


def generate_gguf(cli: Path, model: Path, prompt: str, context_size: int,
                  max_tokens: int, threads: int) -> tuple[str, int, str]:
    full_prompt = "<|user|>\n" + prompt + "\n<|assistant|>\n"
    command = [
        str(cli), "--model", str(model), "--prompt", full_prompt,
        "--n-predict", str(max_tokens), "--ctx-size", str(context_size),
        "--temp", "0", "--top-k", "1", "--top-p", "1",
        "--threads", str(threads), "--no-display-prompt", "--single-turn",
    ]
    completed = subprocess.run(command, capture_output=True, text=True, timeout=180, check=False)
    return completed.stdout, completed.returncode, completed.stderr[-2000:]


def parse_and_validate(text: str) -> tuple[dict[str, Any] | None, str | None]:
    try:
        payload = extract_json_object(text)
        validate_project_tree(payload)
        return payload, None
    except (ValueError, json.JSONDecodeError) as exc:
        return None, str(exc)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--llama-cli", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=256)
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
        torch_text = generate_torch(model, processor, prompt, config.context_size,
                                    args.max_tokens, device)
        gguf_text, returncode, stderr = generate_gguf(
            args.llama_cli, args.gguf, prompt, config.context_size,
            args.max_tokens, args.threads,
        )
        torch_payload, torch_error = parse_and_validate(torch_text)
        gguf_payload, gguf_error = parse_and_validate(gguf_text) if returncode == 0 else (None, "llama.cpp process failed")
        torch_paths = {(item["path"], item["kind"]) for item in torch_payload["files"]} if torch_payload else set()
        gguf_paths = {(item["path"], item["kind"]) for item in gguf_payload["files"]} if gguf_payload else set()
        union = torch_paths | gguf_paths
        results.append({
            "case_id": case_id,
            "llama_cli_returncode": returncode,
            "torch_json_valid": torch_payload is not None,
            "gguf_json_valid": gguf_payload is not None,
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
        "note": "This compares outputs on identical prompts; small numeric differences may still change greedy token choices near ties.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    print(f"Full report: {args.output}")
    return 0 if report["summary"]["both_valid"] == len(results) else 2


if __name__ == "__main__":
    raise SystemExit(main())
