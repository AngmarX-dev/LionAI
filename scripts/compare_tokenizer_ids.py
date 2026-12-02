"""Compare SentencePiece token IDs with the tokenizer embedded in a GGUF model."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from lionai.tokenizer import normalize_text


DEFAULT_PROMPTS = [
    {"name": "user_marker_only", "text": "<|user|>"},
    {"name": "user_marker_newline", "text": "<|user|>\\n"},
    {"name": "user_marker_plain_text", "text": "<|user|>X"},
    {"name": "assistant_marker_only", "text": "<|assistant|>"},
    {"name": "assistant_marker_newline", "text": "<|assistant|>\\n"},
    {"name": "plain_newline", "text": "\\n"},
    {"name": "plain_text", "text": "X"},
    {
        "name": "english_project_request",
        "text": "<|user|>\nCreate a Python Flask project with authentication, database, API and tests.\n<|assistant|>\n",
    },
    {
        "name": "persian_project_request",
        "text": "<|user|>\nیک پروژهٔ پایتون برای مدیریت عکس‌ها با پوشه‌بندی، پایگاه داده و آزمون بساز.\n<|assistant|>\n",
    },
    {
        "name": "mixed_paths_and_code",
        "text": "<|user|>\nBuild a Rust CLI: src/main.rs, Cargo.toml, README.md, tests/. Preserve UTF-8 و نیم‌فاصله.\n<|assistant|>\n",
    },
    {
        "name": "special_tokens_and_punctuation",
        "text": "<|user|>\nReturn JSON: {\"project_name\":\"demo-app\",\"files\":[]}\n<|assistant|>\n",
    },
]


def parse_token_ids(stdout: str) -> list[int]:
    """Read llama-tokenize's --ids Python-list output, ignoring surrounding logs."""
    matches = re.findall(r"(?m)^\s*(\[[0-9,\s]*\])\s*$", stdout)
    if not matches:
        raise ValueError(f"could not find a token ID list in llama-tokenize output: {stdout[:500]!r}")
    value = json.loads(matches[-1])
    if not isinstance(value, list) or any(type(token) is not int for token in value):
        raise ValueError("llama-tokenize returned a non-integer token ID list")
    return value


def first_difference(left: list[int], right: list[int]) -> dict[str, Any] | None:
    for index, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return {"index": index, "sentencepiece_id": a, "llama_cpp_id": b}
    if len(left) != len(right):
        return {
            "index": min(len(left), len(right)),
            "sentencepiece_id": left[len(right)] if len(left) > len(right) else None,
            "llama_cpp_id": right[len(left)] if len(right) > len(left) else None,
            "reason": "token_count_mismatch",
        }
    return None


def tokenize_with_llama(
    executable: Path,
    model_path: Path,
    prompt: str,
) -> list[int]:
    with tempfile.TemporaryDirectory(prefix="lionai-tokenizer-") as directory:
        prompt_path = Path(directory) / "prompt.txt"
        prompt_path.write_text(prompt, encoding="utf-8", newline="")
        command = [
            str(executable),
            "-m", str(model_path),
            "-f", str(prompt_path),
            "--ids",
            "--no-escape",
            "--no-bos",
            "--log-disable",
        ]
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if completed.returncode != 0:
            raise RuntimeError(
                f"llama-tokenize exited with {completed.returncode}: "
                f"{completed.stderr[-2000:]} {completed.stdout[-1000:]}"
            )
        return parse_token_ids(completed.stdout)


def run_comparison(
    tokenizer_path: Path,
    gguf_path: Path,
    llama_tokenize: Path,
    prompts: list[dict[str, str]],
) -> dict[str, Any]:
    try:
        import sentencepiece as spm
    except ImportError as exc:
        raise RuntimeError("Install SentencePiece with: pip install -e '.[tokenizer]'") from exc

    processor = spm.SentencePieceProcessor(model_file=str(tokenizer_path))
    results: list[dict[str, Any]] = []
    for item in prompts:
        name, raw_text = item["name"], item["text"]
        normalized = normalize_text(raw_text)
        sentencepiece_ids = processor.encode(normalized, out_type=int)
        llama_ids = tokenize_with_llama(llama_tokenize, gguf_path, normalized)
        mismatch = first_difference(sentencepiece_ids, llama_ids)
        if mismatch is not None:
            for field, token_id_key in (
                ("sentencepiece_piece", "sentencepiece_id"),
                ("llama_cpp_piece", "llama_cpp_id"),
            ):
                token_id = mismatch.get(token_id_key)
                mismatch[field] = processor.id_to_piece(token_id) if token_id is not None else None
        results.append({
            "name": name,
            "exact_match": mismatch is None,
            "sentencepiece_token_count": len(sentencepiece_ids),
            "llama_cpp_token_count": len(llama_ids),
            "first_difference": mismatch,
            "sentencepiece_prefix": sentencepiece_ids[:32],
            "llama_cpp_prefix": llama_ids[:32],
        })

    passed = all(result["exact_match"] for result in results)
    return {
        "format_version": 1,
        "passed": passed,
        "prompt_count": len(results),
        "sentencepiece_vocab_size": processor.get_piece_size(),
        "gguf_model": str(gguf_path),
        "tokenizer_model": str(tokenizer_path),
        "normalization": "NFKC via lionai.tokenizer.normalize_text before both runtimes",
        "special_token_parsing": "enabled in llama-tokenize; SentencePiece user-defined symbols",
        "bos_policy": "disabled on both sides: GGUF add_bos_token=false and llama-tokenize --no-bos",
        "results": results,
        "note": (
            "The diagnostic cases isolate control markers from surrounding text. A pass means exact token-ID parity for these prompts only. It does not prove "
            "model-layer or logits parity. If IDs differ, inspect the first differing index, "
            "normalization, special-token handling, and GGUF tokenizer metadata before proceeding."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, required=True, help="SentencePiece .model file")
    parser.add_argument("--gguf", type=Path, required=True, help="GGUF model exported from the same checkpoint")
    parser.add_argument("--llama-tokenize", type=Path, required=True, help="llama-tokenize executable")
    parser.add_argument("--prompts", type=Path, help="Optional JSON array of {name, text} prompts")
    parser.add_argument("--output", type=Path, default=Path("artifacts/tokenizer-parity.json"))
    args = parser.parse_args()

    prompts = DEFAULT_PROMPTS
    if args.prompts:
        prompts = json.loads(args.prompts.read_text(encoding="utf-8"))
        if not isinstance(prompts, list) or not prompts:
            raise ValueError("--prompts must contain a non-empty JSON array")
        for item in prompts:
            if not isinstance(item, dict) or not isinstance(item.get("name"), str) or not isinstance(item.get("text"), str):
                raise ValueError("each prompt must contain string fields 'name' and 'text'")

    report = run_comparison(args.tokenizer, args.gguf, args.llama_tokenize, prompts)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
