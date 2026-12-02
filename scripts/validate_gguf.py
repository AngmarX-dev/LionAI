"""Verify GGUF tensor and tokenizer fidelity against a PyTorch checkpoint."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
from typing import Any

import numpy as np
import sentencepiece as spm
import torch
import gguf

ROOT = Path(__file__).resolve().parents[1]


def expected_tensors(state: dict[str, Any], layer_count: int) -> dict[str, np.ndarray]:
    mapping = {
        "token_embd.weight": "embed_tokens.weight",
        "output_norm.weight": "norm.weight",
        "output.weight": "lm_head.weight",
    }
    for index in range(layer_count):
        src = f"layers.{index}."
        dst = f"blk.{index}."
        mapping.update({
            dst + "attn_norm.weight": src + "input_layernorm.weight",
            dst + "attn_q.weight": src + "self_attn.q_proj.weight",
            dst + "attn_k.weight": src + "self_attn.k_proj.weight",
            dst + "attn_v.weight": src + "self_attn.v_proj.weight",
            dst + "attn_output.weight": src + "self_attn.o_proj.weight",
            dst + "ffn_norm.weight": src + "post_attention_layernorm.weight",
            dst + "ffn_gate.weight": src + "mlp.gate_proj.weight",
            dst + "ffn_up.weight": src + "mlp.up_proj.weight",
            dst + "ffn_down.weight": src + "mlp.down_proj.weight",
        })
    return {
        target: state[source].detach().cpu().numpy().astype(np.float32, copy=False)
        for target, source in mapping.items()
    }


def field_value(reader: Any, key: str) -> Any:
    field = reader.get_field(key)
    return None if field is None else field.contents()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--llama-cli", type=Path, default=None)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/evaluation/gguf-validation.json")
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if checkpoint.get("model_type") != "lionai_decoder_scratch":
        raise ValueError("Unsupported checkpoint model_type")
    config = checkpoint["config"]
    processor = spm.SentencePieceProcessor(model_file=str(args.tokenizer))
    if processor.get_piece_size() != int(config["vocab_size"]):
        raise ValueError("Checkpoint and SentencePiece vocabulary sizes differ")

    reader = gguf.GGUFReader(str(args.gguf))
    actual = {tensor.name: tensor for tensor in reader.tensors}
    expected = expected_tensors(checkpoint["model_state_dict"], int(config["n_layers"]))
    missing = sorted(set(expected) - set(actual))
    mismatched = []
    for name, reference in expected.items():
        if name not in actual:
            continue
        value = actual[name].data
        if value.shape != reference.shape or not np.array_equal(value, reference):
            mismatched.append({
                "name": name,
                "checkpoint_shape": list(reference.shape),
                "gguf_shape": list(value.shape),
                "max_abs_error": float(np.max(np.abs(value - reference))) if value.shape == reference.shape else None,
            })

    expected_tokens = [processor.id_to_piece(i) for i in range(processor.get_piece_size())]
    actual_tokens = field_value(reader, "tokenizer.ggml.tokens")
    tokens_match = actual_tokens == expected_tokens
    expected_scores = [float(processor.get_score(i)) for i in range(processor.get_piece_size())]
    actual_scores = field_value(reader, "tokenizer.ggml.scores")
    scores_match = actual_scores is not None and np.allclose(actual_scores, expected_scores, rtol=0.0, atol=1e-6)
    expected_types = [int(gguf.TokenType.NORMAL)] * len(expected_tokens)
    if processor.unk_id() >= 0:
        expected_types[processor.unk_id()] = int(gguf.TokenType.UNKNOWN)
    for token_id in (processor.pad_id(), processor.bos_id(), processor.eos_id()):
        if token_id >= 0:
            expected_types[token_id] = int(gguf.TokenType.CONTROL)
    for token_id, piece in enumerate(expected_tokens):
        if piece.startswith("<0x") and piece.endswith(">"):
            expected_types[token_id] = int(gguf.TokenType.BYTE)
        elif piece in {"<|user|>", "<|assistant|>", "<|project|>"}:
            expected_types[token_id] = int(gguf.TokenType.USER_DEFINED)
    actual_types = field_value(reader, "tokenizer.ggml.token_type")
    types_match = actual_types == expected_types
    metadata_checks = {
        "architecture": field_value(reader, "general.architecture") == "llama",
        "vocab_size": int(field_value(reader, "llama.vocab_size") or -1) == processor.get_piece_size(),
        "context_length": int(field_value(reader, "llama.context_length") or -1) == int(config["context_size"]),
        "embedding_length": int(field_value(reader, "llama.embedding_length") or -1) == int(config["d_model"]),
        "block_count": int(field_value(reader, "llama.block_count") or -1) == int(config["n_layers"]),
        "head_count": int(field_value(reader, "llama.attention.head_count") or -1) == int(config["n_heads"]),
    }
    special_tokens = {
        "bos": (processor.bos_id(), field_value(reader, "tokenizer.ggml.bos_token_id")),
        "eos": (processor.eos_id(), field_value(reader, "tokenizer.ggml.eos_token_id")),
        "unk": (processor.unk_id(), field_value(reader, "tokenizer.ggml.unknown_token_id")),
        "pad": (processor.pad_id(), field_value(reader, "tokenizer.ggml.padding_token_id")),
    }
    special_match = {
        name: (expected_id == actual_id)
        for name, (expected_id, actual_id) in special_tokens.items()
        if expected_id >= 0
    }

    runtime = None
    if args.llama_cli is not None:
        command = [
            str(args.llama_cli), "--model", str(args.gguf),
            "--prompt", "<|user|>\\nCreate a small project tree.\\n<|assistant|>\\n",
            "--n-predict", "8", "--ctx-size", str(config["context_size"]),
            "--threads", str(args.threads), "--no-display-prompt", "--single-turn",
        ]
        run = subprocess.run(command, capture_output=True, text=True, timeout=180, check=False)
        runtime = {"returncode": run.returncode, "stderr_tail": run.stderr[-2000:],
                   "stdout_tail": run.stdout[-2000:], "passed": run.returncode == 0}

    report = {
        "checkpoint": str(args.checkpoint),
        "gguf": str(args.gguf),
        "tensor_count_expected": len(expected),
        "tensor_count_actual": len(actual),
        "missing_tensors": missing,
        "mismatched_tensors": mismatched,
        "tokenizer_piece_ids_match": tokens_match,
        "tokenizer_scores_match": bool(scores_match),
        "tokenizer_token_types_match": bool(types_match),
        "metadata_checks": metadata_checks,
        "special_token_ids_match": special_match,
        "runtime_smoke_test": runtime,
    }
    report["passed"] = (
        not missing and not mismatched and tokens_match and scores_match and types_match
        and all(metadata_checks.values()) and all(special_match.values())
        and (runtime is None or runtime["passed"])
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
