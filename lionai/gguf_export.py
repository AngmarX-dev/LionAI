"""Export LionAI Llama-compatible checkpoints to an F32 GGUF file."""
from __future__ import annotations

from pathlib import Path
from typing import Any


def export_checkpoint(checkpoint_path: Path, tokenizer_path: Path, output_path: Path) -> dict[str, Any]:
    if not checkpoint_path.is_file() or not tokenizer_path.is_file():
        raise FileNotFoundError("checkpoint and SentencePiece tokenizer files must exist")
    try:
        import numpy as np
        import sentencepiece as spm
        import torch
        import gguf
    except ImportError as exc:
        raise RuntimeError("Install export dependencies with: pip install -e '.[export]'") from exc

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("model_type") != "lionai_decoder_scratch":
        raise ValueError("unsupported checkpoint model_type")
    config = checkpoint["config"]
    required = {"vocab_size", "context_size", "d_model", "n_heads", "n_layers"}
    if not required.issubset(config):
        raise ValueError("checkpoint config is incomplete")
    if config["d_model"] % config["n_heads"] or (config["d_model"] // config["n_heads"]) % 2:
        raise ValueError("invalid head dimensions for Llama RoPE")
    processor = spm.SentencePieceProcessor(model_file=str(tokenizer_path))
    if processor.get_piece_size() != config["vocab_size"]:
        raise ValueError("tokenizer vocabulary size does not match checkpoint")

    state = checkpoint["model_state_dict"]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(str(output_path), "llama")
    try:
        writer.add_name("LionAI Scratch")
        writer.add_description("Experimental LionAI model trained from random initialization")
        writer.add_file_type(int(gguf.LlamaFileType.ALL_F32))
        writer.add_context_length(int(config["context_size"]))
        writer.add_embedding_length(int(config["d_model"]))
        writer.add_block_count(int(config["n_layers"]))
        writer.add_feed_forward_length(int(config["d_model"] * 4))
        writer.add_rope_dimension_count(int(config["d_model"] // config["n_heads"]))
        writer.add_rope_freq_base(float(config.get("rope_theta", 10000.0)))
        writer.add_head_count(int(config["n_heads"]))
        writer.add_head_count_kv(int(config["n_heads"]))
        writer.add_layer_norm_rms_eps(float(config.get("rms_norm_eps", 1e-5)))
        writer.add_vocab_size(int(processor.get_piece_size()))
        writer.add_tokenizer_model("llama")
        writer.add_tokenizer_pre("default")
        tokens = [processor.id_to_piece(i) for i in range(processor.get_piece_size())]
        scores = [float(processor.get_score(i)) for i in range(processor.get_piece_size())]
        token_types = [int(gguf.TokenType.NORMAL)] * len(tokens)
        if processor.unk_id() >= 0:
            token_types[processor.unk_id()] = int(gguf.TokenType.UNKNOWN)
        for token_id in (processor.pad_id(), processor.bos_id(), processor.eos_id()):
            if token_id >= 0:
                token_types[token_id] = int(gguf.TokenType.CONTROL)
        for token_id, piece in enumerate(tokens):
            if piece.startswith("<0x") and piece.endswith(">"):
                token_types[token_id] = int(gguf.TokenType.BYTE)
            elif piece in {"<|user|>", "<|assistant|>", "<|project|>"}:
                token_types[token_id] = int(gguf.TokenType.USER_DEFINED)
        writer.add_token_list(tokens)
        writer.add_token_scores(scores)
        writer.add_token_types(token_types)
        writer.add_bos_token_id(int(processor.bos_id()))
        writer.add_eos_token_id(int(processor.eos_id()))
        writer.add_unk_token_id(int(processor.unk_id()))
        if processor.pad_id() >= 0:
            writer.add_pad_token_id(int(processor.pad_id()))
        # The tokenizer is trained with add_dummy_prefix=False. Persist the
        # matching GGUF flag or llama.cpp will inject an extra ▁ token after
        # control markers and silently shift every subsequent token ID.
        writer.add_add_space_prefix(False)
        writer.add_add_bos_token(False)
        writer.add_add_eos_token(False)

        def tensor(name: str, key: str) -> None:
            value = state[key].detach().cpu().contiguous().numpy().astype(np.float32, copy=False)
            writer.add_tensor(name, value)

        tensor("token_embd.weight", "embed_tokens.weight")
        tensor("output_norm.weight", "norm.weight")
        tensor("output.weight", "lm_head.weight")
        for index in range(int(config["n_layers"])):
            prefix = f"layers.{index}."
            target = f"blk.{index}."
            tensor(target + "attn_norm.weight", prefix + "input_layernorm.weight")
            tensor(target + "attn_q.weight", prefix + "self_attn.q_proj.weight")
            tensor(target + "attn_k.weight", prefix + "self_attn.k_proj.weight")
            tensor(target + "attn_v.weight", prefix + "self_attn.v_proj.weight")
            tensor(target + "attn_output.weight", prefix + "self_attn.o_proj.weight")
            tensor(target + "ffn_norm.weight", prefix + "post_attention_layernorm.weight")
            tensor(target + "ffn_gate.weight", prefix + "mlp.gate_proj.weight")
            tensor(target + "ffn_up.weight", prefix + "mlp.up_proj.weight")
            tensor(target + "ffn_down.weight", prefix + "mlp.down_proj.weight")
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
    finally:
        writer.close()
    if not output_path.is_file() or output_path.stat().st_size < 1024:
        raise RuntimeError("GGUF export did not produce a valid-sized file")
    unique_parameters = sum(
        value.numel() for key, value in state.items() if key != "lm_head.weight"
    )
    return {
        "format": "GGUF",
        "architecture": "llama",
        "quantization": "F32",
        "model_type": checkpoint["model_type"],
        "parameters": unique_parameters,
        "vocab_size": processor.get_piece_size(),
        "file_size_bytes": output_path.stat().st_size,
        "output": str(output_path),
        "warning": "GGUF container export completed; runtime compatibility still requires llama.cpp load testing.",
    }
