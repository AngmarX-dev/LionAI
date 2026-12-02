"""Run a tokenizer-only BPE compatibility smoke test against llama.cpp.

This creates a tiny random-weight GGUF solely to let llama-tokenize load the
experimental BPE vocabulary. It does not train or modify the production model.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from lionai.tokenizer import load_split_texts, normalize_text


def train_bpe_tokenizer(
    manifest: Path,
    data_dir: Path,
    output_dir: Path,
    vocab_size: int,
) -> Path:
    try:
        import sentencepiece as spm
    except ImportError as exc:
        raise RuntimeError("Install dependencies: pip install -e '.[training,export]'") from exc

    rows = load_split_texts(manifest, data_dir, "train")
    output_dir.mkdir(parents=True, exist_ok=True)
    corpus = output_dir / "bpe-smoke-corpus.txt"
    # SentencePiece consumes one sentence per line. Flatten line breaks but
    # preserve the actual words, punctuation, paths and special-token strings.
    corpus.write_text(
        "\n".join(normalize_text(row["text"]).replace("\r", " ").replace("\n", " ") for row in rows) + "\n",
        encoding="utf-8",
    )
    prefix = output_dir / f"lionai-bpe-smoke-{vocab_size}"
    spm.SentencePieceTrainer.train(
        input=str(corpus),
        model_prefix=str(prefix),
        model_type="bpe",
        vocab_size=vocab_size,
        character_coverage=1.0,
        byte_fallback=True,
        normalization_rule_name="identity",
        add_dummy_prefix=False,
        remove_extra_whitespaces=False,
        split_by_whitespace=True,
        hard_vocab_limit=False,
        pad_id=0,
        bos_id=1,
        eos_id=2,
        unk_id=3,
        pad_piece="<pad>",
        bos_piece="<s>",
        eos_piece="</s>",
        unk_piece="<unk>",
        user_defined_symbols=["<|user|>", "<|assistant|>", "<|project|>"],
        shuffle_input_sentence=False,
        num_threads=1,
    )
    return prefix.with_suffix(".model")


def export_tiny_random_gguf(tokenizer_path: Path, output_path: Path) -> dict[str, Any]:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required for the tiny GGUF smoke model") from exc

    from lionai.scratch_model import LionDecoder, ScratchConfig
    from lionai.gguf_export import export_checkpoint

    import sentencepiece as spm

    processor = spm.SentencePieceProcessor(model_file=str(tokenizer_path))
    config = ScratchConfig(
        vocab_size=processor.get_piece_size(),
        context_size=128,
        d_model=32,
        n_heads=4,
        n_layers=1,
    )
    torch.manual_seed(20261202)
    model = LionDecoder(config)
    checkpoint_path = output_path.with_suffix(".checkpoint.pt")
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_type": "lionai_decoder_scratch",
            "config": config.to_dict(),
            "model_state_dict": model.state_dict(),
        },
        checkpoint_path,
    )
    result = export_checkpoint(checkpoint_path, tokenizer_path, output_path)
    result["smoke_only"] = True
    result["production_architecture_changed"] = False
    return result


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=root / "lionai/data/scratch/split_manifest.json")
    parser.add_argument("--data-dir", type=Path, default=root / "lionai/data/scratch")
    parser.add_argument("--output-dir", type=Path, default=root / "artifacts/bpe-smoke")
    parser.add_argument("--vocab-size", type=int, default=2048)
    parser.add_argument("--llama-tokenize", type=Path, required=True)
    args = parser.parse_args()

    tokenizer_path = train_bpe_tokenizer(
        args.manifest, args.data_dir, args.output_dir, args.vocab_size
    )
    gguf_path = args.output_dir / "lionai-bpe-tokenizer-smoke.gguf"
    export_report = export_tiny_random_gguf(tokenizer_path, gguf_path)

    comparison_path = args.output_dir / "tokenizer-parity.json"
    command = [
        sys.executable,
        str(root / "scripts/compare_tokenizer_ids.py"),
        "--tokenizer", str(tokenizer_path),
        "--gguf", str(gguf_path),
        "--llama-tokenize", str(args.llama_tokenize),
        "--output", str(comparison_path),
    ]
    completed = subprocess.run(command, cwd=root, check=False)
    report: dict[str, Any] = {
        "format_version": 1,
        "experiment": "sentencepiece-bpe-vs-llama.cpp",
        "tokenizer": str(tokenizer_path),
        "gguf": str(gguf_path),
        "export": export_report,
        "parity_report": str(comparison_path),
        "parity_exit_code": completed.returncode,
        "passed": completed.returncode == 0,
        "production_transformer_changed": False,
        "production_dataset_changed": False,
        "production_checkpoint_reused": False,
        "sentencepiece_add_dummy_prefix": False,
        "gguf_add_space_prefix": False,
    }
    result_path = args.output_dir / "bpe-smoke-report.json"
    result_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if completed.returncode != 0:
        raise SystemExit(completed.returncode)


if __name__ == "__main__":
    main()
