"""CPU-first causal language-model training utilities for LionAI."""
from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

from lionai.scratch_model import ScratchConfig, require_torch

try:
    import torch
    from torch.utils.data import DataLoader, Dataset
except ImportError:  # optional dependency; report a clear message at runtime
    torch = None
    DataLoader = Dataset = None


def seed_everything(seed: int) -> None:
    require_torch()
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def encode_rows(rows: list[dict[str, str]], processor: Any) -> list[int]:
    tokens: list[int] = []
    for row in rows:
        encoded = processor.encode(row["text"], out_type=int)
        if len(encoded) >= 2:
            tokens.extend(encoded)
            tokens.append(processor.eos_id())
    return tokens


if Dataset is not None:
    class TokenWindowDataset(Dataset):
        """Non-overlapping next-token windows; no cross-split mixing."""

        def __init__(self, token_ids: list[int], context_size: int):
            if context_size < 2:
                raise ValueError("context_size must be at least 2")
            self.context_size = context_size
            self.token_ids = torch.tensor(token_ids, dtype=torch.long)
            self.window = context_size + 1
            self.count = max(0, (len(self.token_ids) - 1) // self.window)

        def __len__(self) -> int:
            return self.count

        def __getitem__(self, index: int):
            start = index * self.window
            chunk = self.token_ids[start:start + self.window]
            return chunk[:-1], chunk[1:]
else:
    class TokenWindowDataset:  # pragma: no cover
        def __init__(self, *args, **kwargs):
            require_torch()


def evaluate_loss(model: Any, loader: Any, device: Any) -> float:
    require_torch()
    model.eval()
    total_loss = 0.0
    batches = 0
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            logits = model(inputs)
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            total_loss += float(loss.item())
            batches += 1
    return total_loss / max(1, batches)


def train_scratch_model(
    tokenizer_model: Path,
    manifest_path: Path,
    data_dir: Path,
    output_dir: Path,
    *,
    epochs: int = 3,
    batch_size: int = 4,
    learning_rate: float = 3e-4,
    context_size: int = 128,
    d_model: int = 128,
    n_heads: int = 4,
    n_layers: int = 4,
    seed: int = 42,
    num_threads: int = 4,
    max_steps: int | None = None,
) -> dict[str, Any]:
    require_torch()
    try:
        import sentencepiece as spm
    except ImportError as exc:
        raise RuntimeError("SentencePiece is required. Install with: pip install -e '.[training]'") from exc
    from lionai.tokenizer import load_split_texts
    from lionai.scratch_model import LionDecoder, count_parameters

    if epochs < 1 or batch_size < 1 or learning_rate <= 0 or num_threads < 1:
        raise ValueError("epochs, batch_size, threads and learning_rate must be positive")
    if max_steps is not None and max_steps < 1:
        raise ValueError("max_steps must be positive when provided")
    if not tokenizer_model.is_file():
        raise FileNotFoundError(f"tokenizer model not found: {tokenizer_model}")

    seed_everything(seed)
    torch.set_num_threads(num_threads)
    device = torch.device("cpu")
    processor = spm.SentencePieceProcessor(model_file=str(tokenizer_model))
    train_rows = load_split_texts(manifest_path, data_dir, "train")
    validation_rows = load_split_texts(manifest_path, data_dir, "validation")
    train_tokens = encode_rows(train_rows, processor)
    validation_tokens = encode_rows(validation_rows, processor)
    train_data = TokenWindowDataset(train_tokens, context_size)
    validation_data = TokenWindowDataset(validation_tokens, context_size)
    if len(train_data) == 0:
        raise ValueError("not enough training tokens for one context window")
    if len(validation_data) == 0:
        raise ValueError("not enough validation tokens for one context window")

    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, num_workers=0)
    validation_loader = DataLoader(validation_data, batch_size=batch_size, shuffle=False, num_workers=0)
    config = ScratchConfig(
        vocab_size=processor.get_piece_size(),
        context_size=context_size,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
    )
    model = LionDecoder(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    output_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, float | int]] = []
    global_step = 0
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        batches = 0
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            global_step += 1
            total_loss += float(loss.item())
            batches += 1
            if max_steps is not None and global_step >= max_steps:
                break
        train_loss = total_loss / max(1, batches)
        validation_loss = evaluate_loss(model, validation_loader, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "validation_loss": validation_loss, "steps": global_step})
        if max_steps is not None and global_step >= max_steps:
            break
        checkpoint = {
            "format_version": 1,
            "model_type": "lionai_decoder_scratch",
            "config": config.to_dict(),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch,
            "seed": seed,
            "tokenizer_model": tokenizer_model.name,
            "training_records": len(train_rows),
            "validation_records": len(validation_rows),
            "training_tokens": len(train_tokens),
            "validation_tokens": len(validation_tokens),
        }
        torch.save(checkpoint, output_dir / "checkpoint-last.pt")

    report = {
        "format_version": 1,
        "model_type": "lionai_decoder_scratch",
        "initialized_from": "random",
        "device": "cpu",
        "config": config.to_dict(),
        "parameters": count_parameters(model),
        "epochs": len(history),
        "max_steps": max_steps,
        "optimizer_steps": global_step,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "seed": seed,
        "train_records": len(train_rows),
        "validation_records": len(validation_rows),
        "train_tokens": len(train_tokens),
        "validation_tokens": len(validation_tokens),
        "windows": {"train": len(train_data), "validation": len(validation_data)},
        "history": history,
        "checkpoint": "checkpoint-last.pt",
        "holdout_used": False,
        "independent_evaluation_used": False,
        "warning": "Experimental smoke-scale training on a small synthetic corpus; not a capable general-purpose assistant.",
    }
    (output_dir / "training_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report
