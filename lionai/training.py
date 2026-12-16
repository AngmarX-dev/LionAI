"""CPU-first causal language-model training utilities for LionAI."""
from __future__ import annotations

import hashlib
import json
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


def encode_rows(rows: list[dict[str, str]], processor: Any) -> list[tuple[list[int], int]]:
    """Encode each record independently and return (tokens, first_supervised_token).

    Instruction examples supervise only the assistant response. Pretraining text
    supervises every next-token position. Keeping records separate prevents a
    training window from silently joining the end of one example to the next.
    """
    sequences: list[tuple[list[int], int]] = []
    assistant_id = processor.piece_to_id("<|assistant|>")
    if assistant_id == processor.unk_id() or processor.id_to_piece(assistant_id) != "<|assistant|>":
        raise ValueError("tokenizer must contain <|assistant|> as a dedicated user-defined token")
    for row in rows:
        text = row["text"]
        encoded = processor.encode(text, out_type=int)
        if len(encoded) < 2:
            continue
        encoded.append(processor.eos_id())
        loss_start = 1
        if row.get("kind") == "instruction":
            try:
                marker_index = encoded.index(assistant_id)
            except ValueError as exc:
                raise ValueError(
                    f"instruction record {row.get('id', '<unknown>')} is missing <|assistant|>"
                ) from exc
            loss_start = marker_index + 1
            if loss_start >= len(encoded):
                raise ValueError(
                    f"instruction record {row.get('id', '<unknown>')} has an empty assistant target"
                )
        sequences.append((encoded, loss_start))
    return sequences


if Dataset is not None:
    class TokenWindowDataset(Dataset):
        """Fixed-size next-token windows that never cross record boundaries."""

        def __init__(
            self,
            sequences: list[tuple[list[int], int]],
            context_size: int,
            pad_id: int = 0,
        ):
            if context_size < 2:
                raise ValueError("context_size must be at least 2")
            self.context_size = context_size
            self.pad_id = pad_id
            self.examples: list[tuple[list[int], list[int], list[bool]]] = []
            for token_ids, loss_start in sequences:
                if len(token_ids) < 2:
                    continue
                if not 1 <= loss_start < len(token_ids):
                    raise ValueError("loss_start must identify a target token")
                # A stride equal to context_size covers each next-token target once.
                for start in range(0, len(token_ids) - 1, context_size):
                    source = token_ids[start:start + context_size + 1]
                    if len(source) < 2:
                        continue
                    inputs = source[:-1]
                    targets = source[1:]
                    mask = [
                        (start + offset + 1) >= loss_start
                        for offset in range(len(targets))
                    ]
                    if not any(mask):
                        continue
                    valid = len(inputs)
                    inputs = inputs + [pad_id] * (context_size - valid)
                    targets = targets + [pad_id] * (context_size - len(targets))
                    mask = mask + [False] * (context_size - len(mask))
                    self.examples.append((inputs, targets, mask))

        def __len__(self) -> int:
            return len(self.examples)

        def __getitem__(self, index: int):
            inputs, targets, mask = self.examples[index]
            return (
                torch.tensor(inputs, dtype=torch.long),
                torch.tensor(targets, dtype=torch.long),
                torch.tensor(mask, dtype=torch.bool),
            )
else:
    class TokenWindowDataset:  # pragma: no cover
        def __init__(self, *args, **kwargs):
            require_torch()


class BlockShuffleSampler:
    """Deterministic bounded-memory shuffle over dataset indices.

    Shuffles block order globally and indices within each block. Peak sampler
    memory is O(number_of_blocks + block_size), rather than O(dataset_size).
    This is an approximate shuffle intended for very large memory-mapped corpora.
    """

    def __init__(self, dataset: Any, *, block_size: int = 8192, seed: int = 42):
        if block_size < 1:
            raise ValueError("block_size must be positive")
        self.dataset = dataset
        self.block_size = block_size
        self.seed = seed

    def __len__(self) -> int:
        return len(self.dataset)

    def __iter__(self):
        require_torch()
        generator = torch.Generator()
        generator.manual_seed(self.seed)
        total = len(self.dataset)
        block_count = (total + self.block_size - 1) // self.block_size
        block_order = torch.randperm(block_count, generator=generator).tolist()
        for block_index in block_order:
            start = block_index * self.block_size
            block_length = min(self.block_size, total - start)
            local_order = torch.randperm(block_length, generator=generator).tolist()
            for local_index in local_order:
                yield start + local_index


def masked_cross_entropy(logits: Any, targets: Any, loss_mask: Any) -> Any:
    """Mean next-token loss over supervised positions only."""
    require_torch()
    losses = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1),
        reduction="none",
    )
    weights = loss_mask.reshape(-1).to(dtype=losses.dtype)
    return (losses * weights).sum() / weights.sum().clamp_min(1.0)


def evaluate_loss(model: Any, loader: Any, device: Any) -> float:
    """Return token-weighted validation cross entropy."""
    require_torch()
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for inputs, targets, loss_mask in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            loss_mask = loss_mask.to(device)
            token_count = int(loss_mask.sum().item())
            if token_count == 0:
                continue
            logits = model(inputs)
            loss = masked_cross_entropy(logits, targets, loss_mask)
            total_loss += float(loss.item()) * token_count
            total_tokens += token_count
    return total_loss / max(1, total_tokens)


def _sha256_file(path: Path, digest: Any) -> None:
    """Update a digest from a file without loading the file into memory."""
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)


def _training_fingerprint(
    manifest_path: Path,
    data_dir: Path,
    tokenizer_model: Path,
) -> str:
    """Hash the exact manifest, selected source files and tokenizer incrementally."""
    manifest_digest = hashlib.sha256()
    _sha256_file(manifest_path, manifest_digest)
    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    source_names = sorted({
        row["source_file"]
        for row in manifest_data.get("records_manifest", [])
        if row.get("split") in {"train", "validation"}
    })
    digest = hashlib.sha256()
    digest.update(b"lionai-token-cache-v1\0")
    digest.update(manifest_digest.digest())
    for source_name in source_names:
        if Path(source_name).name != source_name:
            raise ValueError(f"unsafe source filename in manifest: {source_name!r}")
        source_path = data_dir / source_name
        if not source_path.is_file():
            raise FileNotFoundError(f"manifest source file not found: {source_path}")
        digest.update(source_name.encode("utf-8"))
        source_digest = hashlib.sha256()
        _sha256_file(source_path, source_digest)
        digest.update(source_digest.digest())
    tokenizer_digest = hashlib.sha256()
    _sha256_file(tokenizer_model, tokenizer_digest)
    digest.update(tokenizer_digest.digest())
    return digest.hexdigest()


def _open_or_build_token_store(
    split: str,
    manifest_path: Path,
    data_dir: Path,
    cache_dir: Path,
    processor: Any,
    cache_key: str,
    context_size: int,
) -> tuple[Any, dict[str, Any]]:
    """Reuse a matching validated cache, otherwise stream a fresh token store."""
    from lionai.token_store import MemmapTokenWindowDataset, build_token_store
    from lionai.tokenizer import iter_split_texts

    cache_dir.mkdir(parents=True, exist_ok=True)
    # A content-addressed prefix prevents a changed corpus from overwriting a
    # cache that may still be used by a previous/interrupted training run.
    prefix = cache_dir / f"{split}-{cache_key[:20]}"
    metadata_path = prefix.with_suffix(".json")
    token_path = prefix.with_suffix(".tokens")
    index_path = prefix.with_suffix(".index")
    metadata: dict[str, Any] | None = None
    if metadata_path.is_file() and token_path.is_file() and index_path.is_file():
        try:
            candidate = json.loads(metadata_path.read_text(encoding="utf-8"))
            if candidate.get("cache_key") == cache_key:
                dataset = MemmapTokenWindowDataset(prefix, context_size, processor.pad_id())
                return dataset, candidate
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
            # A partial/corrupt cache is rebuilt from the authoritative JSONL.
            pass

    metadata = build_token_store(
        iter_split_texts(manifest_path, data_dir, split),
        processor,
        prefix,
        cache_key=cache_key,
    )
    dataset = MemmapTokenWindowDataset(prefix, context_size, processor.pad_id())
    return dataset, metadata


def train_scratch_model(
    tokenizer_model: Path,
    manifest_path: Path,
    data_dir: Path,
    output_dir: Path,
    *,
    epochs: int = 10,
    batch_size: int = 2,
    learning_rate: float = 1.5e-4,
    context_size: int = 512,
    d_model: int = 512,
    n_heads: int = 8,
    n_layers: int = 8,
    seed: int = 42,
    num_threads: int = 4,
    max_steps: int | None = None,
    device: str = "auto",
    patience: int = 3,
    min_delta: float = 0.001,
    resume_from: Path | None = None,
    checkpoint_every_steps: int = 100,
) -> dict[str, Any]:
    require_torch()
    try:
        import sentencepiece as spm
    except ImportError as exc:
        raise RuntimeError("SentencePiece is required. Install with: pip install -e '.[training]'") from exc
    from lionai.scratch_model import LionDecoder, count_parameters

    if epochs < 1 or batch_size < 1 or learning_rate <= 0 or num_threads < 1:
        raise ValueError("epochs, batch_size, threads and learning_rate must be positive")
    if max_steps is not None and max_steps < 1:
        raise ValueError("max_steps must be positive when provided")
    if patience < 1 or min_delta < 0:
        raise ValueError("patience must be positive and min_delta must be non-negative")
    if checkpoint_every_steps < 1:
        raise ValueError("checkpoint_every_steps must be positive")
    if context_size < 2:
        raise ValueError("context_size must be at least 2")
    if device not in {"auto", "cpu", "cuda"}:
        raise ValueError("device must be one of: auto, cpu, cuda")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available in this PyTorch installation")
    if not tokenizer_model.is_file():
        raise FileNotFoundError(f"tokenizer model not found: {tokenizer_model}")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"dataset manifest not found: {manifest_path}")

    seed_everything(seed)
    torch.set_num_threads(num_threads)
    selected_device = "cuda" if device == "auto" and torch.cuda.is_available() else device
    if selected_device == "auto":
        selected_device = "cpu"
    device_obj = torch.device(selected_device)
    processor = spm.SentencePieceProcessor(model_file=str(tokenizer_model))

    dataset_fingerprint = _training_fingerprint(
        manifest_path, data_dir, tokenizer_model
    )
    cache_dir = output_dir / "token_cache"
    train_data, train_store = _open_or_build_token_store(
        "train", manifest_path, data_dir, cache_dir, processor,
        dataset_fingerprint, context_size,
    )
    validation_data, validation_store = _open_or_build_token_store(
        "validation", manifest_path, data_dir, cache_dir, processor,
        dataset_fingerprint, context_size,
    )
    if len(train_data) == 0:
        raise ValueError("not enough supervised training tokens for one context window")
    if len(validation_data) == 0:
        raise ValueError("not enough supervised validation tokens for one context window")

    train_records = int(train_store["records"])
    validation_records = int(validation_store["records"])
    train_tokens = int(train_store["tokens"])
    validation_tokens = int(validation_store["tokens"])
    supervised_train_tokens = int(train_data.supervised_tokens)
    supervised_validation_tokens = int(validation_data.supervised_tokens)

    validation_loader = DataLoader(
        validation_data, batch_size=batch_size, shuffle=False, num_workers=0
    )
    config = ScratchConfig(
        vocab_size=processor.get_piece_size(),
        context_size=context_size,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
    )
    model = LionDecoder(config).to(device_obj)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    output_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, float | int]] = []
    global_step = 0
    best_validation_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    stopped_early = False
    start_epoch = 1
    resume_batch_index = 0

    def save_checkpoint(path: Path, epoch_number: int, next_batch_index: int) -> None:
        payload = {
            "format_version": 4,
            "model_type": "lionai_decoder_scratch",
            "config": config.to_dict(),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch_number,
            "batch_index_next": next_batch_index,
            "global_step": global_step,
            "history": history,
            "best_validation_loss": best_validation_loss,
            "best_epoch": best_epoch,
            "epochs_without_improvement": epochs_without_improvement,
            "seed": seed,
            "tokenizer_model": tokenizer_model.name,
            "dataset_fingerprint": dataset_fingerprint,
            "token_cache_format": 1,
            "tokenizer_special_ids": {
                "pad": processor.pad_id(), "bos": processor.bos_id(),
                "eos": processor.eos_id(), "unk": processor.unk_id(),
                "user": processor.piece_to_id("<|user|>"),
                "assistant": processor.piece_to_id("<|assistant|>"),
            },
            "python_rng_state": random.getstate(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }
        temporary = path.with_suffix(path.suffix + ".tmp")
        torch.save(payload, temporary)
        temporary.replace(path)

    if resume_from is not None:
        if not resume_from.is_file():
            raise FileNotFoundError(f"resume checkpoint not found: {resume_from}")
        saved = torch.load(resume_from, map_location=device_obj, weights_only=False)
        if saved.get("format_version") != 4 or saved.get("token_cache_format") != 1:
            raise ValueError("resume checkpoint uses an incompatible training format; start a new run or resume from a format-4 checkpoint")
        if saved.get("config") != config.to_dict():
            raise ValueError("resume checkpoint model config does not match this training run")
        if saved.get("tokenizer_model") != tokenizer_model.name:
            raise ValueError("resume checkpoint tokenizer does not match this training run")
        if saved.get("dataset_fingerprint") != dataset_fingerprint:
            raise ValueError("resume checkpoint dataset/tokenizer fingerprint does not match; reuse the original dataset artifact")
        model.load_state_dict(saved["model_state_dict"])
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        start_epoch = int(saved["epoch"])
        resume_batch_index = int(saved.get("batch_index_next", 0))
        global_step = int(saved.get("global_step", 0))
        history = list(saved.get("history", []))
        best_validation_loss = float(saved.get("best_validation_loss", float("inf")))
        best_epoch = int(saved.get("best_epoch", 0))
        epochs_without_improvement = int(saved.get("epochs_without_improvement", 0))
        random.setstate(saved["python_rng_state"])
        torch.set_rng_state(saved["torch_rng_state"].cpu())
        if torch.cuda.is_available() and saved.get("cuda_rng_state_all") is not None:
            torch.cuda.set_rng_state_all(saved["cuda_rng_state_all"])
        print(f"Resuming at epoch {start_epoch}, batch {resume_batch_index}, optimizer step {global_step}")
    else:
        save_checkpoint(output_dir / "checkpoint-last.pt", 1, 0)

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        total_loss = 0.0
        supervised_tokens_seen = 0
        epoch_generator = torch.Generator()
        epoch_generator.manual_seed(seed + epoch)
        train_loader = DataLoader(
            train_data,
            batch_size=batch_size,
            sampler=BlockShuffleSampler(
                train_data, block_size=8192, seed=seed + epoch
            ),
            num_workers=0,
        )
        for batch_index, (inputs, targets, loss_mask) in enumerate(train_loader):
            if epoch == start_epoch and batch_index < resume_batch_index:
                continue
            inputs = inputs.to(device_obj)
            targets = targets.to(device_obj)
            loss_mask = loss_mask.to(device_obj)
            token_count = int(loss_mask.sum().item())
            if token_count == 0:
                continue
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = masked_cross_entropy(logits, targets, loss_mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            global_step += 1
            total_loss += float(loss.item()) * token_count
            supervised_tokens_seen += token_count
            if global_step % checkpoint_every_steps == 0:
                save_checkpoint(output_dir / "checkpoint-last.pt", epoch, batch_index + 1)
            if max_steps is not None and global_step >= max_steps:
                break
        train_loss = total_loss / max(1, supervised_tokens_seen)
        validation_loss = evaluate_loss(model, validation_loader, device_obj)
        history.append({
            "epoch": epoch, "train_loss": train_loss,
            "validation_loss": validation_loss, "steps": global_step,
        })
        checkpoint = {
            "format_version": 4,
            "model_type": "lionai_decoder_scratch",
            "config": config.to_dict(),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch,
            "seed": seed,
            "tokenizer_model": tokenizer_model.name,
            "dataset_fingerprint": dataset_fingerprint,
            "token_cache_format": 1,
            "tokenizer_special_ids": {
                "pad": processor.pad_id(), "bos": processor.bos_id(),
                "eos": processor.eos_id(), "unk": processor.unk_id(),
                "user": processor.piece_to_id("<|user|>"),
                "assistant": processor.piece_to_id("<|assistant|>"),
            },
            "training_records": train_records,
            "validation_records": validation_records,
            "training_tokens": train_tokens,
            "validation_tokens": validation_tokens,
            "supervised_training_tokens": supervised_train_tokens,
            "supervised_validation_tokens": supervised_validation_tokens,
        }
        if validation_loss < best_validation_loss - min_delta:
            best_validation_loss = validation_loss
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(checkpoint, output_dir / "checkpoint-best.pt")
        else:
            epochs_without_improvement += 1
        resume_batch_index = 0
        if epoch < epochs and not (max_steps is not None and global_step >= max_steps):
            save_checkpoint(output_dir / "checkpoint-last.pt", epoch + 1, 0)
        else:
            save_checkpoint(output_dir / "checkpoint-last.pt", epoch, len(train_loader))
        if max_steps is not None and global_step >= max_steps:
            break
        if epochs_without_improvement >= patience:
            stopped_early = epoch < epochs
            break

    report = {
        "format_version": 3,
        "model_type": "lionai_decoder_scratch",
        "initialized_from": "random",
        "device": selected_device,
        "config": config.to_dict(),
        "parameters": count_parameters(model),
        "epochs": len(history),
        "max_steps": max_steps,
        "checkpoint_every_steps": checkpoint_every_steps,
        "resumed_from": str(resume_from) if resume_from else None,
        "optimizer_steps": global_step,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "seed": seed,
        "tokenizer_special_ids": {
            "pad": processor.pad_id(), "bos": processor.bos_id(),
            "eos": processor.eos_id(), "unk": processor.unk_id(),
            "user": processor.piece_to_id("<|user|>"),
            "assistant": processor.piece_to_id("<|assistant|>"),
        },
        "train_records": train_records,
        "validation_records": validation_records,
        "train_tokens": train_tokens,
        "validation_tokens": validation_tokens,
        "supervised_train_tokens": supervised_train_tokens,
        "supervised_validation_tokens": supervised_validation_tokens,
        "windows": {"train": len(train_data), "validation": len(validation_data)},
        "token_cache": {
            "format_version": 1,
            "directory": "token_cache",
            "fingerprint": dataset_fingerprint,
            "storage": "int32 memory-mapped token arrays; lazy context windows",
        },
        "history": history,
        "checkpoint": "checkpoint-best.pt",
        "best_validation_loss": best_validation_loss,
        "best_epoch": best_epoch,
        "patience": patience,
        "min_delta": min_delta,
        "stopped_early": stopped_early,
        "training_coverage": min(1.0, global_step / max(1, len(train_loader) * len(history))),
        "holdout_used": False,
        "independent_evaluation_used": False,
        "training_objective": "assistant-response-only for instruction records; all next tokens for pretraining records",
        "record_boundaries_preserved": True,
        "tokenization_streamed": True,
        "token_windows_materialized_in_ram": False,
        "warning": "Experimental scratch training; capability must be established by independent held-out evaluation.",
    }
    (output_dir / "training_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report
