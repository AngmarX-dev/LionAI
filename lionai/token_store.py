"""Disk-backed token stores and lazy causal-LM windows for large LionAI corpora."""
from __future__ import annotations

import json
import os
import struct
from pathlib import Path
from typing import Any, Iterable

import numpy as np

try:
    import torch
    from torch.utils.data import Dataset
except ImportError:  # pragma: no cover - optional training dependency
    torch = None
    Dataset = object


_INDEX = struct.Struct("<QQQ")  # token offset, sequence length, first supervised token


def _encode_record(row: dict[str, str], processor: Any) -> tuple[list[int], int] | None:
    encoded = processor.encode(row["text"], out_type=int)
    if len(encoded) < 2:
        return None
    encoded.append(int(processor.eos_id()))
    loss_start = 1
    if row.get("kind") == "instruction":
        marker_id = int(processor.piece_to_id("<|assistant|>"))
        if marker_id == int(processor.unk_id()) or processor.id_to_piece(marker_id) != "<|assistant|>":
            raise ValueError("tokenizer must contain <|assistant|> as a dedicated user-defined token")
        try:
            loss_start = encoded.index(marker_id) + 1
        except ValueError as exc:
            raise ValueError(
                f"instruction record {row.get('id', '<unknown>')} is missing <|assistant|>"
            ) from exc
        if loss_start >= len(encoded):
            raise ValueError(
                f"instruction record {row.get('id', '<unknown>')} has an empty assistant target"
            )
    return encoded, loss_start


def build_token_store(
    rows: Iterable[dict[str, str]],
    processor: Any,
    output_prefix: Path,
    *,
    cache_key: str | None = None,
) -> dict[str, Any]:
    """Stream encoded records into an int32 token file and fixed-width index.

    Both artifacts are written to temporary siblings and atomically renamed only
    after the complete stream succeeds. Existing artifacts are not overwritten
    until the new pair has been fully generated.
    """
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    token_path = output_prefix.with_suffix(".tokens")
    index_path = output_prefix.with_suffix(".index")
    meta_path = output_prefix.with_suffix(".json")
    token_tmp = token_path.with_suffix(".tokens.tmp")
    index_tmp = index_path.with_suffix(".index.tmp")
    meta_tmp = meta_path.with_suffix(".json.tmp")
    record_count = 0
    token_count = 0
    try:
        with token_tmp.open("wb") as token_file, index_tmp.open("wb") as index_file:
            for row in rows:
                result = _encode_record(row, processor)
                if result is None:
                    continue
                token_ids, loss_start = result
                if any(token_id < 0 or token_id > 2_147_483_647 for token_id in token_ids):
                    raise ValueError("token IDs must fit in signed int32")
                offset = token_count
                token_file.write(struct.pack(f"<{len(token_ids)}i", *token_ids))
                index_file.write(_INDEX.pack(offset, len(token_ids), loss_start))
                token_count += len(token_ids)
                record_count += 1
            token_file.flush()
            index_file.flush()
            os.fsync(token_file.fileno())
            os.fsync(index_file.fileno())
        if record_count == 0:
            raise ValueError("token store contains no usable records")
        metadata = {
            "format_version": 1,
            "token_dtype": "int32-le",
            "index_dtype": "uint64-le",
            "record_index_fields": ["token_offset", "sequence_length", "loss_start"],
            "records": record_count,
            "tokens": token_count,
            "cache_key": cache_key,
        }
        meta_tmp.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        os.replace(token_tmp, token_path)
        os.replace(index_tmp, index_path)
        os.replace(meta_tmp, meta_path)
        return metadata
    except Exception:
        for temporary in (token_tmp, index_tmp, meta_tmp):
            temporary.unlink(missing_ok=True)
        raise


if torch is not None:
    class MemmapTokenWindowDataset(Dataset):
        """Lazy fixed-context windows backed by memory-mapped token/index files."""

        def __init__(self, output_prefix: Path, context_size: int, pad_id: int = 0):
            if context_size < 2:
                raise ValueError("context_size must be at least 2")
            self.context_size = context_size
            self.pad_id = int(pad_id)
            token_path = output_prefix.with_suffix(".tokens")
            index_path = output_prefix.with_suffix(".index")
            meta_path = output_prefix.with_suffix(".json")
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
            if metadata.get("format_version") != 1:
                raise ValueError("unsupported token store format")
            self.record_count = int(metadata["records"])
            self.token_count = int(metadata["tokens"])
            if self.record_count < 1 or self.token_count < 2:
                raise ValueError("token store is empty")
            if token_path.stat().st_size != self.token_count * 4:
                raise ValueError("token file size does not match metadata")
            if index_path.stat().st_size != self.record_count * _INDEX.size:
                raise ValueError("index file size does not match metadata")
            self.tokens = np.memmap(token_path, dtype="<i4", mode="r", shape=(self.token_count,))
            self.index = np.memmap(
                index_path,
                dtype=[("offset", "<u8"), ("length", "<u8"), ("loss_start", "<u8")],
                mode="r",
                shape=(self.record_count,),
            )
            # Store one prefix count per record, not one Python tuple per window.
            # This keeps metadata proportional to record count on very large corpora.
            self.window_prefix: list[int] = [0]
            self.window_first_start: list[int] = [0]
            self.supervised_tokens = 0
            previous_end = 0
            for record_index, item in enumerate(self.index):
                offset, length, loss_start = map(int, item)
                if length < 2 or not 1 <= loss_start < length:
                    raise ValueError(f"invalid record index at row {record_index}")
                if offset != previous_end:
                    raise ValueError(f"record index {record_index} is not contiguous")
                self.supervised_tokens += length - loss_start
                if offset + length > self.token_count:
                    raise ValueError(f"record index {record_index} exceeds token file")
                windows_for_record = 0
                first_start = 0
                for start in range(0, length - 1, context_size):
                    target_end = min(start + context_size, length - 1) + 1
                    if target_end > loss_start:
                        if windows_for_record == 0:
                            first_start = start
                        windows_for_record += 1
                self.window_first_start.append(first_start)
                self.window_prefix.append(self.window_prefix[-1] + windows_for_record)
                previous_end = offset + length
            if previous_end != self.token_count:
                raise ValueError("record index does not cover the token file")
            self.window_count = self.window_prefix[-1]
            if self.window_count == 0:
                raise ValueError("token store has no supervised windows")

        def __len__(self) -> int:
            return self.window_count

        def __getitem__(self, item_index: int):
            import bisect

            if item_index < 0:
                item_index += self.window_count
            if not 0 <= item_index < self.window_count:
                raise IndexError("token window index out of range")
            record_index = bisect.bisect_right(self.window_prefix, item_index) - 1
            local_window = item_index - self.window_prefix[record_index]
            start = self.window_first_start[record_index] + local_window * self.context_size
            row = self.index[record_index]
            offset, length, loss_start = map(int, (row["offset"], row["length"], row["loss_start"]))
            available = min(self.context_size + 1, length - start)
            source = np.asarray(self.tokens[offset + start:offset + start + available], dtype=np.int64)
            inputs = source[:-1]
            targets = source[1:]
            positions = np.arange(start + 1, start + 1 + len(targets))
            mask = positions >= loss_start
            input_values = np.full(self.context_size, self.pad_id, dtype=np.int64)
            target_values = np.full(self.context_size, self.pad_id, dtype=np.int64)
            mask_values = np.zeros(self.context_size, dtype=np.bool_)
            valid = len(inputs)
            input_values[:valid] = inputs
            target_values[:valid] = targets
            mask_values[:valid] = mask
            return (
                torch.from_numpy(input_values),
                torch.from_numpy(target_values),
                torch.from_numpy(mask_values),
            )
else:
    class MemmapTokenWindowDataset:  # pragma: no cover
        def __init__(self, *args, **kwargs):
            raise RuntimeError("PyTorch is required for MemmapTokenWindowDataset")
