from __future__ import annotations

import argparse
import gzip
import json
import random
import re
from collections import Counter
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

TOKEN_RE = re.compile(r"<uuid>|<hex>|<num>|[a-z]+")


def tokens(value: str) -> list[str]:
    value = re.sub(r"([a-z0-9])([A-Z])", r"\\1 \\2", value).lower()
    value = re.sub(r"[0-9a-f]{8}-[0-9a-f-]{27,}", " <uuid> ", value)
    value = re.sub(r"(?<![a-z0-9])[0-9a-f]{12,}(?![a-z0-9])", " <hex> ", value)
    value = re.sub(r"(?<![a-z])[0-9]{2,}(?![a-z])", " <num> ", value)
    return TOKEN_RE.findall(value) or ["<other>"]


def encode_path(path: str, vocab: dict[str, int], width: int) -> list[int]:
    result = []
    for part in path.split("/"):
        for token in tokens(part):
            idx = vocab.get(token, 1)
            if idx not in result:
                result.append(idx)
            if len(result) >= width:
                return result
    return result or [1]


class EdgeCompatibilityModel(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int, hidden_dim: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.head = nn.Sequential(
            nn.Linear(embedding_dim * 4, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def pool(self, ids: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(ids)
        mask = (ids != 0).unsqueeze(-1)
        return (emb * mask).sum(1) / mask.sum(1).clamp(min=1)

    def forward(self, parent: torch.Tensor, child: torch.Tensor) -> torch.Tensor:
        p, c = self.pool(parent), self.pool(child)
        return self.head(torch.cat((p, c, torch.abs(p - c), p * c), dim=1)).squeeze(1)


def load_examples(edge_file: Path, vocab: dict[str, int], max_edges: int, width: int, seed: int):
    rng = random.Random(seed)
    reservoir: list[tuple[str, str, float]] = []
    seen = 0
    with gzip.open(edge_file, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("split") != "train":
                continue
            parent, child = row.get("parent", "."), row.get("child", "")
            if not child:
                continue
            seen += 1
            item = (parent, child, 1.0)
            if len(reservoir) < max_edges:
                reservoir.append(item)
            else:
                slot = rng.randrange(seen)
                if slot < max_edges:
                    reservoir[slot] = item

    if len(reservoir) < 100:
        raise RuntimeError(f"Not enough training edges: {len(reservoir)}")

    positives = [(p, c, y) for p, c, y in reservoir]
    parents = [x[0] for x in positives]
    children = [x[1] for x in positives]
    negatives = []
    for parent, child, _ in positives:
        other = children[rng.randrange(len(children))]
        if other == child:
            other = children[(children.index(child) + 1) % len(children)]
        negatives.append((parent, other, 0.0))

    examples = positives + negatives
    rng.shuffle(examples)
    parent_ids = torch.zeros((len(examples), width), dtype=torch.long)
    child_ids = torch.zeros((len(examples), width), dtype=torch.long)
    labels = torch.tensor([x[2] for x in examples], dtype=torch.float32)
    for i, (parent, child, _) in enumerate(examples):
        pids = encode_path(parent, vocab, width)
        cids = encode_path(child, vocab, width)
        parent_ids[i, :len(pids)] = torch.tensor(pids)
        child_ids[i, :len(cids)] = torch.tensor(cids)
    return TensorDataset(parent_ids, child_ids, labels), seen, len(reservoir)


def main():
    parser = argparse.ArgumentParser(description="Train LionAI's small structural edge encoder from scratch.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-edges", type=int, default=80000)
    parser.add_argument("--embedding-dim", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=96)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=0.002)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    vocab_data = json.loads((args.data_dir / "path_vocabulary.json").read_text(encoding="utf-8"))
    counts = vocab_data.get("path_components", [])
    vocab = {"<pad>": 0, "<unk>": 1}
    for item in counts:
        token = item["token"]
        if token not in vocab:
            vocab[token] = len(vocab)

    dataset, available_edges, sampled_edges = load_examples(
        args.data_dir / "path_edges.jsonl.gz", vocab, args.max_edges, 12, args.seed
    )
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, generator=generator)
    model = EdgeCompatibilityModel(len(vocab), args.embedding_dim, args.hidden_dim)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    loss_fn = nn.BCEWithLogitsLoss()
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        for parent, child, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(parent, child)
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * labels.size(0)
            correct += ((torch.sigmoid(logits) >= 0.5) == labels.bool()).sum().item()
            total += labels.numel()
        metrics = {"epoch": epoch, "train_loss": total_loss / total, "train_accuracy": correct / total}
        history.append(metrics)
        print(json.dumps(metrics))

    checkpoint = {
        "format_version": 1,
        "model_type": "lionai_structural_edge_encoder",
        "model_state_dict": model.state_dict(),
        "vocabulary": vocab,
        "config": {"vocab_size": len(vocab), "embedding_dim": args.embedding_dim,
                   "hidden_dim": args.hidden_dim, "path_token_width": 12},
    }
    torch.save(checkpoint, args.output_dir / "lionai_structural_encoder.pt")
    report = {
        "model_type": "structural_edge_compatibility_encoder",
        "training_from_scratch": True,
        "pretrained_weights_used": False,
        "available_train_edges": available_edges,
        "sampled_positive_edges": sampled_edges,
        "training_examples_including_synthetic_negatives": len(dataset),
        "vocabulary_size": len(vocab),
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "epochs": args.epochs,
        "history": history,
        "limitations": [
            "This is structural pretraining only, not English requirement understanding.",
            "Synthetic-negative accuracy is a training diagnostic, not a held-out benchmark.",
            "A curated English requirement-to-project-tree dataset and separate evaluation are required before claiming task competence.",
            "This PyTorch checkpoint is not GGUF and has not been validated in llama.cpp or LM Studio."
        ]
    }
    (args.output_dir / "training_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
