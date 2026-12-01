"""Small decoder-only Transformer trained from random initialization.

This is an experimental training architecture, not a pretrained model. PyTorch is optional.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

try:
    import torch
    from torch import nn
except ImportError as exc:  # pragma: no cover - exercised on installations without torch
    torch = None
    nn = None
    _TORCH_IMPORT_ERROR = exc
else:
    _TORCH_IMPORT_ERROR = None


@dataclass(frozen=True)
class ScratchConfig:
    vocab_size: int
    context_size: int = 128
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 4
    dropout: float = 0.0

    def validate(self) -> None:
        if self.vocab_size < 8:
            raise ValueError("vocab_size must be at least 8")
        if self.context_size < 8:
            raise ValueError("context_size must be at least 8")
        if self.d_model < 8 or self.n_heads < 1 or self.n_layers < 1:
            raise ValueError("model dimensions and layer count must be positive")
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")

    def to_dict(self) -> dict[str, int | float]:
        self.validate()
        return asdict(self)


def require_torch() -> None:
    if torch is None:
        raise RuntimeError("PyTorch is optional. Install it with: pip install -e '.[training]'") from _TORCH_IMPORT_ERROR


def count_parameters(model: object) -> int:
    require_torch()
    return sum(parameter.numel() for parameter in model.parameters())


if nn is not None:
    class LionDecoder(nn.Module):
        """GPT-style causal decoder with tied token embedding/output weights."""

        def __init__(self, config: ScratchConfig):
            super().__init__()
            config.validate()
            self.config = config
            self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
            self.position_embedding = nn.Embedding(config.context_size, config.d_model)
            layer = nn.TransformerEncoderLayer(
                d_model=config.d_model,
                nhead=config.n_heads,
                dim_feedforward=config.d_model * 4,
                dropout=config.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.blocks = nn.TransformerEncoder(layer, num_layers=config.n_layers)
            self.final_norm = nn.LayerNorm(config.d_model)
            self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
            self.lm_head.weight = self.token_embedding.weight
            self.apply(self._init_weights)

        @staticmethod
        def _init_weights(module: nn.Module) -> None:
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if isinstance(module, nn.Linear) and module.bias is not None:
                    nn.init.zeros_(module.bias)

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            if input_ids.ndim != 2:
                raise ValueError("input_ids must have shape [batch, sequence]")
            batch, length = input_ids.shape
            if length > self.config.context_size:
                raise ValueError("sequence exceeds configured context_size")
            positions = torch.arange(length, device=input_ids.device).unsqueeze(0)
            hidden = self.token_embedding(input_ids) + self.position_embedding(positions)
            causal_mask = torch.triu(
                torch.ones(length, length, device=input_ids.device, dtype=torch.bool),
                diagonal=1,
            )
            hidden = self.blocks(hidden, mask=causal_mask)
            return self.lm_head(self.final_norm(hidden))

        def parameter_count(self) -> int:
            return count_parameters(self)
else:
    class LionDecoder:  # pragma: no cover - fallback for installations without PyTorch
        def __init__(self, config: ScratchConfig):
            require_torch()
