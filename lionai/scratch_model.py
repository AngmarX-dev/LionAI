"""Llama-compatible decoder-only Transformer trained from random initialization."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math

try:
    import torch
    from torch import nn
    import torch.nn.functional as F
except ImportError as exc:  # pragma: no cover
    torch = None
    nn = None
    F = None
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
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-5

    def validate(self) -> None:
        if self.vocab_size < 8 or self.context_size < 8:
            raise ValueError("vocab_size and context_size must be at least 8")
        if self.d_model < 8 or self.n_heads < 1 or self.n_layers < 1:
            raise ValueError("model dimensions and layer count must be positive")
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if (self.d_model // self.n_heads) % 2:
            raise ValueError("head dimension must be even for rotary embeddings")
        if not 0 <= self.dropout < 1 or self.rope_theta <= 0 or self.rms_norm_eps <= 0:
            raise ValueError("invalid dropout, rope_theta or rms_norm_eps")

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
    class RMSNorm(nn.Module):
        def __init__(self, width: int, eps: float):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(width))
            self.eps = eps

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            scale = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype)
            return x * scale * self.weight

    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        first, second = x.chunk(2, dim=-1)
        return torch.cat((-second, first), dim=-1)

    def _apply_rope(q: torch.Tensor, k: torch.Tensor, theta: float):
        head_dim = q.shape[-1]
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=q.device).float() / head_dim))
        positions = torch.arange(q.shape[-2], device=q.device).float()
        frequencies = torch.outer(positions, inv_freq)
        embedding = torch.cat((frequencies, frequencies), dim=-1)
        cos = embedding.cos()[None, None, :, :].to(q.dtype)
        sin = embedding.sin()[None, None, :, :].to(q.dtype)
        return q * cos + _rotate_half(q) * sin, k * cos + _rotate_half(k) * sin

    class LionAttention(nn.Module):
        def __init__(self, config: ScratchConfig):
            super().__init__()
            self.heads = config.n_heads
            self.head_dim = config.d_model // config.n_heads
            self.theta = config.rope_theta
            self.q_proj = nn.Linear(config.d_model, config.d_model, bias=False)
            self.k_proj = nn.Linear(config.d_model, config.d_model, bias=False)
            self.v_proj = nn.Linear(config.d_model, config.d_model, bias=False)
            self.o_proj = nn.Linear(config.d_model, config.d_model, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            batch, length, width = x.shape
            shape = (batch, length, self.heads, self.head_dim)
            q = self.q_proj(x).view(shape).transpose(1, 2)
            k = self.k_proj(x).view(shape).transpose(1, 2)
            v = self.v_proj(x).view(shape).transpose(1, 2)
            q, k = _apply_rope(q, k, self.theta)
            attended = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            attended = attended.transpose(1, 2).contiguous().view(batch, length, width)
            return self.o_proj(attended)

    class LionMLP(nn.Module):
        def __init__(self, config: ScratchConfig):
            super().__init__()
            hidden = config.d_model * 4
            self.gate_proj = nn.Linear(config.d_model, hidden, bias=False)
            self.up_proj = nn.Linear(config.d_model, hidden, bias=False)
            self.down_proj = nn.Linear(hidden, config.d_model, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    class LionBlock(nn.Module):
        def __init__(self, config: ScratchConfig):
            super().__init__()
            self.input_layernorm = RMSNorm(config.d_model, config.rms_norm_eps)
            self.self_attn = LionAttention(config)
            self.post_attention_layernorm = RMSNorm(config.d_model, config.rms_norm_eps)
            self.mlp = LionMLP(config)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = x + self.self_attn(self.input_layernorm(x))
            return x + self.mlp(self.post_attention_layernorm(x))

    class LionDecoder(nn.Module):
        """Llama-style decoder with RoPE, RMSNorm, SwiGLU and tied embeddings."""

        def __init__(self, config: ScratchConfig):
            super().__init__()
            config.validate()
            self.config = config
            self.embed_tokens = nn.Embedding(config.vocab_size, config.d_model)
            self.layers = nn.ModuleList([LionBlock(config) for _ in range(config.n_layers)])
            self.norm = RMSNorm(config.d_model, config.rms_norm_eps)
            self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
            self.lm_head.weight = self.embed_tokens.weight
            self.apply(self._init_weights)

        @staticmethod
        def _init_weights(module: nn.Module) -> None:
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            if input_ids.ndim != 2:
                raise ValueError("input_ids must have shape [batch, sequence]")
            if input_ids.shape[1] > self.config.context_size:
                raise ValueError("sequence exceeds configured context_size")
            hidden = self.embed_tokens(input_ids)
            for layer in self.layers:
                hidden = layer(hidden)
            return self.lm_head(self.norm(hidden))

        def parameter_count(self) -> int:
            return count_parameters(self)
else:
    class LionDecoder:  # pragma: no cover
        def __init__(self, config: ScratchConfig):
            require_torch()
