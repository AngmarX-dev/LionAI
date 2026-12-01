# Llama-compatible architecture and GGUF export

The scratch model now uses a Llama-family decoder layout: token embeddings, pre-attention
RMSNorm, multi-head causal attention with RoPE, post-attention RMSNorm, SwiGLU feed-forward
blocks, final RMSNorm and tied output embeddings. The exporter maps these tensors to the
standard llama GGUF tensor names.

## Export

```powershell
pip install -e ".[export]"
python scripts/export_gguf.py \
  --checkpoint artifacts/scratch-model/checkpoint-last.pt \
  --tokenizer artifacts/tokenizer/lionai-unigram-512.model
```

The exporter writes an F32 GGUF container. This is intentionally a separate step from
quantization. After obtaining a llama.cpp build with `llama-quantize`, quantize it to Q4_0
or Q4_K_M for CPU inference.

## Compatibility boundary

A correctly serialized GGUF file is not proof of successful inference. The exact llama.cpp
revision must recognize the tokenizer metadata and Llama tensor layout. The automated workflow
checks export and reads the GGUF metadata/tensors with gguf-py; an end-to-end llama.cpp load
test remains necessary before calling this runtime-compatible.

The tokenizer is SentencePiece Unigram with byte fallback. It is not a pretrained Llama
tokenizer, so the model's vocabulary and token IDs are carried in GGUF. The model remains
experimental and has only smoke-scale training.
