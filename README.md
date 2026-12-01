# LionAI

**LionAI Forge** is a CPU-first project-structure generator. Describe an application in natural language and LionAI asks a local GGUF model to design a project name and a complete, technology-agnostic directory/file tree. It supports Python, Flask, FastAPI, Node.js, React, Rust, C/C++, Go, Java, PHP, .NET, mobile, game, data/ML, static sites, and mixed repositories.

## Runtime design

- Runs locally through llama.cpp server or LM Studio OpenAI-compatible endpoints.
- GGUF weights are separate artifacts; model binaries are not committed.
- CPU-first defaults, bounded context/output and schema-validated planning.
- Safe scaffold mode creates directories and empty files only; generated code is never executed.
- A deterministic technology-aware fallback is available when the model server is offline.

## Experimental from-scratch model

LionAI includes a small Llama-compatible decoder initialized from random weights and trained
on its own synthetic seed corpus. It uses RoPE, RMSNorm, SwiGLU and causal attention. This is
an engineering experiment, not a capable general-purpose assistant. Training, export and
runtime validation details:
- [Scratch training](docs/SCRATCH_TRAINING.md)
- [GGUF export, quantization and runtime validation](docs/GGUF_EXPORT.md)

## Quick start (Windows)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
pip install -e ".[dev]"
Copy-Item .env.example .env
```

## Train and export

```powershell
pip install -e ".[training,export]"
python -m lionai.data_split
python scripts/train_tokenizer.py --vocab-sizes 512 --model-types unigram
python scripts/train_scratch.py --tokenizer artifacts/tokenizer/lionai-unigram-512.model --epochs 1 --threads 4
python scripts/export_gguf.py --checkpoint artifacts/scratch-model/checkpoint-last.pt --tokenizer artifacts/tokenizer/lionai-unigram-512.model
```

The CI workflow additionally builds llama.cpp, quantizes to Q4_K_M and performs a short
CPU inference smoke test before publishing its artifact. This validates runtime loading for
that tested llama.cpp revision only. It does not establish language quality; the scratch model
is extremely small and experimental.

## Development

```bash
pip install -e ".[dev]"
pytest
```
