# LionAI

**LionAI Forge** is a CPU-first project-structure generator. Describe an application in natural language and LionAI asks a local GGUF model to design a project name and a complete, technology-agnostic directory/file tree. It supports Python, Flask, FastAPI, Node.js, React, Rust, C/C++, Go, Java, PHP, .NET, mobile, game, data/ML, static sites, and mixed repositories.

## Runtime design

- Runs locally through llama.cpp server or LM Studio OpenAI-compatible endpoints.
- GGUF weights are separate artifacts; model binaries are not committed.
- CPU-first defaults, bounded context/output and schema-validated planning.
- Safe scaffold mode creates directories and empty files only; generated code is never executed.
- A deterministic technology-aware fallback is available when the model server is offline.

## Experimental from-scratch training

LionAI now includes an optional, small decoder-only Transformer initialized from random weights.
It is an engineering experiment, not a pretrained assistant. See
[Scratch Transformer Training](docs/SCRATCH_TRAINING.md). The corpus is synthetic and currently
too small to support claims of useful general language competence. This training path does not
yet export GGUF.

## Quick start (Windows)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
pip install -e ".[dev]"
Copy-Item .env.example .env
```

## Training experiment

```powershell
pip install -e ".[training]"
python -m lionai.data_split
python scripts/train_tokenizer.py --vocab-sizes 8000 --model-types unigram
python scripts/train_scratch.py --tokenizer artifacts/tokenizer/lionai-unigram-8000.model --epochs 3 --threads 4
```

This creates a checkpoint and training report locally under `artifacts/scratch-model/`.
The independent evaluation set and holdout split are excluded from training.

## Development

```bash
pip install -e ".[dev]"
pytest
```
