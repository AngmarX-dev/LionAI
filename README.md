# LionAI

**LionAI Forge** is a CPU-first project-structure generator. Describe an application in natural language and LionAI asks a local GGUF model to design a project name and a complete, technology-agnostic directory/file tree. It supports Python, Flask, FastAPI, Node.js, React, Rust, C/C++, Go, Java, PHP, .NET, mobile, data/ML, static sites, and mixed repositories.

## Runtime design

- Runs locally through **llama.cpp server** or **LM Studio** OpenAI-compatible endpoints.
- GGUF weights are downloaded separately; no model binaries are committed.
- CPU-first defaults: configurable thread count, low-temperature structured planning, bounded context/output.
- Safe scaffold mode creates directories and empty files only. It never executes generated code.
- A deterministic, technology-aware fallback planner is available when the model server is offline.
- `--dry-run` previews a proposed tree without touching the filesystem.
- `--check` queries `/v1/models`, lists model IDs reported by the server, and prints configured CPU/context settings.
- If a compatible server rejects the JSON response-format option, LionAI retries once without it and still validates the result against its project schema.

> GGUF is a model container, not a universal architecture. Use a model architecture supported by the installed llama.cpp/LM Studio runtime.

## CPU-only llama.cpp server (Windows)

```powershell
.\scripts\llama-server-windows.ps1 -ModelPath .\models\your-model.gguf -Threads 8 -Context 4096
```

The helper binds only to `127.0.0.1`, validates arguments, and explicitly sets `--n-gpu-layers 0`. Configure the client:

```dotenv
LIONAI_BASE_URL=http://127.0.0.1:8080/v1
LIONAI_MODEL=local-model
LIONAI_THREADS=8
LIONAI_CONTEXT_SIZE=4096
```

For LM Studio, start its local server and keep the default `http://127.0.0.1:1234/v1` endpoint. `LIONAI_CONTEXT_SIZE` documents the desired server context; set the actual context length in the model/server settings, not as a per-request chat parameter.

Check server connectivity and available model IDs:

```powershell
lionai --check
```

## Recommended model under 200 MB

The strict-size baseline is `HuggingFaceTB/SmolLM2-135M-Instruct` in GGUF `Q4_K_M` (about 105 MB). See [the dataset and model budget](docs/DATASET_AND_MODEL_BUDGET.md) for the selection rationale and download references. This is a very small model, so quality is limited; LionAI supplements it with a curated few-shot structure catalog, technology profiles, schema validation and a deterministic fallback. Runtime memory is higher than the GGUF file size.

The bundled `lionai/data/catalog.jsonl` contains curated project-structure examples spanning backend, frontend, mobile, game, embedded, infrastructure and ML projects. LionAI retrieves up to two examples by deterministic token overlap and uses them as prompt context. JSONL is deliberately used instead of SQLite at this scale: it is portable, diff-friendly and dependency-free.

## Held-out evaluation

A separate prompt set lives in `lionai/data/evaluation.jsonl`; it is not included in few-shot retrieval. After loading a GGUF in LM Studio or llama.cpp, run `python scripts/evaluate_model.py`. The JSON report measures technology-profile detection accuracy, required-path recall, schema validity and fallback usage. See [the evaluation protocol](docs/EVALUATION.md). This is a compact regression suite, not a claim of broad benchmark performance.

## Quick start (Windows)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
pip install -e ".[dev]"
Copy-Item .env.example .env
```

Then load a GGUF in LM Studio and run:

```powershell
lionai "Create a Flask e-commerce platform with authentication, admin dashboard, REST API, tests and Docker"
lionai "Create a Rust desktop application" --dry-run
```

## CLI

```bash
lionai "Build a Rust desktop note-taking app" --output ./generated
lionai "Build a React dashboard with a FastAPI backend" --output ./workspace --dry-run
lionai --check
```

The generated project root name is selected by the model (or deterministic fallback), normalized for filesystem safety. Existing targets are never overwritten unless `--overwrite` is supplied; merge mode preserves existing file contents.

## Configuration

See `.env.example`. Important settings: `LIONAI_BASE_URL`, `LIONAI_MODEL`, `LIONAI_API_KEY`, `LIONAI_THREADS`, `LIONAI_CONTEXT_SIZE`, and `LIONAI_MAX_FILES`.

## Development

```bash
pip install -e ".[dev]"
pytest
```

## Scope and limitations

LionAI currently plans and scaffolds repository structure. It does not claim that empty files form a working application, does not execute generated scripts, and does not train a capable language model from random weights. The practical CPU-first route is a small supported pretrained GGUF plus LionAI's constrained planner and validators.

## License

See [LICENSE](LICENSE).
