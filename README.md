# LionAI

**LionAI Forge** is a CPU-first project-structure generator. Describe an application in natural language and LionAI asks a local GGUF model to design a project name and a complete, technology-agnostic directory/file tree. It can scaffold Python, Flask, FastAPI, Node.js, React, Rust, C/C++, Go, Java, PHP, .NET, mobile, data/ML, static sites, and mixed repositories.

## Runtime design

- Runs locally through **llama.cpp server** or **LM Studio** OpenAI-compatible endpoints.
- GGUF weights are downloaded separately; no model binaries are committed.
- CPU-first defaults: configurable thread count, low-temperature structured planning, bounded context/output.
- Safe scaffold mode creates directories and empty files only. It never executes generated code.
- A deterministic, technology-aware fallback planner is available when the model server is offline.
- `--dry-run` previews a proposed tree without touching the filesystem.

> A GGUF file is a model container, not a universal architecture. For llama.cpp/LM Studio compatibility, use a GGUF exported for an architecture supported by the installed runtime. LionAI consumes compatible GGUF models through the runtime API rather than pretending an arbitrary custom neural architecture can be loaded.

## Recommended starter model

Use a compact instruct GGUF (for example, a 0.5B–1.5B class model in Q4_K_M) for low memory use. Download the GGUF from its publisher and load it in LM Studio, or start llama.cpp server. Model quality and speed depend on quantization, context size, CPU, and prompt complexity.

## Quick start (Windows)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
pip install -e ".[dev]"
Copy-Item .env.example .env
```

Load a GGUF in LM Studio and start its local server (default: `http://127.0.0.1:1234/v1`), then:

```powershell
lionai "Create a Flask e-commerce platform with authentication, admin dashboard, REST API, tests and Docker"
```

Preview without creating files:

```powershell
lionai "Create a Rust desktop application" --dry-run
```

Or use llama.cpp:

```bash
llama-server -m ./models/model.gguf --host 127.0.0.1 --port 8080 -t 8 -c 4096
```

Set `LIONAI_BASE_URL=http://127.0.0.1:8080/v1` and `LIONAI_MODEL=local-model`.

## CLI

```bash
lionai "Build a Rust desktop note-taking app" --output ./generated
lionai "Build a React dashboard with a FastAPI backend" --output ./workspace --dry-run
lionai --check
```

The generated project root name is selected by the model (or deterministic fallback), normalized for filesystem safety, and created under the output directory. Existing targets are never overwritten unless `--overwrite` is supplied; merge mode preserves existing file contents.

## Configuration

See `.env.example`. Important settings: `LIONAI_BASE_URL`, `LIONAI_MODEL`, `LIONAI_API_KEY`, `LIONAI_THREADS`, `LIONAI_CONTEXT_SIZE`, and `LIONAI_MAX_FILES`.

## Development

```bash
pip install -e ".[dev]"
pytest
```

## Scope and limitations

LionAI currently plans and scaffolds repository structure. It does not claim that empty files form a working application, does not execute generated scripts, and does not train a capable language model from random weights. A genuinely useful language model requires substantial training data and compute; the practical CPU-first route is a small supported pretrained GGUF plus LionAI's constrained planner and validators.

## License

See [LICENSE](LICENSE).
