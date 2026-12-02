# Planning engine

LionAI is a structured project-tree generator, not a general-purpose chat interface.

- The local GGUF model receives a technology-aware architecture brief and returns one project JSON object.
- The inference client requests strict JSON Schema constrained decoding first. Compatible llama.cpp and LM Studio servers translate this schema into a decoding grammar, preventing tokens outside the required JSON shape from being emitted.
- Older servers fall back to JSON mode, then plain JSON parsing. The Pydantic schema and path-graph validator remain mandatory in every mode.
- A lightweight profile detector supplies a technology hint; explicit user requirements take priority.
- Retrieval selects a small number of same-profile repository examples as architectural guidance.
- If inference is unavailable or invalid, profile-specific starter trees keep the CLI usable.
- `lionai --dry-run "..."` prints the proposal without creating or modifying files.

The model still uses autoregressive token decoding internally. Structured decoding constrains the permitted output; it does not replace the Transformer with a non-generative algorithm. The validator then checks filesystem safety and tree consistency.

## Output contract

Exactly three top-level properties:

- `project_name`: short filesystem-safe ASCII name.
- `summary`: one concise description.
- `files`: bounded array of objects containing only `path` and `kind`; kind is `file` or `directory`.

Paths must be relative POSIX paths. Parent directories must be listed explicitly. File contents are never generated or executed.

## Current profile coverage

Python, TypeScript/JavaScript web, Rust, Go, Java, PHP, C/C++, .NET, mobile, data/ML, games, embedded systems, infrastructure, desktop applications, and a technology-neutral fallback. The neural model remains responsible for adapting architecture to detailed, mixed-stack and less common requests.
