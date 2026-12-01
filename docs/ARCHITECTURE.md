# Architecture

1. **Prompt interface** — CLI accepts a natural-language project brief.
2. **Local inference adapter** — OpenAI-compatible chat-completions API; works with LM Studio and llama.cpp server.
3. **Planner** — asks the model for JSON only; uses a deterministic fallback when inference is unavailable.
4. **Schema validation** — validates project name, relative paths, file count and duplicate paths.
5. **Scaffolder** — creates directories and zero-byte files; no subprocess execution and no code execution.

## CPU profile

Keep the GGUF model quantized (Q4_K_M is a practical starting point), context modest, output bounded, and thread count configurable. The model server owns inference scheduling; LionAI does not load PyTorch or CUDA. This keeps the application runtime small.

## Trust boundary

Model output is untrusted. Pydantic validation and path resolution reject absolute paths and traversal. The scaffolder only touches paths beneath the selected output root. No generated command is run.
