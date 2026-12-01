# LionAI Forge dataset and 200 MB model budget

## Dataset choice

LionAI's target is repository-tree planning, not general code completion. Large conversational/code corpora are therefore a poor direct fit: they contain substantial material that does not teach the target mapping from a project brief to safe, normalized paths.

The initial curated source is **LionAI Forge Structure Catalog**, bundled at `lionai/data/catalog.jsonl`. It contains small, auditable examples authored for this repository across Python/Flask/FastAPI, TypeScript/React, Rust, Go, Android/Kotlin, C++ and data/ML. These are synthetic curated examples, not a third-party benchmark and not ChatGPT training data. A deterministic lexical retriever selects up to two relevant examples as few-shot prompt context. Any future external records must include source, license and provenance metadata.

JSONL is preferred over SQLite at this scale: it is diff-friendly, portable, and needs no runtime dependency. The same record schema can later be imported into SQLite if the catalog grows substantially.

## Model under 200 MB

Recommended baseline: `HuggingFaceTB/SmolLM2-135M-Instruct` in GGUF `Q4_K_M`, approximately **105 MB**. The Q8_0 variant is approximately 145 MB, but Q4_K_M leaves more room under the strict limit.

- GGUF listing: https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF
- Base/instruct model: https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct

This is a very small model; treat it as a constrained planning assistant. LionAI's catalog, technology profiles, Pydantic validation and deterministic fallback provide consistency. Do not expect the reasoning quality of a multi-billion-parameter model.

The 200 MB limit here applies to the **GGUF model file**, not total process memory. Runtime memory also includes the context/KV cache, inference runtime, Python and the operating system. Measure resident memory and CPU tokens/second on the target machine.

## Training and evaluation

Do not train from random initialization under this size/time budget. Start with the small instruct checkpoint; consider fine-tuning only after collecting a much larger reviewed dataset and a held-out test set. Do not commit model binaries or large training dumps to Git.

Readiness gates: valid JSON/schema pass rate, technology selection, safe path handling, unseen combinations, CPU speed, peak memory, and successful loading in both llama.cpp and LM Studio. Keep the deterministic fallback available.
