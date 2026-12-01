# LionAI dataset and CPU-first GGUF plan

## Primary external dataset

Use JetBrains Research – Template Generation as the first real-project source:
https://huggingface.co/datasets/JetBrains-Research/template-generation

It provides project descriptions, topics, repository metadata, README text and
source-repository links. The dataset card reports 565 Python, 81 Java, 19 Kotlin and
17 Android records, with source repositories under MIT, Apache-2.0, BSD-3-Clause or
BSD-2-Clause licenses.

LionAI's importer uses only descriptions, topics, declared licenses and GitHub directory
and file paths. It does not copy source-code contents. The train split is used for
training; the manually verified test split is held out for evaluation. See
JETBRAINS_DATASET.md.

## Training and model constraints

The project remains a random-initialized scratch-model experiment. No pretrained model
is used. A small corpus and tiny model cannot become a capable general-purpose LLM merely
by exporting to GGUF. The immediate goal is to improve the project-tree task and measure
it honestly.

The final runtime target remains llama.cpp and LM Studio with CPU inference. GGUF F32
is retained as requested; no Q4_K_M conversion is part of this pipeline. The tokenizer uses a 1,024-piece starting vocabulary with automatic expansion if the\ncorpus character alphabet requires more pieces. F32 increases
storage and memory requirements, so CPU speed and memory must be measured on the target
Windows laptop rather than inferred from GitHub Actions.

## Evaluation gates

- Validate dataset schema, source provenance and license allowlist.
- Keep JetBrains test records outside the training manifest.
- Split records by source repository to avoid repository-level leakage.
- Evaluate project-name quality, path precision/recall, tree validity and unseen prompts.
- Test original F32 GGUF in llama.cpp and separately verify LM Studio loading.
- Keep the deterministic planner fallback available while the scratch model remains experimental.
