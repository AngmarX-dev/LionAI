# LionAI — Clean Rebuild

## Objective

Build a compact, CPU-friendly project-structure generation model that:

- accepts natural-language requests in Persian and English;
- covers multiple programming languages, frameworks, and project categories;
- invents a suitable project name;
- returns a valid JSON directory/file tree, without generating file contents;
- exports to GGUF for llama.cpp and LM Studio;
- targets a quantized model size of at most 300 MB.

Development hardware target: Windows 11, Intel Core i5-12450HX, 24 GB RAM, NVIDIA RTX 4050 Laptop GPU with 6 GB VRAM. CPU inference is the deployment priority.

## Dataset source and limitations

The extracted corpus is stored in `datasets/raw_data_per_repository/<year>/<owner>_<repository>.csv`. These per-repository CSVs are headerless and contain two columns: `relative_path,kind`. Kind codes are normally `f` (file) and `d` (directory).

The older consolidated CSV format has five columns: `project_id`, `year`, `project_name`, `path`, and `kind`.

**Important:** this corpus contains repository paths and entry kinds, not source-code contents, natural-language user requests, or application feature specifications. Technology and category labels inferred from paths are weak signals. The dataset is useful for learning realistic tree shapes, naming conventions, and file/folder relationships, but alone it cannot teach the model to infer arbitrary requirements.

## One-command data preparation

Run from the repository root in PowerShell:

```powershell
python scripts/prepare_training_data.py --raw-dir "datasets\raw_data_per_repository" --output-dir "artifacts\datasets\lionai-ready" --min-entries 5 --max-entries 128
```

The pipeline:

1. Reads one repository snapshot at a time; original CSV files are never modified.
2. Maps `f/d` to `file/directory`, normalizes separators, rejects unsafe paths, and removes duplicate paths.
3. Groups snapshots by normalized CSV filename stem. The same repository filename across different years is assigned to the same split.
4. Writes deterministic 90/5/5 train, validation, and holdout repository corpora.
5. Infers conservative language, framework-marker, category, and architecture signals from paths.
6. Deduplicates unchanged snapshots within each repository history, then builds Persian and English prompt/JSON-target examples for eligible trees.
7. Validates JSON schema, relative paths, duplicate entries, metadata, and cross-split repository leakage.

Generated outputs:

```text
artifacts/datasets/lionai-ready/
├── repository-corpus/
│   ├── train.jsonl.gz
│   ├── validation.jsonl.gz
│   ├── holdout.jsonl.gz
│   └── raw-corpus-report.json
├── instruction-corpus/
│   ├── train.jsonl.gz
│   ├── validation.jsonl.gz
│   ├── holdout.jsonl.gz
│   └── instruction-report.json
├── instruction-validation.json
└── PREPARATION_SUMMARY.json
```

The `max-entries` limit skips oversized snapshots rather than silently truncating them. The generated examples are a weakly supervised baseline: they describe broad technology/category signals and do not invent unsupported application features.

## Tests

Run the focused data-pipeline tests:

```powershell
python -m pytest tests/test_raw_repository_corpus.py tests/test_repository_corpus.py tests/test_repository_analysis.py tests/test_instruction_dataset.py tests/test_instruction_validation.py -q
```

## Training gate — not yet approved

Do not start model training merely because preprocessing completed. Before training, inspect:

- raw and instruction split counts and category/language coverage;
- validation report and zero group leakage;
- prompt and target token-length distributions using the final tokenizer;
- target truncation rate under the selected context length;
- JSON/schema validity after actual model decoding;
- an independent evaluation set with diverse, realistic Persian and English requests;
- baseline performance for project-name quality, path validity, tree coherence, and category coverage.

The current data pipeline intentionally reports preparation results without claiming that the model is ready to train. A small model trained only on these path-derived examples should be described as a project-tree structure generator, not a general-purpose coding assistant.
