# LionAI — Clean Rebuild

This branch is the clean starting point for rebuilding LionAI from the repository dataset:

C:\Users\ehsan\Downloads\raw_data_per_repository\lionai_training_dataset_clean.csv

## Objective

Build a compact, CPU-friendly project-structure generation model that:
- accepts natural-language requests in Persian and English;
- supports projects across programming languages, frameworks, and application types;
- generates a project name and a valid JSON directory/file tree;
- exports to GGUF for llama.cpp and LM Studio;
- targets a final quantized model size of at most 300 MB.

## Rebuild principles

1. Start with dataset inspection and reproducible preprocessing.
2. Prevent repository and cross-year snapshot leakage between train, validation, and holdout.
3. Establish measurable baselines before model training.
4. Keep experiments small until data quality, tokenizer behavior, and JSON generation are validated.
5. Do not claim general capability from training loss or GGUF export alone.
6. Preserve the repository's main branch; all rebuild work belongs on this branch.

## Dataset schema

The source CSV contains:

- project_id
- year
- project_name
- path
- kind (file or directory)

The CSV describes repository trees; it does not contain natural-language user requests. Any instruction/response training examples derived from it must be constructed transparently and evaluated for quality.

## Current data pipeline

1. scripts/audit_repository_dataset.py audits the original CSV.
2. scripts/prepare_repository_corpus.py builds leakage-aware compressed repository-tree splits.
3. scripts/analyze_repository_corpus.py reports path-derived language, framework-candidate, category, and architecture signals.
4. scripts/build_instruction_dataset.py creates Persian and English prompt/JSON-target examples from eligible trees.

Build the instruction dataset after preparing the repository corpus:

```powershell
python scripts/build_instruction_dataset.py --input-dir "artifacts\datasets\repository-corpus" --output-dir "artifacts\datasets\instruction-corpus" --min-entries 5 --max-entries 128
```


The script writes train.jsonl.gz, validation.jsonl.gz, holdout.jsonl.gz, and instruction-report.json under the output directory. Each source repository remains in its existing split. Both language variants of a source tree remain in that same split.

### Instruction-data limitations

- The source contains paths and entry kinds, not source contents or user requirements.
- Technology and category labels are weak signals inferred from paths.
- Only explicit framework marker files are used; weak Flask-like clues are excluded.
- No application features are invented from absent evidence.
- Trees outside the configured size limits or with invalid paths are skipped, not truncated.
- Project names are synthetic and do not reuse source repository names.
- This is a first supervised baseline, not evidence that the model understands arbitrary software requirements.

## Hardware target

Development target: Windows 11, Intel Core i5-12450HX, 24 GB RAM, NVIDIA RTX 4050 Laptop GPU with 6 GB VRAM. CPU inference is the deployment priority.

## Status

Repository corpus preparation and technology-signal analysis are implemented and tested. The bilingual instruction-dataset builder is implemented; run its tests and inspect its report before any model training. No model training should begin until instruction-data quality and evaluation coverage are accepted.


## Prepare the extracted raw dataset

The raw archive has already been extracted into `datasets/raw_data_per_repository`. The new converter reads the per-repository CSVs directly; it does not require rebuilding the large consolidated CSV first.

Run the full preparation pipeline from the repository root:

```powershell
python scripts/prepare_training_data.py --raw-dir "datasets\raw_data_per_repository" --output-dir "artifacts\datasets\lionai-ready" --min-entries 5 --max-entries 128
```

The pipeline creates:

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

The converter:
- reads one repository snapshot at a time and leaves source CSVs unchanged;
- maps `f/d` to `file/directory`, normalizes separators, rejects unsafe paths, and removes duplicate paths;
- groups snapshots by normalized CSV filename stem, so the same repository name across years stays in one split;
- writes deterministic 90/5/5 train/validation/holdout gzip JSONL files;
- reports malformed rows, skipped snapshots, rejected paths, duplicate paths, and split counts.

The instruction builder then creates Persian and English prompts with JSON tree targets. This is a useful structural baseline, not a fully general requirements-to-project model: labels are inferred from paths and framework marker files, and no user feature requirements exist in the source data. The pipeline deliberately marks model training as **not approved** until token-length distribution, JSON/schema validity, category coverage, and an independent evaluation set have been checked.

Run the focused tests:

```powershell
python -m pytest tests/test_raw_repository_corpus.py tests/test_repository_corpus.py tests/test_repository_analysis.py tests/test_instruction_dataset.py tests/test_instruction_validation.py -q
```
