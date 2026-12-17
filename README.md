# LionAI — Clean Rebuild

## Objective

Build a compact, CPU-friendly project-structure generation model that:

- accepts natural-language requests in Persian and English;
- covers multiple programming languages, frameworks, and project categories;
- invents a suitable project name;
- returns a valid JSON directory/file tree, without generating file contents;
- exports to GGUF for llama.cpp and LM Studio;
- targets a quantized model size of at most 300 MB.

Development hardware target: Windows 11, Intel Core i5-12450HX, 24 GB RAM, NVIDIA RTX 4050 Laptop GPU with 6 GB VRAM.

## Dataset source and limitations

The extracted corpus is stored in `datasets/raw_data_per_repository/<year>/<owner>_<repository>.csv`. These per-repository CSVs are headerless and contain two columns: `relative_path,kind`. Kind codes are normally `f` (file) and `d` (directory).

The older consolidated CSV format has five columns: `project_id`, `year`, `project_name`, `path`, and `kind`.

**Important:** this corpus contains repository paths and entry kinds, not source-code contents, natural-language user requests, or application feature specifications. Technology and category labels inferred from paths are weak signals. It is useful for realistic tree shapes, but cannot alone teach arbitrary requirements-to-architecture reasoning.

## Weakly supervised repository corpus

Run from the repository root in PowerShell:

```powershell
python scripts/prepare_training_data.py --raw-dir "datasets\\raw_data_per_repository" --output-dir "artifacts\\datasets\\lionai-ready" --min-entries 5 --max-entries 128
```

This pipeline normalizes paths, removes unsafe/duplicate entries, splits by repository identity, infers conservative language/framework/category signals, and creates bilingual weak-label examples. Oversized trees are skipped rather than silently truncated.

## Curated requirements-to-tree dataset

A separate curated seed set lives in `datasets/requirements_seed/curated_project_seeds.jsonl`. It now contains 68 manually authored project specifications and corresponding project trees, with Persian and English prompts. Coverage includes web backends and apps, mobile, desktop/native, games, CLI/system tools, machine learning, data engineering, GIS, IoT, robotics, browser extensions, documentation, infrastructure, developer tooling, database extensions, and workflow systems.

Build and validate it with:

```powershell
python scripts/build_curated_instruction_dataset.py --seeds datasets/requirements_seed/curated_project_seeds.jsonl --output-dir artifacts/datasets/curated-requirements
```

The generated splits are:
- train: 28 project seeds / 112 prompt examples
- validation: 20 project seeds / 80 prompt examples
- holdout: 20 project seeds / 80 prompt examples

Each seed has two Persian and two English prompt variants. All variants for a project stay in the same split. This is a broader pilot, not a statistically sufficient final dataset or approval to train. Each tree still needs human review, and the benchmark must remain independent.

GitHub Actions workflow: `.github/workflows/build-curated-requirements-dataset.yml`. It tests the builder, generates the data, validates schema and split leakage, and uploads the `lionai-curated-requirements-dataset` artifact.

Keep `evaluation/requirements_benchmark.jsonl` separate from all training data. It is an independent requirements-based evaluation set.

## Weighted training sampler

The mixed dataset stores a `metadata.sampling_weight` on every row. The
`lionai.data.weighted_sampler.sample_training_indices` helper consumes those
weights with deterministic sampling **with replacement** and is restricted to
the training split. Its default epoch length equals the number of source rows.
With the current 3:1 weak-to-curated total sampling-weight policy, curated
examples contribute approximately 25% of draws per epoch and are intentionally
oversampled relative to their raw count.

Example integration for a future PyTorch trainer:

```python
from lionai.data.weighted_sampler import sample_training_indices

indices = sample_training_indices(train_rows, seed=epoch)
# Build the epoch's training view from train_rows[index] for index in indices.
```

Validation and holdout must be loaded sequentially without this sampler.
This helper is framework-independent; it does not claim that a model trainer,
optimizer, checkpointing, or GGUF exporter exists yet.

## Tokenizer evaluation

`scripts/evaluate_tokenizers.py` compares SentencePiece BPE vocabulary candidates using train-only tokenizer fitting and validation/holdout length measurements. The initial evaluation favored vocabulary 2,048 with context 4,096 for the current corpus. This is a provisional data-fit recommendation, not a final model architecture decision. Measure CPU latency and quality before locking context length.

## Tests

Run the focused data-pipeline tests:

```powershell
python -m pytest tests/test_raw_repository_corpus.py tests/test_repository_corpus.py tests/test_repository_analysis.py tests/test_instruction_dataset.py tests/test_instruction_validation.py tests/test_dataset_quality_audit.py tests/test_tokenizer_evaluation.py tests/test_benchmark_evaluation.py tests/test_curated_instruction_dataset.py tests/test_dataset_mixer.py tests/test_weighted_sampler.py -q
```

## Training gate — not yet approved

Do not start model training merely because preprocessing completed. Before training:

- expand curated requirement examples further, especially with genuinely new project archetypes;
- review every curated tree and add technology-specific edge cases;
- decide and document a controlled mixture/weighting policy for curated and weakly supervised examples;
- measure token lengths on the exact merged training corpus;
- verify JSON/schema validity and zero group leakage;
- evaluate generated outputs on independent Persian and English requirements;
- measure project-name quality, path validity, tree coherence, required-feature coverage, and CPU generation latency.

The current data pipeline intentionally does not claim that LionAI is ready to train. A small model trained only on path-derived examples should be described as a project-tree structure generator, not a general-purpose coding assistant.
