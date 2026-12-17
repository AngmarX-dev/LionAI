# Curated requirements-to-tree seed set

This seed set is separate from the GitHub repository-path corpus. Each record
contains realistic feature-level requirements in Persian and English, a
manually curated project name/summary, and a complete directory/file tree.

## Build

From the repository root:

```powershell
python scripts/build_curated_instruction_dataset.py --seeds datasets/requirements_seed/curated_project_seeds.jsonl --output-dir artifacts/datasets/curated-requirements
```

The builder:
- emits only the required JSON target schema: `project_name`, `summary`, `files`;
- derives directory/file kinds from curated paths and adds missing parent directories;
- emits all Persian and English prompt variants;
- keeps every paraphrase of one seed project in the same split;
- validates JSON shape, safe paths, and split leakage.

## Current seed coverage

48 manually curated projects across web backends and applications, mobile,
desktop/native, games, CLI/system tools, machine learning, data engineering,
GIS, IoT, robotics, browser extensions, documentation, and infrastructure.
There are 28 training seed projects, ten validation seeds, and ten holdout
seeds. With two Persian and two English prompts per project, the generated
prompt counts are 112 train, 40 validation, and 40 holdout examples. The split
is intentionally by project seed, not by paraphrase.

This is a larger pilot seed set, not a sufficient final training corpus.
Every new tree still requires review, and the validation and holdout sets need
further expansion before reliable model-quality conclusions. Keep the
independent `evaluation/requirements_benchmark.jsonl` separate from all
training data.
