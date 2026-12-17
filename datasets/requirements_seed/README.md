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

28 manually curated projects across web backends, web applications, mobile,
desktop/native, games, CLI/system tools, machine learning, data engineering,
and infrastructure. There are 18 training seed projects, five validation
seeds, and five holdout seeds. The generated prompt counts are 72 train, 20
validation, and 20 holdout examples. The split
is intentionally by project seed, not by paraphrase.

This is an expanded pilot seed set, not a sufficient final training corpus.
The validation and holdout sets are especially small; expand the seed set
before drawing reliable model-quality conclusions. Keep the independent
`evaluation/requirements_benchmark.jsonl` separate from all training data.
