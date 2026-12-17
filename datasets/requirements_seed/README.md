# Curated requirements-to-tree seed set

This seed set is separate from the GitHub repository-path corpus. Each record
contains realistic feature-level requirements in Persian and English, a
manually curated project name/summary, an explicit primary-language label,
and a curated directory/file tree.

## Build

From the repository root:

```powershell
python scripts/build_curated_instruction_dataset.py --seeds datasets/requirements_seed/curated_project_seeds.jsonl --output-dir artifacts/datasets/curated-requirements
```

The builder:
- emits only the required JSON target schema: `project_name`, `summary`, `files`;
- derives directory/file kinds from curated paths and adds missing parent directories;
- emits Persian and English prompt variants;
- keeps all variants of one project seed in the same split;
- validates JSON shape, safe paths, file/parent consistency, and split leakage;
- reports project-level category, primary-language, and technology coverage;
- fingerprints target trees and flags duplicate tree groups separately from prompt counts.

## Current seed coverage

112 manually curated projects cover web backends and applications, mobile,
desktop/native, games, CLI/system tools, machine learning, data engineering,
GIS, IoT, robotics, browser extensions, documentation, infrastructure,
developer tooling, database extensions, and workflow systems.

Split counts:
- train: 50 project seeds / 200 prompt examples
- validation: 31 project seeds / 124 prompt examples
- holdout: 31 project seeds / 124 prompt examples

Each project has two Persian and two English prompts. Splits are assigned by
project seed, never by paraphrase, so prompts describing the same target tree
cannot leak across splits.

This is still a curated pilot rather than a sufficient final training corpus.
The larger held-out set improves evaluation coverage but does not prove broad
generalization. Review each tree, expand archetype diversity, and keep the
independent `evaluation/requirements_benchmark.jsonl` outside all training
data. Do not start model training until the merge policy, token lengths,
validation metrics, and independent benchmark are reviewed.
