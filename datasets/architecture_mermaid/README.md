# Architecture-derived LionAI dataset

This pipeline converts `autoshift/Technical-Architectures-Large/dataset_1.jsonl`
into an auxiliary LionAI prompt/target corpus.

## Scope and limitations

The source contains architecture metadata and Mermaid diagrams, not software
requirements paired with implementation file trees. A component graph cannot
reliably reveal whether a system uses Flask, Django, React, Spring, or another
stack, nor can it infer its actual source-code layout.

The converter therefore creates **documentation-project trees only**:
- `README.md`
- architecture overview and constraints documents
- the Mermaid diagram artifact
- one documentation file per extracted component

It does not fabricate application source-code paths. Records are marked with
`derived_target=true` and
`target_scope=documentation_tree_not_implementation_tree`.

## Run locally

```bash
python scripts/convert_architecture_mermaid_dataset.py \
  --input dataset_1.jsonl \
  --output-dir artifacts/architecture-derived \
  --sampling-weight 0.1
```

Outputs:
- `train.jsonl.gz`, `validation.jsonl.gz`, `holdout.jsonl.gz`
- `quarantine.jsonl`
- `report.json`

Malformed or prose-contaminated Mermaid records are quarantined. Split assignment
is deterministic by source record ID. The converter does not claim full Mermaid
grammar validation; it checks supported diagram headers and basic graph structure.

## GitHub Actions

Run **Build LionAI architecture-derived dataset** manually, or push a change to
the converter. The workflow downloads the source file from Hugging Face, runs
tests, converts it, and uploads `lionai-architecture-derived-dataset` as an
Actions artifact.

## Training integration

The generated split files use the same `prompt`, `target`, and `metadata`
envelope expected by the existing LionAI dataset mixer. Supply the extracted
artifact directory as `--weak-dir` to
`scripts/build_dataset_mixture.py`.

Keep the source as auxiliary weak supervision. The existing mixer assigns weights
based on the configured weak-to-curated ratio; it does not preserve the source row
weight as the final mixture weight. Do not treat these derived documentation trees
as gold-standard software implementation trees or merge them into the curated
requirements benchmark.
