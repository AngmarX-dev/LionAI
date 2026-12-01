# LionAI Dataset Engineering

## Scope

The scratch corpus combines original synthetic seed examples with a path-only import of
JetBrains Research's Template Generation benchmark. The importer reads repository metadata
and Git tree paths only; it never downloads source-code blobs or file contents.

## External source

See JETBRAINS_DATASET.md for source, license allowlist, import procedure, provenance
fields and limitations. The JetBrains test split is written to evaluation_jetbrains.jsonl
and is never read by the training manifest.

## Data quality policy

1. Preserve original records and retain stable IDs.
2. Keep source URL, repository name, declared license and dataset split on every imported row.
3. Accept only the dataset card's MIT, Apache-2.0, BSD-3-Clause and BSD-2-Clause license set.
4. Never download or store source-code contents; train on descriptions, topics and path names.
5. Filter secrets-like paths, dependency folders and generated build output.
6. Split external examples by source repository so the same repository cannot cross splits.
7. Keep the JetBrains test split separate from train and validation.
8. Audit exact duplicates and near-duplicates; review technical claims independently.
9. Do not count fallback planner output as model success in model evaluation.

## Training representation

Instruction examples are serialized as a user prompt followed by the expected structured
JSON output. This ensures next-token training includes both the request and its target
project name/directory/file tree, rather than only learning to repeat the prompt.

## Important limitations

The external benchmark is strongly imbalanced toward Python, with fewer Java, Kotlin and
Android examples. It is not a broad general-purpose corpus. The small random-initialized
model remains experimental; importing real repository trees does not guarantee coherent
or accurate output. Keep independent evaluation and report per-language results.
