# LionAI Dataset Engineering

## Scope

This stage adds a deterministic, dependency-free audit for the synthetic scratch corpus. It reads only
`lionai/data/scratch/instruction_batch_*.jsonl` and `pretraining_batch_*.jsonl`. It never edits the
corpus, reads the held-out evaluation file, trains weights, creates a tokenizer, builds project
scaffolds, or executes generated content.

## Run

From the repository root:

```bash
python scripts/audit_dataset.py
python scripts/audit_dataset.py --threshold 0.82 --json-out artifacts/dataset-audit.json
pytest
```

The command returns a non-zero exit code for malformed records, duplicate IDs, or exact duplicate
texts. Near-duplicate candidates are reported for human review and do not automatically fail the
audit. The threshold is token-set Jaccard similarity, scoped to the same record type and explicit
language. This conservative lexical check cannot identify paraphrases or guarantee semantic
uniqueness.

## Baseline snapshot (branch head 0ec20ae)

A read-only scan of the 14 scratch JSONL files found:

| Measure | Result |
|---|---:|
| Total records | 737 |
| Instruction records | 150 |
| Pretraining records | 587 |
| Unique IDs | 737 |
| Exact duplicate text groups | 0 |
| Near-duplicate candidates at 0.78 | 0 |
| Distinct domain labels | 270 |
| Records without explicit language metadata | 229 |
| Parse/schema errors in required fields | 0 |

Language metadata counts are 264 English, 244 Persian, and 229 unspecified. The unspecified
records are legacy pretraining examples created before language metadata was standardized; they
must not be silently relabeled based on guesses. Instruction records have explicit language labels.

The counts above describe the current files, not factual quality or model capability. The material
is synthetic and remains unreviewed. A clean structural audit does not establish that technical
claims are correct, that near-duplicates are semantically absent, or that the corpus is sufficient
for useful pretraining from random initialization.

## Data quality policy

1. Preserve original records; the audit is read-only.
2. Keep stable IDs and provenance on every new record.
3. Require explicit language labels on new records.
4. Review technical claims independently before promoting records from synthetic/unreviewed status.
5. Keep evaluation prompts isolated from training data; split by topic and source family, not random
   individual rows, to reduce leakage.
6. Review lexical near-duplicate candidates manually. Do not delete records solely from a similarity
   score, especially bilingual explanations or examples that share standard terminology.
7. Do not count fallback planner output as model success in model evaluation.

## Next engineering gate

After review of legacy language metadata and human review of candidate content, add a deterministic
train/validation manifest with group-aware splitting. The manifest must keep all records from one
topic/source family in one split and must never import `lionai/data/evaluation.jsonl` into training.
Tokenizer design and scratch training should follow only after this gate is reproducible.
