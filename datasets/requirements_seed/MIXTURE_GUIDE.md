# LionAI dataset mixture

The mixer combines two supervision sources without pretending they are equivalent:

- **Curated requirements examples** teach natural-language feature requests to project-tree decisions.
- **Weak repository examples** teach realistic repository path and file-kind patterns, but do not contain user requirements or feature semantics.

Run after building both source datasets:

```powershell
python scripts/build_dataset_mixture.py `
  --curated-dir artifacts/datasets/curated-instruction-corpus `
  --weak-dir artifacts/datasets/lionai-ready/instruction-corpus `
  --output-dir artifacts/datasets/lionai-ready/mixed-instruction-corpus `
  --weak-per-curated 3
```

All curated rows are retained. Weak rows are capped at three per curated row in each split (configurable), selected deterministically with a fixed seed. The default therefore aims for at least 25% curated examples when enough weak rows exist. This is a conservative starting policy, not a proven optimal ratio. Every output row is tagged with `metadata.dataset_source`.

The mixer checks source group IDs across train/validation/holdout and rejects leakage. It also removes exact prompt+target duplicates within each source split. It writes gzip JSONL plus `mix-report.json`.

Then evaluate tokenizer candidates against the mixed corpus:

```powershell
python scripts/evaluate_tokenizers.py `
  --input-dir artifacts/datasets/lionai-ready/mixed-instruction-corpus `
  --output artifacts/reports/mixed-tokenizer-evaluation.json
```

Tokenizer training uses only the mixed train split; validation and holdout are used only for sequence-length measurement. The independent requirements benchmark remains separate and must not be mixed into any training data.

**Training is not approved by this step.** Review the mix report, token-length distributions, independent benchmark outputs, and actual model CPU latency first.
