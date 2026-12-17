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

All examples from both sources are retained. The option `--weak-per-curated 3` defines the **target sampling-mass ratio**, not a row cap: the sum of weak-example weights is three times the sum of curated-example weights in each split. Curated examples receive `metadata.sampling_weight=1.0`; weak examples receive a per-row weight computed to achieve the requested ratio. Every row is tagged with `metadata.dataset_source`.

This preserves the full repository corpus for tokenizer fitting and future sampling while preventing a trainer that consumes these weights from letting weak supervision dominate. **Important:** a training loop must explicitly use `metadata.sampling_weight` (for example, weighted sampling or weighted loss); simply iterating all rows once does not enforce the ratio.

The mixer checks source group IDs across train/validation/holdout and rejects leakage. It also removes exact prompt+target duplicates within each source split. It writes gzip JSONL plus `mix-report.json`.

Then evaluate tokenizer candidates against the mixed corpus:

```powershell
python scripts/evaluate_tokenizers.py `
  --input-dir artifacts/datasets/lionai-ready/mixed-instruction-corpus `
  --output artifacts/reports/mixed-tokenizer-evaluation.json
```

Tokenizer training uses only the mixed train split; validation and holdout are used only for sequence-length measurement. The independent requirements benchmark remains separate and must not be mixed into any training data.

**Training is not approved by this step.** Review the mix report, token-length distributions, independent benchmark outputs, and actual model CPU latency first.
