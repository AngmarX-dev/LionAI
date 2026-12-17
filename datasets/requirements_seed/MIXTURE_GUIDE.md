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

## Measured run (17 December 2026)

GitHub Actions run [49981027140](https://github.com/AngmarX-dev/LionAI/actions/runs/49981027140) completed successfully using the prepared repository artifact and the 68-project curated dataset.

| Split | Curated | Weak | Total |
|---|---:|---:|---:|
| Train | 112 | 9,204 | 9,316 |
| Validation | 80 | 466 | 546 |
| Holdout | 80 | 450 | 530 |
| **Total** | **272** | **10,120** | **10,392** |

With target weak:curated sampling mass 3:1, the mixer assigned weak-example weights of approximately 0.0365 (train), 0.5150 (validation), and 0.5333 (holdout), yielding a 25% curated sampling share in each split. All examples were retained; zero exact duplicate rows were removed.

### SentencePiece BPE length measurements

Tokenizers were trained on the mixed train split only. Validation and holdout were used for length measurement.

| Vocabulary | Tokenizer file | Holdout p95 | Holdout p99 | Maximum | Overflow at 2,048 |
|---:|---:|---:|---:|---:|---:|
| 1,024 | 253,382 bytes | 2,451 | 3,042 | 4,458 | 12.642% |
| 2,048 | 267,243 bytes | 2,264 | 2,584 | 3,745 | 7.925% |
| 4,096 | 295,948 bytes | 2,097 | 2,443 | 3,403 | 5.660% |

The current evaluator selects **vocabulary 1,024 with context 4,096** as the smallest tested vocabulary/context pair meeting its <=1% holdout-overflow threshold (measured overflow: 0.755%). This is a tokenizer/context recommendation only. The tokenizer file size is not the language-model size and does not establish CPU speed or GGUF size.

The next required work is to integrate weighted sampling into the actual training loader and expand the curated requirements set substantially. The current 112 curated training examples are a useful pilot, not enough evidence for broad general-purpose project-architecture competence. **Model training remains blocked** until the sampler, independent benchmark scoring, and CPU inference profiling are in place.

