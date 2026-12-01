# Dataset Splitting and Tokenizer Design

## Deterministic split manifest

Run from the repository root:

```bash
python -m lionai.data_split
pytest
```

The command reads only the scratch instruction and pretraining JSONL batches and writes
`lionai/data/scratch/split_manifest.json`. It never reads or modifies
`lionai/data/evaluation.jsonl`. Records are grouped by (record type, language, domain), and a
stable SHA-256 assignment keeps every group in exactly one of train, validation, or holdout.
The nominal default is 80/10/10; actual record percentages can differ because assignment is
performed by group, not individual row. This is intentional to reduce topic leakage.

The manifest contains record IDs and source file names, not copies of training text. Rebuild it
after adding batches. Review split counts before training; if a split is empty or severely
imbalanced, adjust group definitions or ratios rather than breaking groups randomly.

## Tokenizer design decision (specification only)

The intended tokenizer is a compact, bilingual subword tokenizer suitable for Persian and English:

- Candidate algorithm: SentencePiece Unigram, with BPE as a benchmark.
- Initial vocabulary experiment: 8,000 and 12,000 entries; select by held-out fertility and byte coverage.
- Normalize Unicode with NFKC; preserve Persian ZWNJ as a meaningful boundary signal rather than deleting it.
- Reserve explicit IDs for PAD, BOS, EOS, UNK, and task boundary markers.
- Require byte fallback so names, paths, punctuation, code identifiers, and unseen Unicode remain representable.
- Keep case in code/path segments; evaluate case-folded prose only as a separate experiment.
- Measure token fertility separately for Persian prose, English prose, paths, identifiers, JSON, and mixed-language prompts.
- Do not train the tokenizer on `evaluation.jsonl`; use training text only, and keep validation text for model selection.

No tokenizer model is generated in this stage. The current corpus is small and synthetic; tokenizer
scores on it are preliminary and cannot establish broad language coverage. Before model training,
obtain reviewed and appropriately licensed text, record provenance, and benchmark vocabulary size
against actual context length and CPU memory budgets.

## Safety and reproducibility

This split is for data engineering only. It does not train model weights, generate a GGUF file,
run project scaffolding, or execute generated code.
