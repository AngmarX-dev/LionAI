# Dataset Splitting and Tokenizer

## Deterministic split manifest

From the repository root:

```bash
python -m lionai.data_split
pytest
```

The split command reads only `lionai/data/scratch/instruction_batch_*.jsonl` and
`pretraining_batch_*.jsonl`, then writes `lionai/data/scratch/split_manifest.json`.
It never reads or modifies `lionai/data/evaluation.jsonl`. Records are grouped by
(record type, language, domain), and a stable SHA-256 assignment keeps each group in one
of train, validation, or holdout. Nominal ratios are 80/10/10; actual record percentages
vary because assignment is by group.

## Tokenizer implementation

Install the optional dependency:

```bash
pip install -e ".[tokenizer]"
python scripts/train_tokenizer.py
```

The script trains SentencePiece Unigram and BPE candidates at vocabulary sizes 8,000 and
12,000. It reads text only through the split manifest: training records build the tokenizer,
validation records measure fertility, and holdout remains untouched for later model selection.
The independent `lionai/data/evaluation.jsonl` is never read.

Text is pre-normalized with Unicode NFKC and SentencePiece uses identity normalization so
Persian ZWNJ (U+200C) remains available as a boundary signal. Byte fallback covers unseen
Unicode, punctuation, file paths, and code identifiers. Special token IDs are fixed for PAD,
BOS, EOS, and UNK, with user/assistant/project boundary markers.

Artifacts are written under `artifacts/tokenizer/`: model and vocabulary files for each
candidate, a normalized training text file, and `benchmark.json`. The report measures
validation pieces per whitespace-delimited word by language and record kind. This fertility
metric is useful for comparison but is not a standalone quality score.

## Important limitations

The current corpus is small and synthetic. SentencePiece may produce a vocabulary smaller
than the requested size because `hard_vocab_limit=False`; compare the actual vocabulary size
in the report. These results are preliminary and cannot establish broad Persian/English coverage.
No model weights are trained and no GGUF is generated in this phase.
