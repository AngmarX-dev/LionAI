# Curated v2 training data

The v2 scratch experiment uses a task-aligned corpus rather than treating a short
repository About description as a complete specification of an arbitrary repository.

The deterministic builder creates 36 distinct scaffold targets across 12 technology
profiles and three project scopes (basic, production, modular/library). Each target has
four prompt phrasings, for 144 instruction records. The four phrasings for one target
share a source group, so they cannot leak between training, validation and holdout.
Every prompt explicitly states the capabilities represented by its target tree.

Generate the corpus and audit it:

```powershell
python scripts/build_curated_dataset_v2.py
python scripts/audit_dataset.py --json-out artifacts/dataset-audit/curated-v2.json
```

Build an isolated deterministic split manifest. This is important: do not use the
default discovery mode for this experiment, because that would mix the older
repository-import and pretraining batches into the v2 corpus.

```powershell
python -m lionai.data_split --files lionai/data/scratch/instruction_batch_curated_v2.jsonl --output lionai/data/scratch/split_manifest_v2.json
```

Then train with the tokenizer that passed the llama.cpp parity smoke test:

```powershell
python scripts/train_scratch.py --tokenizer artifacts/bpe-smoke/lionai-bpe-smoke-2048.model --manifest lionai/data/scratch/split_manifest_v2.json --data-dir lionai/data/scratch --output-dir artifacts/scratch-model-v2 --epochs 20 --d-model 512 --heads 8 --layers 8 --context-size 512 --batch-size 2 --learning-rate 0.0001 --threads 4 --device cuda --patience 5
```

This is a controlled data-quality experiment, not yet a production-grade corpus.
There are 36 distinct target trees; paraphrases improve prompt robustness but do not
increase the number of unique architectures. Inspect the split counts and independent
holdout scores before deciding whether to expand the corpus or export GGUF. Do not
reuse the previous checkpoint: v2 changes the dataset and must start from random weights.
