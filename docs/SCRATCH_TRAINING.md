# LionAI scratch Transformer and training engine

This phase adds an experimental decoder-only Transformer whose parameters are initialized
randomly. It does not load or fine-tune an external language model.

## Architecture

- Token and learned positional embeddings
- Causal Transformer encoder blocks (causal attention mask)
- GELU feed-forward layers, pre-normalization and final layer normalization
- Tied token embedding and language-model output weights
- Next-token cross-entropy objective and AdamW optimizer
- Gradient clipping, deterministic seed, CPU thread control, epoch checkpoints

The default configuration is intentionally small: 4 layers, width 128, 4 attention heads,
context length 128. It is an engineering smoke-test profile, not a quality target. A small
vocabulary and width can reduce RAM further, but the tokenizer vocabulary must match the model.

## Install and run

The training dependencies are optional and are not installed by the normal runtime:

```powershell
pip install -e ".[training]"
python -m lionai.data_split
python scripts/train_tokenizer.py --vocab-sizes 8000 --model-types unigram
python scripts/train_scratch.py --tokenizer artifacts/tokenizer/lionai-unigram-8000.model --epochs 3 --threads 4
```

Training writes `artifacts/scratch-model/checkpoint-last.pt` and
`training_report.json`. Checkpoints contain model and optimizer state and can be resumed
manually by a future resume utility; automatic resume is not yet implemented.

## Data boundaries

Only manifest-selected train and validation rows are loaded. The train split updates weights;
validation computes loss only. The holdout split and independent `evaluation.jsonl` are not
used. Instruction rows currently contribute their natural-language input text; the structured
expected tree is not yet used as a target. That limitation must be addressed before treating
this as an instruction-following model.

## Important limitations

The current seed corpus is small and synthetic. A successful short run only validates the
training pipeline, tensor shapes, checkpoint writing and loss calculation. It does not create
a useful general-purpose assistant, and it does not produce GGUF. GGUF conversion needs a
compatible llama.cpp model implementation and explicit architecture/tokenizer metadata; it is
a separate subsequent phase.
