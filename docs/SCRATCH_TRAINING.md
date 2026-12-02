# LionAI scratch Transformer and training engine

LionAI's experimental neural generator is a decoder-only Transformer initialized from random
weights. It does not load or fine-tune an external model. The neural model is specialized for
project names, short summaries, and relative file/directory paths; it is not a general-purpose
chat assistant.

## Architecture

- Llama-compatible decoder blocks with causal self-attention and rotary position embeddings
- RMSNorm and SwiGLU feed-forward layers
- Tied token embeddings and language-model output weights
- SentencePiece Unigram tokenizer with dedicated `<|user|>` and `<|assistant|>` symbols
- Assistant-response-only next-token loss for instruction records
- AdamW, gradient clipping, deterministic seed, and train/validation checkpoints

The earlier 256-wide, 4-layer configuration (about 4.7 million parameters with a 2,048-token
vocabulary) was a pipeline smoke-test profile. It loaded in llama.cpp but produced poor
conditional project-tree outputs. The recommended starting profile is now width 512, 8 heads,
8 layers, 512-token context, batch size 2, and 10 epochs. This is about 34 million parameters
with a 2,048-token vocabulary. The F32 file is still compact, and Q4_K_M is substantially
smaller for CPU inference.

This is a new training run from random initialization. Do not reuse the old 4.7M checkpoint
with the new settings; the GGUF must be exported from the newly trained checkpoint and its
matching tokenizer.

## Install and run (Windows / PowerShell)

Install the optional training and export dependencies:

```powershell
pip install -e ".[training,export]"
python -m lionai.data_split
python scripts/train_tokenizer.py --vocab-sizes 2048 --model-types unigram
python scripts/train_scratch.py --tokenizer artifacts/tokenizer/lionai-unigram-2048.model --epochs 10 --batch-size 2 --learning-rate 0.00015 --d-model 512 --heads 8 --layers 8 --context-size 512 --threads 4 --device cuda
python scripts/export_gguf.py --checkpoint artifacts/scratch-model/checkpoint-best.pt --tokenizer artifacts/tokenizer/lionai-unigram-2048.model --output artifacts/gguf/lionai-scratch-f32.gguf
python scripts/validate_gguf.py --checkpoint artifacts/scratch-model/checkpoint-best.pt --tokenizer artifacts/tokenizer/lionai-unigram-2048.model --gguf artifacts/gguf/lionai-scratch-f32.gguf --llama-cli C:\path\to\llama-cli.exe
python scripts/compare_tokenizer_ids.py --tokenizer artifacts/tokenizer/lionai-unigram-2048.model --gguf artifacts/gguf/lionai-scratch-f32.gguf --llama-tokenize C:\path\to\llama-tokenize.exe
python scripts/compare_checkpoint_gguf.py --checkpoint artifacts/scratch-model/checkpoint-best.pt --tokenizer artifacts/tokenizer/lionai-unigram-2048.model --gguf artifacts/gguf/lionai-scratch-f32.gguf --llama-cli C:\path\to\llama-cli.exe --device cuda
python scripts/evaluate_holdout.py --checkpoint artifacts/scratch-model/checkpoint-best.pt --tokenizer artifacts/tokenizer/lionai-unigram-2048.model --device cuda
```

If CUDA is unavailable, change `--device cuda` to `--device cpu`. CUDA training is recommended
on the RTX 4050; CPU inference remains the deployment target. Keep the tokenizer path identical
between training and export. Before comparing model logits, require exact token-ID parity using
`compare_tokenizer_ids.py`. It checks English, Persian, mixed path/code, and special-token prompts
against the tokenizer embedded in GGUF. It exits with code 2 on any mismatch and writes a per-prompt
report to `artifacts/tokenizer-parity.json`. Use `llama-tokenize.exe` from the same llama.cpp build
as the `llama-cli.exe` used for inference.

Training writes `checkpoint-last.pt`, `checkpoint-best.pt`, and `training_report.json`.
The best checkpoint is selected by validation cross-entropy, not by generation quality. Training
uses early stopping by default (`--patience 3 --min-delta 0.001`); the run stops after three
validation checks without a meaningful improvement. Review `best_epoch` and `stopped_early` in
the report. Run the holdout generation benchmark and GGUF fidelity validator before treating
the model as usable.

## Data boundaries and limitations

Only manifest-selected train and validation rows are loaded. Instruction examples include both
the natural-language request and the normalized structured JSON target; loss is applied only
to tokens after `<|assistant|>`. Validation computes loss but does not update weights. The
holdout split and independent evaluation set are not used during training.

A lower validation loss does not prove that the model can design a good project tree. Evaluate
on unseen prompts and repositories, checking JSON validity, project-name relevance, path
relevance, duplicates, parent-directory consistency, and required components. If these metrics
do not improve, collect more diverse licensed examples rather than blindly adding epochs.

The scratch model is a specialized experimental model. For reliable production output, use
LionAI's schema validation, retrieval, and deterministic offline fallback around the GGUF
runtime; do not rely on unconstrained raw generation alone.
