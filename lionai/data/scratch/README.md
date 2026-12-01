# LionAI Scratch Dataset

Original synthetic material authored specifically for the LionAI from-scratch experiment.

## Batches
- Batch 001: 16 instruction records and 16 pretraining passages.
- Batch 002: 24 instruction records and 24 pretraining passages.
- Batch 003: 22 instruction records and 36 pretraining passages.

## Formats
Instruction JSONL records contain task, language, domain, natural-language input, structured expected output, and provenance/safety metadata. Outputs describe paths only; generated files must never be executed.

Pretraining JSONL records contain a domain-tagged explanatory passage and provenance metadata. These short passages are seed material, not a broad general-language corpus.

## Limitations and validation
- All records are synthetic and authored for LionAI; none are extracted from ChatGPT internals, private datasets, or model weights.
- Synthetic examples are not automatically verified facts. Review path conventions and technical claims before training.
- Keep evaluation fixtures out of training data. Split by project family and domain to reduce near-duplicate leakage.
- Deduplicate normalized inputs and targets, validate every JSONL line, and inspect train/validation/test distributions.
- This corpus is still far too small to train a capable general-purpose language model from random initialization. It is an initial domain-specific seed corpus.
- Adding data does not train weights. No model training or GGUF export is implied.

## Safety
Generated scaffolds are plans only. Never execute generated files during validation. Do not include real credentials, personal data, or operational secrets.
