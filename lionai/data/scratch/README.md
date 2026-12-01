# LionAI Scratch Dataset

Original synthetic material authored specifically for the LionAI from-scratch experiment.

## Batches
- Batch 001: 16 instruction records and 16 pretraining passages.
- Batch 002: 24 instruction records and 24 pretraining passages.
- Batch 003: 22 instruction records and 36 pretraining passages.
- Batch 004: expanded technical pretraining passages.
- Batch 005: 98 English technical pretraining passages across 28 domains.
- Batch 006: 130 bilingual reasoning and engineering passages (64 Persian and 66 English) covering 62 domain labels.
- Batch 007: 116 additional bilingual systems and model-engineering passages (66 Persian and 50 English) covering 53 domain labels.

## Formats
Instruction records contain natural-language requests and structured project path plans. Pretraining records contain domain-tagged explanatory prose. Batches 006 and 007 include a `language` field (`fa` or `en`) to support language-aware filtering. Generated scaffolds are path plans only and must never be executed during validation.

## Data quality and provenance
All material is synthetic and authored for LionAI; it is not extracted from ChatGPT internals, private datasets, or model weights. Synthetic technical claims require independent review. Keep evaluation fixtures out of training data, deduplicate normalized text and near-duplicate clusters, split by topic and source, and validate every JSONL line before training. Prefer substantive, varied explanations over template-substituted text.

Do not include credentials, personal data, or operational secrets.

## Limitations
This is a seed corpus, not enough to train a capable general-purpose model from random initialization. A small corpus can validate ingestion and training code, but cannot provide broad language competence. Adding data does not train weights or create a GGUF artifact. A GGUF release still requires a trained checkpoint, compatible architecture conversion, tokenizer metadata, and a successful runtime smoke test with llama.cpp or LM Studio.
