# LionAI Scratch Dataset

Original synthetic material authored specifically for the LionAI from-scratch experiment.

## Batches
- Batch 001: 16 instruction records and 16 pretraining passages.
- Batch 002: 24 instruction records and 24 pretraining passages.
- Batch 003: 22 instruction records and 36 pretraining passages.
- Batch 004: expanded technical pretraining passages.
- Batch 005: 98 English technical pretraining passages across 28 domains.
- Batch 006: 130 bilingual reasoning and engineering passages (64 Persian and 66 English) covering 62 domain labels.
- Batch 007: 116 bilingual systems and model-engineering passages (66 Persian and 50 English) covering 53 domain labels.
- Batch 008: 88 additional bilingual architecture and systems passages (44 Persian and 44 English) covering 24 domain labels.

## Record format
Pretraining records include a stable id, domain, language, text, provenance marker, batch number, and review status. Batches 006–008 use `language` values `fa` and `en`. Instruction records contain natural-language requests and structured project path plans.

## Provenance and quality
All material is synthetic and authored for LionAI. It is not extracted from ChatGPT internals, private datasets, or model weights. Synthetic technical claims require independent review. Deduplicate normalized and near-duplicate text across batches, preserve held-out evaluation data, and split by topic/source before training. Do not include credentials, personal data, or operational secrets.

## Limitations
This is a seed corpus, not enough to train a capable general-purpose model from random initialization. Small runs validate ingestion and training code, not broad language competence. Adding data does not train weights or create a GGUF artifact. GGUF release requires a trained checkpoint, compatible architecture conversion, tokenizer metadata, and a successful runtime smoke test with llama.cpp or LM Studio.
