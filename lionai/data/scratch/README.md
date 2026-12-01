# LionAI Scratch Dataset

Original synthetic material authored specifically for the LionAI from-scratch experiment.

## Batches
- Batch 001: 16 instruction records and 16 pretraining passages.
- Batch 002: 24 instruction records and 24 pretraining passages.
- Batch 003: 22 instruction records and 36 pretraining passages.
- Batch 004: expanded technical pretraining passages.
- Batch 005: 98 additional pretraining passages across architecture, requirements, Python, JavaScript, TypeScript, security, databases, APIs, testing, observability, DevOps, cloud, operating systems, systems languages, mobile, frontend, games, machine learning, data engineering, documentation, and quality engineering.

## Formats
Instruction records contain natural-language requests and structured project path plans. Pretraining records contain domain-tagged explanatory prose. Generated scaffolds are path plans only and must never be executed during validation.

## Limitations
All material is synthetic and authored for LionAI; it is not extracted from ChatGPT internals, private datasets, or model weights. Synthetic technical claims require review. Keep evaluation fixtures out of training data, deduplicate normalized text, split by topic and near-duplicate clusters, and validate JSONL before training. This remains a seed corpus, not enough to train a capable general-purpose model from random initialization. Adding data does not train weights or create a GGUF artifact.

Do not include credentials, personal data, or operational secrets.
