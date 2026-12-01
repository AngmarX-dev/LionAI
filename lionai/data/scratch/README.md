# LionAI Scratch Dataset

Original synthetic material authored specifically for the LionAI from-scratch experiment.

## Batches

- Batch 001: 16 instruction records and 16 pretraining passages.
- Batch 002: 24 instruction records and 24 pretraining passages.
- Batch 003: 22 instruction records and 36 pretraining passages.
- Batch 004: expanded technical pretraining passages (see BATCH_004.md; no standalone JSONL file is currently present in this directory).
- Batch 005: 98 English technical pretraining passages across 28 domains.
- Batch 006: 130 bilingual reasoning and engineering passages (64 Persian and 66 English) covering 62 domain labels.
- Batch 007: 116 bilingual systems and model-engineering passages (66 Persian and 50 English) covering 53 domain labels.
- Batch 008: 88 bilingual architecture and systems passages (44 Persian and 44 English) covering 24 domain labels.
- Batch 009: 20 bilingual project-structure instruction examples (10 Persian and 10 English) across 20 technology/domain labels.
- Batch 010: 20 bilingual complex project-structure instruction examples (10 Persian and 10 English), emphasizing constraints, multi-stack boundaries, ambiguous requirements, and edge cases.
- Batch 011: 24 bilingual deep computer-science pretraining passages (12 Persian and 12 English) covering operating systems, networking, compilers, concurrency, ML, and CPU optimization.
- Batch 012: 24 bilingual project-structure instruction examples (12 Persian and 12 English), covering ambiguous and conflicting requirements, technology selection, architecture constraints, and folder-only/file-only requests.

## Record formats

Pretraining records contain stable ids, domain, text, provenance, and (in newer batches) language,
batch, and review status. Instruction records use task=project_structure_generation with natural-language
input and an expected output containing a project name, summary, directories, and files. Generated
paths are examples only and must never be executed during validation.

## Provenance and quality

All material is synthetic and authored for LionAI. It is not extracted from ChatGPT internals, private
datasets, or model weights. Synthetic technical claims and structures require independent review.
Run `python scripts/audit_dataset.py` from the repository root for structural validation, ID checks,
and conservative lexical duplicate screening. The audit is read-only and does not modify the corpus.

## Split and tokenizer

Generate the reproducible train/validation/holdout manifest with `python -m lionai.data_split`.
Train tokenizer candidates with `pip install -e ".[tokenizer]" && python scripts/train_tokenizer.py`.
The independent evaluation set is excluded from both processes. See
`docs/DATASET_SPLITTING_AND_TOKENIZER.md` for details.

## Limitations

This is a seed corpus, not enough to train a capable general-purpose model from random initialization.
Small runs validate ingestion and training code, not broad language competence. Adding data does not
train weights or create a GGUF artifact. GGUF release requires a trained checkpoint, compatible
architecture conversion, tokenizer metadata, and a successful runtime smoke test with llama.cpp or LM Studio.
