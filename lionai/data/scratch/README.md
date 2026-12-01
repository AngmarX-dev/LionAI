# LionAI Scratch Dataset — Batch 001

This batch is original synthetic training material authored for the LionAI from-scratch experiment.

## Files
- `instruction_batch_001.jsonl`: 16 supervised instruction/target records for project-structure planning.
- `pretraining_batch_001.jsonl`: 16 short domain texts for tokenizer and language-model corpus experiments.

## Record formats
Instruction records contain an identifier, task, language, domain, natural-language input, structured expected output, and provenance/safety metadata. Expected outputs describe directories and files only; generated files must not be executed.

Pretraining records contain an identifier, domain, a coherent text segment, and provenance metadata.

## Important limitations
- These are synthetic examples, not human-reviewed facts or a large-scale natural-language corpus.
- This is dataset construction only. No model weights have been trained by adding these files.
- Do not use evaluation fixtures as training data.
- Before training, validate JSONL, deduplicate, split by project/domain (not random near-duplicates), and review path conventions.
- The corpus is too small to train a useful language model from random initialization. It is an initial seed batch and must be expanded substantially.

## Provenance
All records in this batch were newly authored for LionAI. No ChatGPT internal training data, model weights, private datasets, or extracted proprietary content are included.
