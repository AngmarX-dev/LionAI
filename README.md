# LionAI — Clean Rebuild

This branch is the clean starting point for rebuilding LionAI from the repository dataset:

`C:\Users\ehsan\Downloads\raw_data_per_repository\lionai_training_dataset_clean.csv`

## Objective

Build a compact, CPU-friendly project-structure generation model that:
- accepts natural-language requests in Persian and English;
- supports projects across programming languages, frameworks, and application types;
- generates a project name and a valid JSON directory/file tree;
- exports to GGUF for llama.cpp and LM Studio;
- targets a final quantized model size of at most 300 MB.

## Rebuild principles

1. Start with dataset inspection and reproducible preprocessing.
2. Prevent repository and cross-year snapshot leakage between train, validation, and holdout.
3. Establish measurable baselines before model training.
4. Keep experiments small until data quality, tokenizer behavior, and JSON generation are validated.
5. Do not claim general capability from training loss or GGUF export alone.
6. Preserve the repository's `main` branch; all rebuild work belongs on this branch.

## Dataset schema

The source CSV contains:

- `project_id`
- `year`
- `project_name`
- `path`
- `kind` (`file` or `directory`)

The CSV describes repository trees; it does not contain natural-language user requests. Any instruction/response training examples derived from it must be constructed transparently and evaluated for quality.

## Hardware target

Development target: Windows 11, Intel Core i5-12450HX, 24 GB RAM, NVIDIA RTX 4050 Laptop GPU with 6 GB VRAM. CPU inference is the deployment priority.

## Status

Clean rebuild initialized. No model code, training data copies, checkpoints, or generated artifacts are committed yet.
