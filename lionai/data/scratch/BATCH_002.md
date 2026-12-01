# LionAI Scratch Dataset — Batch 002

Original synthetic records authored for the from-scratch LionAI experiment.

## Contents
- `instruction_batch_002.jsonl`: 48 supervised project-structure examples.
- `pretraining_batch_002.jsonl`: 79 domain text segments for tokenizer and language-model corpus experiments.

## Coverage
The instruction set expands framework and platform coverage across Django, Next.js, Vue, Svelte, Express, NestJS, Spring Boot, Quarkus, Laravel, Symfony, Rails, Elixir, ASP.NET Core, Flutter, React Native, SwiftUI, Unity, Godot, Unreal, data engineering, PyTorch, LLM research, computer vision, ROS 2, Kubernetes, Terraform, Linux, Windows, Tauri, Electron, GraphQL, WordPress, Hugo, Astro, C, Zig, Haskell, Scala, R, notebooks, microservices, monorepos, CLI tools, security review, documentation, and database tooling.

Prompts include Persian and English. Outputs describe project names, summaries, directories, and file paths only.

## Data quality and safety
- All examples are synthetic and authored for LionAI; they are not extracted from ChatGPT's internal training corpus or model weights.
- No generated file contents are executable code.
- The security example describes read-only auditing and the scaffold safety boundary.
- These records must be JSONL-validated, path-validated, deduplicated, and reviewed before training.
- Keep evaluation records separate. Do not copy evaluation fixtures into training or retrieval data.
- This is a seed dataset, not enough to train a broadly capable language model from random initialization.
