# LionAI independent requirements benchmark

This file is a held-out evaluation set. It must never be merged into the training
corpus. It tests whether a model can translate concrete Persian and English
feature requirements into a coherent project tree, rather than merely copying
repository-shaped paths from weak labels.

## Format

Each JSONL record contains:
- `id`: stable case identifier
- `language`: prompt language
- `category` and `technology`: expected task domain
- `prompt`: realistic feature-level request
- `required_path_groups`: each group lists acceptable path anchors; a passing
  output should contain at least one path from every group

## Current coverage

32 cases across web backends, web applications, mobile applications, games,
CLI/system tools, desktop software, data pipelines, robotics, browser/editor
extensions, documentation tooling, and DevOps. Persian and English are evenly
represented (16 cases each). The cases are separate from the curated training
seeds and are reserved for evaluation only.

## Evaluation policy

Evaluate the exact raw model output without manually repairing it. Measure:
1. JSON parse and exact output schema validity
2. safe relative paths and duplicate-path rate
3. required path-group coverage
4. technology-specific anchor coverage
5. project-name non-emptiness and summary non-emptiness
6. output token count and CPU generation latency

This benchmark is intentionally small and should be expanded before making
strong generalization claims. It is not a training set and does not prove
support for every framework or programming language.
