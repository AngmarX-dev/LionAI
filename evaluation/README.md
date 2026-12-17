# Independent requirements benchmark

This directory contains evaluation-only prompts for LionAI's project-tree generation task.

## Current benchmark

- 8 independent project archetypes.
- 16 cases: one Persian and one English prompt per archetype.
- Each language pair shares required path-anchor groups.
- Technologies are deliberately outside the curated seed technology labels.
- Prompts are not copied from the curated training seed prompts.
- The benchmark is not included in the training dataset mixer or tokenizer fitting inputs.

Archetypes cover Haskell/Servant observability, Zig media indexing, Julia numerical simulation, Swift/AppKit utilities, PowerShell administration modules, Solidity/Foundry contracts, Perl/Mojolicious webhooks, and C++/JUCE audio plugins.

## Validation

Run:

```bash
python scripts/validate_requirements_benchmark.py
```

The validator checks unique case IDs, unique prompts, Persian/English pairs, matching anchors within each pair, exact prompt non-overlap with curated seeds, and technology-label novelty.

## Scoring

Generate one JSONL prediction record per case:

```json
{"case_id":"fa_zig_asset_indexer","output":"{\"project_name\":\"AssetForge\",\"summary\":\"...\",\"files\":[{\"path\":\"src/main.zig\",\"kind\":\"file\"}]}"}
```

Then use the existing evaluator:

```bash
python -c "from lionai.data.benchmark_evaluation import evaluate_predictions; import json; print(json.dumps(evaluate_predictions('evaluation/requirements_benchmark.jsonl', 'predictions.jsonl'), indent=2))"
```

The evaluator measures JSON validity, schema validity, safe paths, duplicate paths, and required path-group coverage. These are structural metrics, not a complete judgment of architectural quality; human review is still required.

Do not use these evaluation prompts or expected anchors for model training, tokenizer fitting, or hyperparameter selection.
