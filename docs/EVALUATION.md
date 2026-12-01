# LionAI evaluation protocol

The held-out prompts in `lionai/data/evaluation.jsonl` are separate from the few-shot catalog. They measure profile detection and whether generated plans include a small set of essential paths for each task family.

Run against a loaded local GGUF model:

```powershell
python scripts/evaluate_model.py
python scripts/evaluate_model.py --output reports/evaluation.json --fail-on-fallback
```

The report includes technology-profile detection accuracy, mean required-path recall, schema validity (plans reaching this stage have passed Pydantic validation), file count, and fallback usage. A fallback is explicitly counted and must not be mistaken for model output.

This is a compact regression set, not a statistically representative benchmark. Required-path recall rewards essential structure but does not judge architecture elegance, naming quality, or semantic completeness. Expand the held-out set before using it to claim general model quality.
