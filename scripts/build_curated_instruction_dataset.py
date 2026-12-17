from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lionai.data.curated_instruction_dataset import build_curated_dataset
from lionai.data.instruction_validation import validate_instruction_corpus


def main() -> int:
    parser = argparse.ArgumentParser(description="Build curated bilingual requirements-to-tree data.")
    parser.add_argument("--seeds", default="datasets/requirements_seed/curated_project_seeds.jsonl")
    parser.add_argument("--output-dir", default="artifacts/datasets/curated-requirements")
    args = parser.parse_args()
    report = build_curated_dataset(args.seeds, args.output_dir)
    validation = validate_instruction_corpus(args.output_dir)
    validation_path = Path(args.output_dir) / "instruction-validation.json"
    validation_path.write_text(json.dumps(validation, ensure_ascii=False, indent=2) + "\n",
                               encoding="utf-8")
    print(json.dumps({
        "seed_projects": report["seed_projects"],
        "examples_per_split": report["examples_per_split"],
        "project_counts_by_category": report["project_counts_by_category"],
        "project_counts_by_primary_language": report["project_counts_by_primary_language"],
        "project_counts_by_technology": report["project_counts_by_technology"],
        "unique_tree_fingerprints": report["unique_tree_fingerprints"],
        "duplicate_tree_groups": report["duplicate_tree_groups"],
        "validation_valid": validation["valid"],
        "leakage_free": validation["leakage_free"],
        "training_gate": report["training_gate"],
    }, ensure_ascii=False, indent=2))
    return 0 if validation["valid"] and validation["leakage_free"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
