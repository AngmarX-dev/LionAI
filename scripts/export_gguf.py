"""Convert a LionAI scratch checkpoint into a Llama-architecture GGUF file."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from lionai.gguf_export import export_checkpoint


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/gguf/lionai-scratch-f32.gguf"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    print(json.dumps(export_checkpoint(args.checkpoint, args.tokenizer, args.output), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
