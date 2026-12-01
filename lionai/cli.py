"""LionAI command line interface."""
from __future__ import annotations
import argparse
from pathlib import Path
from .planner import ProjectPlanner
from .scaffold import create_project
from .config import settings

def main() -> int:
    parser = argparse.ArgumentParser(prog="lionai", description="Generate safe project directory structures using a local GGUF model.")
    parser.add_argument("prompt", nargs="?", help="Natural-language description of the project")
    parser.add_argument("--output", type=Path, default=Path("generated"))
    parser.add_argument("--overwrite", action="store_true", help="Allow creating files inside an existing project directory")
    parser.add_argument("--check", action="store_true", help="Check local model server connectivity")
    args = parser.parse_args()
    if args.check:
        from .llm import LocalModel
        import httpx
        try:
            response = httpx.get(f"{settings.base_url}/models", timeout=5)
            response.raise_for_status()
            print("Local model server is reachable.")
            return 0
        except httpx.HTTPError as exc:
            print(f"Model server unavailable: {exc}")
            return 1
    if not args.prompt:
        parser.error("provide a project description or use --check")
    plan = ProjectPlanner().plan(args.prompt)
    root = create_project(plan, args.output, args.overwrite)
    print(f"Project: {plan.project_name}\n{plan.summary}\nCreated: {root}")
    for item in plan.files:
        print(f"  {'[DIR] ' if item.kind == 'directory' else '[FILE]'}{item.path}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
