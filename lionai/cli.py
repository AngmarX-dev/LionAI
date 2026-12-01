"""LionAI command line interface."""
from __future__ import annotations
import argparse
from pathlib import Path
from .config import settings
from .planner import ProjectPlanner
from .scaffold import create_project

def main() -> int:
    parser = argparse.ArgumentParser(
        prog="lionai",
        description="Generate safe, technology-aware project structures using a local GGUF model.",
    )
    parser.add_argument("prompt", nargs="?", help="Natural-language description of the project")
    parser.add_argument("--output", type=Path, default=Path("generated"))
    parser.add_argument("--overwrite", action="store_true",
        help="Merge into an existing project directory without replacing existing file contents")
    parser.add_argument("--dry-run", action="store_true",
        help="Print the proposed project tree without creating or changing files")
    parser.add_argument("--check", action="store_true",
        help="List models exposed by the local server")
    args = parser.parse_args()

    if args.check:
        from .llm import LocalModel, LocalModelError
        try:
            models = LocalModel().list_models()
            if not models:
                print("Server is reachable, but it reports no available models.")
                return 1
            print(f"Local model server is ready ({settings.base_url}).")
            for model_id in models:
                print(f"  - {model_id}")
            if settings.model != "local-model" and settings.model not in models:
                print(f"Warning: configured model {settings.model!r} is not listed; verify its ID.")
            print(f"Client settings: threads={settings.threads}, "
                  f"context={settings.context_size} (configured on server), "
                  f"max_tokens={settings.max_tokens}")
            return 0
        except LocalModelError as exc:
            print(f"Model server unavailable: {exc}")
            return 1

    if not args.prompt:
        parser.error("provide a project description or use --check")
    planner = ProjectPlanner()
    plan = planner.plan(args.prompt)
    print(f"Project: {plan.project_name}\n{plan.summary}")
    if planner.used_fallback:
        print(f"Warning: local model unavailable or returned an invalid plan; using offline profile ({planner.fallback_reason}).")
    if args.dry_run:
        print("Preview only; no files were created.")
    else:
        root = create_project(plan, args.output, args.overwrite)
        print(f"Created: {root}")
    for item in plan.files:
        print(f"  {'[DIR] ' if item.kind == 'directory' else '[FILE]'}{item.path}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
