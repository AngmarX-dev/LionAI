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
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Merge into an existing project directory without replacing existing file contents",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the proposed project tree without creating or changing files",
    )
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
