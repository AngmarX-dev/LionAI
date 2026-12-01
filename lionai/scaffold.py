"""Preflighted filesystem writer; creates empty files and never executes project code."""
from __future__ import annotations

from pathlib import Path

from .schema import ProjectPlan


class ScaffoldError(RuntimeError):
    pass


def create_project(plan: ProjectPlan, output: Path, overwrite: bool = False) -> Path:
    output = output.expanduser().resolve()
    root = (output / plan.project_name).resolve()
    if root == output or output not in root.parents:
        raise ScaffoldError("Invalid project destination.")
    if root.exists() and not root.is_dir():
        raise ScaffoldError(f"Project target is not a directory: {root}")
    if root.exists() and not overwrite:
        raise ScaffoldError(f"Target already exists: {root}. Use --overwrite to merge without replacing files.")

    targets: list[tuple[Path, str]] = []
    for entry in plan.files:
        target = (root / entry.path).resolve()
        if root not in target.parents:
            raise ScaffoldError(f"Path escapes project root: {entry.path}")
        if target.exists():
            if entry.kind == "directory" and not target.is_dir():
                raise ScaffoldError(f"Expected a directory but found a file: {entry.path}")
            if entry.kind == "file" and not target.is_file():
                raise ScaffoldError(f"Expected a file but found a directory: {entry.path}")
        parent = target.parent
        while parent != root and root in parent.parents:
            if parent.exists() and not parent.is_dir():
                raise ScaffoldError(f"Parent path is not a directory: {parent.relative_to(root)}")
            parent = parent.parent
        targets.append((target, entry.kind))

    root.mkdir(parents=True, exist_ok=True)
    for target, kind in targets:
        if kind == "directory":
            target.mkdir(parents=True, exist_ok=True)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.touch(exist_ok=True)
    return root
