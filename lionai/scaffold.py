"""Filesystem writer. Creates empty files and directories; never executes project code."""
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
    if root.exists() and not overwrite:
        raise ScaffoldError(f"Target already exists: {root}. Use --overwrite to merge/create.")
    root.mkdir(parents=True, exist_ok=True)
    for entry in plan.files:
        target = (root / entry.path).resolve()
        if root not in target.parents and target != root:
            raise ScaffoldError(f"Path escapes project root: {entry.path}")
        if entry.kind == "directory":
            target.mkdir(parents=True, exist_ok=True)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.touch(exist_ok=True)
    return root
