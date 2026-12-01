"""Natural-language project planning with safe deterministic fallback."""
from __future__ import annotations
import json
import re
from .llm import LocalModel
from .schema import ProjectPlan
from .config import settings

SYSTEM = """You are LionAI Forge, an expert software architect.
Convert the user's request into a complete, practical repository scaffold for ANY software domain.
Return only JSON with keys: project_name, summary, files.
files is an array of objects: {path: relative/path, kind: file|directory}.
Include conventional project metadata, source layout, tests, docs and configuration appropriate
to the requested technologies. Do not include file contents. Do not use absolute paths, '..',
shell commands, secrets, or generated binaries. Keep the structure coherent and avoid needless
files. The project_name must be a short, descriptive, newly coined filesystem-safe name."""

def fallback_plan(prompt: str) -> ProjectPlan:
    text = prompt.lower()
    name_words = re.findall(r"[a-zA-Z0-9]+", prompt)[:3]
    name = "-".join(name_words).lower() or "new-project"
    if any(x in text for x in ("flask", "fastapi", "django", "python")):
        files = ["src/__init__.py", "src/main.py", "tests/__init__.py", "tests/test_main.py",
                 "pyproject.toml", "requirements.txt", "README.md", ".env.example", ".gitignore"]
    elif any(x in text for x in ("react", "vite", "frontend", "javascript", "typescript", "node")):
        files = ["src/main.tsx", "src/App.tsx", "src/styles.css", "public/.gitkeep",
                 "tests/app.test.tsx", "package.json", "tsconfig.json", "vite.config.ts",
                 "README.md", ".gitignore"]
    elif any(x in text for x in ("rust", "cargo")):
        files = ["src/main.rs", "tests/integration.rs", "Cargo.toml", "README.md", ".gitignore"]
    else:
        files = ["src/main.py", "tests/test_main.py", "docs/architecture.md",
                 "pyproject.toml", "README.md", ".gitignore"]
    return ProjectPlan(project_name=name, summary="Fallback scaffold; connect a local GGUF model for full planning.",
                       files=[{"path": p} for p in files])

class ProjectPlanner:
    def __init__(self, model: LocalModel | None = None) -> None:
        self.model = model or LocalModel()

    def plan(self, prompt: str) -> ProjectPlan:
        if not prompt.strip():
            raise ValueError("Describe the project first.")
        try:
            raw = self.model.complete_json(SYSTEM, prompt)
            return ProjectPlan.model_validate(raw).normalized(settings.max_files)
        except Exception:
            return fallback_plan(prompt).normalized(settings.max_files)
