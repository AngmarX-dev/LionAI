"""Natural-language project planning with technology-aware offline fallback."""
from __future__ import annotations

import re

from .config import settings
from .catalog import format_examples, retrieve_examples
from .llm import LocalModel
from .profiles import detect_profile
from .schema import ProjectPlan


SYSTEM = """You are LionAI Forge, a senior software architect and repository designer.
Design a coherent, professional repository scaffold for the user's requested software.
You are technology-agnostic: support backend, frontend, desktop, mobile, embedded, games,
data/ML, infrastructure, libraries, APIs, and mixed-language monorepos.

Return exactly one JSON object with keys project_name, summary, files.
project_name: short distinctive name you invent, filesystem-safe ASCII.
summary: one concise sentence.
files: array of objects with path and kind; kind must be "file" or "directory".
Requirements:
- Infer the actual domain, languages, frameworks, deployment target and project scale from the brief.
- Use conventional, maintainable architecture for those exact technologies; do not force Python or Flask.
- Include sensible source modules, tests, docs, dependency/build manifests, configuration and CI where appropriate.
- For substantial applications, organize by responsibility (for example routes/controllers, services,
  repositories/data access, models/schemas, UI/components, infrastructure); avoid empty boilerplate layers
  when they do not fit the requested project.
- For monorepos, separate independently buildable apps/packages and shared code.
- Include explicit directory entries for important empty directories and files for key manifests.
- Keep the tree practical and complete, not an enormous generic checklist. Respect the requested scope.
- Do not provide file contents, shell commands, absolute paths, parent traversal, secrets or binaries.
- Paths must be relative, portable to Windows, and unique case-insensitively.
- No path may be both a file and directory; no file may be an ancestor of another path.
Maximum requested file count: {max_files}.
Technology profile hint: {profile}. Treat it as a hint only; the user's explicit requirements take priority.
Return JSON only, with no Markdown fences or commentary."""


def _fallback_name(prompt: str, profile_key: str) -> str:
    words = re.findall(r"[a-zA-Z0-9]+", prompt)[:2]
    suffix = "-".join(words).lower()
    return f"{suffix}-{profile_key}" if suffix else f"lionai-{profile_key}-starter"


def fallback_plan(prompt: str) -> ProjectPlan:
    profile = detect_profile(prompt)
    return ProjectPlan(
        project_name=_fallback_name(prompt, profile.key),
        summary=f"Offline starter structure for a {profile.label}; connect a local GGUF model for detailed planning.",
        files=[{"path": path, "kind": "file"} for path in profile.files],
    )


class ProjectPlanner:
    def __init__(self, model: LocalModel | None = None) -> None:
        self.model = model or LocalModel()
        self.used_fallback = False
        self.fallback_reason: str | None = None

    def plan(self, prompt: str) -> ProjectPlan:
        prompt = prompt.strip()
        if not prompt:
            raise ValueError("Describe the project first.")
        profile = detect_profile(prompt)
        system = SYSTEM.format(max_files=settings.max_files, profile=profile.label)
        examples = retrieve_examples(prompt, limit=2)
        if examples:
            system += "\n\nRelevant repository examples (patterns only; adapt to the user's request):\n" + format_examples(examples)
        try:
            raw = self.model.complete_json(system, prompt)
            return ProjectPlan.model_validate(raw).normalized(settings.max_files)
        except Exception as exc:
            # Offline fallback keeps the CLI usable when no local model is running.
            self.used_fallback = True
            self.fallback_reason = str(exc).splitlines()[0][:180] or exc.__class__.__name__
            return fallback_plan(prompt).normalized(settings.max_files)
