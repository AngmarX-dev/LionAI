"""Infer repository technology and architecture signals from paths only.

These are structural heuristics, not dependency-level proof: the source corpus
contains paths and entry kinds, but no file contents or package manifests.
"""
from __future__ import annotations

import fnmatch
import gzip
import json
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Any, Iterable

SPLITS = ("train", "validation", "holdout")
LANGUAGE_EXTENSIONS = {
    ".py": "Python", ".pyi": "Python", ".js": "JavaScript",
    ".jsx": "JavaScript", ".mjs": "JavaScript", ".cjs": "JavaScript",
    ".ts": "TypeScript", ".tsx": "TypeScript", ".java": "Java",
    ".kt": "Kotlin", ".kts": "Kotlin", ".cs": "C#",
    ".cpp": "C++", ".cc": "C++", ".cxx": "C++", ".hpp": "C++",
    ".h": "C/C++", ".c": "C", ".go": "Go", ".rs": "Rust",
    ".php": "PHP", ".rb": "Ruby", ".swift": "Swift",
    ".m": "Objective-C", ".mm": "Objective-C++",
    ".dart": "Dart", ".lua": "Lua", ".r": "R",
    ".scala": "Scala", ".sc": "Scala", ".ex": "Elixir",
    ".exs": "Elixir", ".erl": "Erlang", ".hs": "Haskell",
    ".lhs": "Haskell", ".pl": "Perl", ".sh": "Shell",
    ".bash": "Shell", ".ps1": "PowerShell", ".html": "HTML",
    ".htm": "HTML", ".css": "CSS", ".scss": "CSS",
    ".sass": "CSS", ".less": "CSS", ".sql": "SQL",
    ".vue": "Vue", ".svelte": "Svelte", ".xml": "XML",
    ".yaml": "YAML", ".yml": "YAML", ".toml": "TOML",
    ".json": "JSON", ".md": "Markdown",
}
FRAMEWORK_MARKERS = {
    "Django": {"manage.py"},
    "Next.js": {"next.config.js", "next.config.mjs", "next.config.ts"},
    "Angular": {"angular.json"},
    "Vue CLI": {"vue.config.js", "vue.config.ts"},
    "Svelte": {"svelte.config.js", "svelte.config.ts"},
    "Flutter": {"pubspec.yaml"},
    "Android": {"AndroidManifest.xml"},
    "Unity": {"*.unity", "*.asset"},
    "Unreal Engine": {"*.uproject"},
}
TOOLCHAIN_MARKERS = {
    "Rust/Cargo": {"Cargo.toml"},
    "Go modules": {"go.mod"},
    ".NET project": {"*.csproj", "*.sln"},
    "Java Maven/Gradle": {"pom.xml", "build.gradle", "build.gradle.kts"},
    "PHP Composer": {"composer.json"},
    "Ruby Bundler": {"Gemfile"},
    "CMake": {"CMakeLists.txt"},
}
ARCHITECTURE_DIRS = {
    "src", "app", "api", "routes", "controllers", "services",
    "repositories", "models", "views", "templates", "static",
    "tests", "test", "docs", "config", "configs", "scripts",
    "migrations", "cmd", "internal", "pkg", "public", "client",
    "server", "components", "pages", "lib", "include",
}


def _matches(name: str, patterns: set[str]) -> bool:
    return any(fnmatch.fnmatch(name.casefold(), pattern.casefold()) for pattern in patterns)


def classify_repository(entries: Iterable[dict[str, str]]) -> dict[str, list[str]]:
    """Return unique, sorted signals for one repository snapshot."""
    languages: set[str] = set()
    frameworks: set[str] = set()
    toolchains: set[str] = set()
    architecture: set[str] = set()
    categories: set[str] = set()
    basenames: set[str] = set()
    root_dirs: set[str] = set()

    for entry in entries:
        path = PurePosixPath(entry["path"])
        name = path.name.casefold()
        if entry.get("kind") == "directory":
            if len(path.parts) == 1:
                root_dirs.add(name)
            if len(path.parts) > 1:
                architecture.add(path.parts[0].casefold())
            continue

        basenames.add(name)
        language = LANGUAGE_EXTENSIONS.get(path.suffix.casefold())
        if language:
            languages.add(language)
        if len(path.parts) > 1:
            architecture.add(path.parts[0].casefold())

    for label, markers in FRAMEWORK_MARKERS.items():
        if any(_matches(name, markers) for name in basenames):
            frameworks.add(label)
    for label, markers in TOOLCHAIN_MARKERS.items():
        if any(_matches(name, markers) for name in basenames):
            toolchains.add(label)

    # app.py/wsgi.py alone are weak Flask-like clues, not a verified framework.
    if {"app.py", "wsgi.py"} & basenames:
        frameworks.add("Flask-like (weak path clue)")

    if "manage.py" in basenames:
        categories.add("web_backend")
    if "package.json" in basenames or any(
        name.startswith(("next.config.", "vite.config.")) for name in basenames
    ):
        categories.add("web_application")
    if "androidmanifest.xml" in basenames or "pubspec.yaml" in basenames:
        categories.add("mobile_application")
    if any(_matches(name, {"*.uproject", "*.unity"}) for name in basenames):
        categories.add("game")
    if any(_matches(name, {"*.sln", "*.csproj", "*.xcodeproj"}) for name in basenames):
        categories.add("desktop_or_native")
    if {"cargo.toml", "go.mod", "cmakelists.txt"} & basenames:
        categories.add("systems_or_cli")
    if not categories and ({"app", "routes", "templates"} & architecture):
        categories.add("web_or_service_project")
    if not categories and ({"src", "tests"} & architecture):
        categories.add("software_project")

    architecture.update(root_dirs & ARCHITECTURE_DIRS)
    return {
        "languages": sorted(languages),
        "frameworks": sorted(frameworks),
        "toolchains": sorted(toolchains),
        "categories": sorted(categories),
        "architecture_patterns": sorted(architecture & ARCHITECTURE_DIRS),
    }


def analyze_repository_corpus(corpus_dir: str | Path) -> dict[str, Any]:
    """Aggregate project-level signals from train/validation/holdout JSONL.GZ."""
    root = Path(corpus_dir)
    language_projects = Counter()
    framework_projects = Counter()
    toolchain_projects = Counter()
    category_projects = Counter()
    architecture_projects = Counter()
    extension_files = Counter()
    split_counts: dict[str, dict[str, int]] = {}

    for split in SPLITS:
        path = root / f"{split}.jsonl.gz"
        if not path.is_file():
            raise FileNotFoundError(f"Missing corpus split: {path}")
        records = 0
        entries_total = 0
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                try:
                    record = json.loads(line)
                    entries = record["entries"]
                    if not isinstance(entries, list):
                        raise TypeError("entries must be a list")
                    signals = classify_repository(entries)
                except (json.JSONDecodeError, KeyError, TypeError) as exc:
                    raise ValueError(f"Invalid record in {path} at line {line_number}: {exc}") from exc

                records += 1
                entries_total += len(entries)
                for key, counter in (
                    ("languages", language_projects),
                    ("frameworks", framework_projects),
                    ("toolchains", toolchain_projects),
                    ("categories", category_projects),
                    ("architecture_patterns", architecture_projects),
                ):
                    for label in signals[key]:
                        counter[label] += 1
                for entry in entries:
                    if entry.get("kind") != "file":
                        continue
                    suffix = PurePosixPath(entry["path"]).suffix.casefold()
                    extension_files[suffix or "[no extension]"] += 1

        split_counts[split] = {"projects": records, "entries": entries_total}

    return {
        "source_dir": str(root.resolve()),
        "method": "path_and_entry_kind_heuristics_only",
        "important_limitations": [
            "No file contents or dependency declarations are available.",
            "Framework, toolchain, and category labels are candidate signals, not verified facts.",
            "A project can have multiple languages, frameworks, toolchains, and categories.",
            "Extension counts count file entries; project counts count each signal once per snapshot.",
            "Flask-like is a weak clue based on app.py or wsgi.py and must not be treated as confirmation.",
        ],
        "splits": split_counts,
        "language_projects": dict(language_projects.most_common()),
        "framework_candidate_projects": dict(framework_projects.most_common()),
        "toolchain_candidate_projects": dict(toolchain_projects.most_common()),
        "category_candidate_projects": dict(category_projects.most_common()),
        "architecture_pattern_projects": dict(architecture_projects.most_common()),
        "file_extensions": dict(extension_files.most_common(100)),
    }
