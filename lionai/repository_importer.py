"""Convert a local or public GitHub repository tree into LionAI instruction data.

Only paths and entry types are collected; source file contents are never opened.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Iterable
from urllib.parse import urlparse

import httpx

from lionai.schema import ProjectPlan

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "lionai" / "data" / "scratch" / "instruction_batch_repositories.jsonl"
MAX_ENTRIES = 500
SKIP_DIRS = {
    ".git", ".hg", ".svn", ".venv", "venv", "node_modules", "__pycache__",
    ".mypy_cache", ".pytest_cache", ".ruff_cache", ".next", ".nuxt", "dist",
    "build", "target", "vendor", ".idea", ".vscode", "coverage",
}
SKIP_NAMES = {
    ".env", ".env.local", ".env.production", "id_rsa", "id_ed25519",
    "credentials.json", "secrets.json",
}
SKIP_SUFFIXES = {".pem", ".key", ".p12", ".pfx", ".keystore"}
EXT_LANG = {
    ".py": "python", ".pyi": "python", ".js": "javascript", ".jsx": "javascript",
    ".ts": "typescript", ".tsx": "typescript", ".rs": "rust", ".go": "go",
    ".java": "java", ".kt": "kotlin", ".kts": "kotlin", ".c": "c", ".h": "c",
    ".cpp": "cpp", ".hpp": "cpp", ".cs": "csharp", ".php": "php", ".rb": "ruby",
    ".swift": "swift", ".dart": "dart", ".html": "html", ".css": "css",
    ".vue": "vue", ".sql": "sql",
}


def safe_project_name(value: str) -> str:
    name = re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip(".-_").lower()
    return (name or "repository-project")[:64]


def _allowed(path: str) -> bool:
    parts = path.replace("\\", "/").split("/")
    if any(part.casefold() in SKIP_DIRS for part in parts):
        return False
    name = parts[-1]
    if name.casefold() in SKIP_NAMES or Path(name).suffix.casefold() in SKIP_SUFFIXES:
        return False
    if name.casefold().startswith(".env.") or name.casefold().endswith((".secret", ".token")):
        return False
    return True


def collect_local_tree(repo: Path, limit: int = MAX_ENTRIES) -> list[tuple[str, str]]:
    root = repo.expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"repository directory does not exist: {repo}")
    entries: list[tuple[str, str]] = []

    def walk(directory: Path) -> None:
        for item in sorted(directory.iterdir(), key=lambda p: p.name.casefold()):
            relative = item.relative_to(root).as_posix()
            if not _allowed(relative) or item.is_symlink():
                continue
            if item.is_dir():
                entries.append((relative, "directory"))
                if len(entries) >= limit:
                    return
                walk(item)
            elif item.is_file():
                entries.append((relative, "file"))
            if len(entries) >= limit:
                return

    walk(root)
    return entries


def parse_github_url(value: str) -> tuple[str, str, str]:
    parsed = urlparse(value)
    if parsed.hostname not in {"github.com", "www.github.com"}:
        raise ValueError("only public github.com repository URLs are supported")
    parts = [part for part in parsed.path.strip("/").split("/") if part]
    if len(parts) < 2:
        raise ValueError("expected https://github.com/owner/repository")
    owner, repo = parts[0], parts[1].removesuffix(".git")
    ref = "main"
    if len(parts) >= 4 and parts[2] in {"tree", "blob"}:
        ref = "/".join(parts[3:])
    return owner, repo, ref


def collect_github_tree(url: str, limit: int = MAX_ENTRIES) -> tuple[str, list[tuple[str, str]]]:
    owner, repo, ref = parse_github_url(url)
    api = f"https://api.github.com/repos/{owner}/{repo}/git/trees/{ref}"
    response = httpx.get(api, params={"recursive": "1"}, timeout=30.0,
                         headers={"Accept": "application/vnd.github+json"})
    response.raise_for_status()
    payload = response.json()
    if payload.get("truncated"):
        raise ValueError("GitHub truncated this tree; clone the repository and import its local path")
    entries: list[tuple[str, str]] = []
    for item in payload.get("tree", []):
        path, kind = item.get("path"), item.get("type")
        if not isinstance(path, str) or kind not in {"blob", "tree"} or not _allowed(path):
            continue
        entries.append((path, "directory" if kind == "tree" else "file"))
        if len(entries) >= limit:
            break
    return f"{owner}/{repo}@{ref}", entries


def infer_languages(entries: Iterable[tuple[str, str]]) -> list[str]:
    counts: dict[str, int] = {}
    for path, kind in entries:
        language = EXT_LANG.get(Path(path).suffix.casefold()) if kind == "file" else None
        if language:
            counts[language] = counts.get(language, 0) + 1
    return [name for name, _ in sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))[:5]]


def make_record(source: str, project_name: str, entries: list[tuple[str, str]],
                prompt: str | None = None) -> dict:
    if not entries:
        raise ValueError("no eligible repository paths found")
    languages = infer_languages(entries)
    plan = ProjectPlan(
        project_name=safe_project_name(project_name),
        summary=f"Repository scaffold learned from the directory and file layout of {project_name}.",
        files=[{"path": path, "kind": kind} for path, kind in entries[:MAX_ENTRIES]],
    )
    task = prompt.strip() if prompt and prompt.strip() else (
        f"Create a {', '.join(languages) if languages else 'software'} project "
        f"with an architecture and repository layout similar to the supplied {project_name} example."
    )
    source_id = hashlib.sha256(source.encode("utf-8")).hexdigest()[:16]
    return {
        "id": f"repo-{source_id}",
        "domain": "repository-structure",
        "language": languages[0] if languages else "unspecified",
        "source_group": source.casefold(),
        "source_repository": source,
        "input": task,
        "expected_output": plan.model_dump(),
    }


def import_repository(source: str, output: Path = DEFAULT_OUTPUT,
                      prompt: str | None = None, append: bool = True) -> dict:
    parsed = urlparse(source)
    if parsed.scheme in {"http", "https"}:
        canonical, entries = collect_github_tree(source)
        name = canonical.split("@", 1)[0].split("/")[-1]
    else:
        root = Path(source).expanduser().resolve()
        canonical, name = str(root), root.name
        entries = collect_local_tree(root)
    record = make_record(canonical, name, entries, prompt)
    output.parent.mkdir(parents=True, exist_ok=True)
    existing: set[str] = set()
    if append and output.exists():
        for line in output.read_text(encoding="utf-8").splitlines():
            if line.strip():
                existing.add(json.loads(line)["id"])
    if record["id"] in existing:
        raise ValueError("repository already imported; remove its old record before re-importing")
    with output.open("a" if append else "w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
    return {
        "record_id": record["id"], "source": canonical,
        "project_name": record["expected_output"]["project_name"],
        "entries": len(record["expected_output"]["files"]),
        "languages": infer_languages(entries), "output": str(output),
        "source_contents_read": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Import a repository tree as LionAI supervised training data.")
    parser.add_argument("repository", help="Local repository path or public GitHub URL")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--prompt", help="Optional task description associated with this repository")
    parser.add_argument("--replace", action="store_true", help="Replace the output JSONL instead of appending")
    args = parser.parse_args()
    report = import_repository(args.repository, args.output, args.prompt, append=not args.replace)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("\nNext: rebuild the split, retrain tokenizer/model, and export a fresh GGUF.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
