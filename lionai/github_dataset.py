"""Discover public GitHub repositories and turn their descriptions + trees into LionAI data.

Only repository metadata and Git tree paths are requested. File blobs are never downloaded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx

from .repository_importer import DEFAULT_OUTPUT, infer_languages, make_record

GITHUB_API = "https://api.github.com"
ALLOWED_LICENSES = {"MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause"}
LANGUAGES = (
    "Python", "JavaScript", "TypeScript", "Java", "Kotlin", "Rust", "Go",
    "C", "C++", "C#", "PHP", "Ruby", "Swift", "Dart", "Shell", "HTML",
)
SKIP_DIRS = {
    ".git", ".hg", ".svn", ".venv", "venv", "node_modules", "__pycache__",
    ".mypy_cache", ".pytest_cache", ".ruff_cache", ".next", ".nuxt",
    "dist", "build", "target", "vendor", ".idea", ".vscode", "coverage",
}
SKIP_NAMES = {
    ".env", ".env.local", ".env.production", "id_rsa", "id_ed25519",
    "credentials.json", "secrets.json",
}
SKIP_SUFFIXES = {".pem", ".key", ".p12", ".pfx", ".keystore"}


def _safe_tree_path(path: str) -> bool:
    parts = path.replace("\\\\", "/").split("/")
    if any(part.casefold() in SKIP_DIRS for part in parts):
        return False
    name = parts[-1]
    if name.casefold() in SKIP_NAMES:
        return False
    if name.casefold().startswith(".env.") or name.casefold().endswith((".secret", ".token")):
        return False
    return Path(name).suffix.casefold() not in SKIP_SUFFIXES


def _request_json(client: Any, url: str, *, params: dict | None = None,
                  headers: dict[str, str]) -> dict:
    response = client.get(url, params=params, headers=headers, timeout=45.0)
    if response.status_code == 403 and response.headers.get("X-RateLimit-Reset"):
        reset = int(response.headers["X-RateLimit-Reset"])
        delay = max(1, reset - int(time.time()) + 2)
        raise RateLimitWait(delay)
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict):
        raise ValueError(f"unexpected GitHub API response from {url}")
    return payload


class RateLimitWait(RuntimeError):
    def __init__(self, seconds: int):
        self.seconds = seconds
        super().__init__(f"GitHub API rate limit; retry in {seconds} seconds")


def _request_with_retry(client: Any, url: str, *, params: dict | None,
                        headers: dict[str, str], retries: int = 3) -> dict:
    for attempt in range(retries + 1):
        try:
            return _request_json(client, url, params=params, headers=headers)
        except RateLimitWait as exc:
            if attempt >= retries:
                raise
            time.sleep(exc.seconds)
    raise AssertionError("unreachable")


def _search_repositories(client: Any, headers: dict[str, str],
                         max_candidates: int) -> list[dict]:
    """Collect candidates per language, then interleave buckets to avoid Python-first bias."""
    buckets: list[list[dict]] = []
    pages_per_language = min(10, max(1, (max_candidates + len(LANGUAGES) * 100 - 1)
                                      // (len(LANGUAGES) * 100)))
    for language in LANGUAGES:
        language_items: list[dict] = []
        for page in range(1, pages_per_language + 1):
            payload = _request_with_retry(
                client, f"{GITHUB_API}/search/repositories",
                params={
                    "q": f"is:public archived:false fork:false stars:>=1 language:{language}",
                    "sort": "stars", "order": "desc", "per_page": 100, "page": page,
                },
                headers=headers,
            )
            items = payload.get("items", [])
            language_items.extend(
                item for item in items if isinstance(item.get("full_name"), str)
            )
            if len(items) < 100:
                break
        buckets.append(language_items)

    found: list[dict] = []
    seen: set[str] = set()
    for index in range(max((len(bucket) for bucket in buckets), default=0)):
        for bucket in buckets:
            if index >= len(bucket):
                continue
            item = bucket[index]
            full_name = item["full_name"]
            if full_name not in seen:
                seen.add(full_name)
                found.append(item)
                if len(found) >= max_candidates:
                    return found
    return found


def _repository_tree(client: Any, headers: dict[str, str],
                     repo: dict, max_entries: int) -> list[tuple[str, str]]:
    full_name = repo["full_name"]
    branch = repo.get("default_branch") or "main"
    encoded_branch = quote(branch, safe="")
    payload = _request_with_retry(
        client, f"{GITHUB_API}/repos/{full_name}/git/trees/{encoded_branch}",
        params={"recursive": "1"}, headers=headers,
    )
    if payload.get("truncated"):
        raise ValueError("GitHub returned a truncated repository tree")
    entries: list[tuple[str, str]] = []
    for item in payload.get("tree", []):
        path, kind = item.get("path"), item.get("type")
        if not isinstance(path, str) or kind not in {"blob", "tree"} or not _safe_tree_path(path):
            continue
        entries.append((path, "directory" if kind == "tree" else "file"))
        if len(entries) >= max_entries:
            break
    return entries


def _deduplicate_existing_records(output: Path) -> set[str]:
    """Remove repeated record IDs before appending newly collected repositories."""
    if not output.exists():
        return set()

    seen: set[str] = set()
    unique_lines: list[str] = []
    for line_number, line in enumerate(output.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in {output} at line {line_number}: {exc.msg}") from exc
        if not isinstance(record, dict):
            raise ValueError(f"Expected a JSON object in {output} at line {line_number}")
        record_id = record.get("id")
        if not isinstance(record_id, str) or not record_id.strip():
            raise ValueError(f"Missing record id in {output} at line {line_number}")
        if record_id in seen:
            continue
        seen.add(record_id)
        unique_lines.append(line)

    original_count = sum(1 for line in output.read_text(encoding="utf-8").splitlines() if line.strip())
    if len(unique_lines) != original_count:
        temporary = output.with_name(output.name + ".deduplicating")
        temporary.write_text("\\n".join(unique_lines) + ("\\n" if unique_lines else ""), encoding="utf-8")
        temporary.replace(output)
    return seen


def collect_github_dataset(
    limit: int = 1000,
    output: Path = DEFAULT_OUTPUT,
    token: str | None = None,
    max_candidates: int | None = None,
    max_entries: int = 500,
    client: Any | None = None,
) -> dict:
    """Collect up to limit licensed repositories with a non-empty GitHub About description."""
    if limit < 1 or max_entries < 1:
        raise ValueError("limit and max_entries must be positive")
    token = token or os.getenv("GITHUB_TOKEN") or os.getenv("GH_TOKEN")
    if not token:
        raise ValueError("Set GITHUB_TOKEN (or GH_TOKEN); authenticated API access is required.")
    owns_client = client is None
    if owns_client:
        client = httpx.Client()
    headers = {
        "Accept": "application/vnd.github+json",
        "Authorization": f"Bearer {token}",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    existing_ids = _deduplicate_existing_records(output)

    candidates = _search_repositories(client, headers, max_candidates or max(limit * 4, limit))
    accepted = skipped_no_about = skipped_license = skipped_tree = skipped_duplicate = 0
    reasons: dict[str, int] = {}
    try:
        with output.open("a", encoding="utf-8", newline="\n") as handle:
            for repo in candidates:
                if accepted >= limit:
                    break
                description = repo.get("description")
                if not isinstance(description, str) or not description.strip():
                    skipped_no_about += 1
                    continue
                license_info = repo.get("license") or {}
                license_id = license_info.get("spdx_id") if isinstance(license_info, dict) else None
                if license_id not in ALLOWED_LICENSES:
                    skipped_license += 1
                    continue
                full_name = repo.get("full_name", "")
                branch_name = repo.get("default_branch") or "main"
                source = f"{full_name}@{branch_name}"
                source_id = hashlib.sha256(source.encode("utf-8")).hexdigest()[:16]
                record_id = f"repo-{source_id}"
                if record_id in existing_ids:
                    skipped_duplicate += 1
                    continue
                try:
                    entries = _repository_tree(client, headers, repo, max_entries)
                    if not entries:
                        raise ValueError("empty eligible tree")
                    prompt = (
                        f"Create a project scaffold for: {description.strip()}. "
                        "Choose a descriptive project name and return JSON with project_name, "
                        "summary, and files containing relative paths and kinds (file or directory). "
                        "Include relevant directories and empty file placeholders only; do not "
                        "generate source code or file contents."
                    )
                    record = make_record(source, repo.get("name") or full_name.split("/")[-1],
                                         entries, prompt=prompt)
                except (httpx.HTTPError, ValueError, KeyError) as exc:
                    skipped_tree += 1
                    reason = type(exc).__name__
                    reasons[reason] = reasons.get(reason, 0) + 1
                    continue
                record.update({
                    "source_url": repo.get("html_url"),
                    "source_license": license_id,
                    "source_stars": repo.get("stargazers_count", 0),
                    "source_description": description.strip(),
                })
                handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                handle.flush()
                existing_ids.add(record_id)
                accepted += 1
    finally:
        if owns_client:
            client.close()

    return {
        "requested": limit,
        "accepted": accepted,
        "candidates_scanned": len(candidates),
        "skipped_no_about": skipped_no_about,
        "skipped_unapproved_or_missing_license": skipped_license,
        "skipped_tree_or_invalid": skipped_tree,
        "skipped_duplicate": skipped_duplicate,
        "error_types": reasons,
        "output": str(output),
        "source_file_contents_read": False,
        "licenses_allowed": sorted(ALLOWED_LICENSES),
        "note": "Search results are capped by GitHub's 1,000-result-per-query limit; more language queries are used for diversity.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Find up to 1,000 licensed GitHub repositories and import About + tree metadata."
    )
    parser.add_argument("--limit", type=int, default=1000, help="Number of accepted repositories (default: 1000)")
    parser.add_argument("--max-candidates", type=int, help="Maximum repositories to inspect; defaults to 4x --limit")
    parser.add_argument("--max-entries", type=int, default=500, help="Maximum paths stored per repository")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    report = collect_github_dataset(
        limit=args.limit, output=args.output, max_candidates=args.max_candidates,
        max_entries=args.max_entries,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("\nNext: python -m lionai.data_split, then retrain tokenizer/model and export F32 GGUF.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
