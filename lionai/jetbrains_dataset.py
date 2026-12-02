"""Import JetBrains Research templates using metadata and Git tree paths only."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import re
import sys
import subprocess
import tempfile
from pathlib import Path
from typing import Any

DATASET_ID = "JetBrains-Research/template-generation"
CONFIGS = ("py", "java", "kt", "android")
ALLOWED_LICENSES = {
    "MIT License", "Apache License 2.0",
    'BSD 3-Clause "New" or "Revised" License',
    'BSD 2-Clause "Simplified" License',
}
SKIP_COMPONENTS = {
    ".git", ".hg", ".svn", ".venv", "venv", "__pycache__", "node_modules",
    "vendor", "dist", "build", "target", ".gradle", ".idea", ".next",
    ".pytest_cache", ".mypy_cache", ".ruff_cache", "coverage", ".cache",
}
SECRET_FILE = re.compile(
    r"(^\.env$|(^|/)(id_rsa|id_ed25519|credentials?)(\.|$)|"
    r"(secret|credential|private[-_]?key).*(\.pem|\.key)?$)", re.IGNORECASE
)
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "lionai" / "data" / "scratch"


def safe_repo_name(value: str) -> str:
    name = re.sub(r"[^a-zA-Z0-9]+", "-", value).strip("-").lower()
    return name[:64] or "generated-project"


def safe_tree_path(value: str) -> bool:
    path = value.replace("\\", "/")
    parts = path.split("/")
    if not path or path.startswith("/") or any(part in {"", ".", ".."} for part in parts):
        return False
    if any(part.casefold() in SKIP_COMPONENTS for part in parts):
        return False
    filename = parts[-1].casefold()
    if filename.startswith(".env") and filename not in {".env.example", ".env.sample"}:
        return False
    if filename.endswith((".pem", ".key", ".p12", ".pfx", ".keystore", ".jks")):
        return False
    return not SECRET_FILE.search(path)


def extract_structure(tree: list[dict[str, Any]], max_files: int = 250) -> tuple[list[str], list[str]]:
    if max_files < 1:
        raise ValueError("max_files must be positive")
    files = sorted({
        item["path"] for item in tree
        if item.get("type") == "blob" and isinstance(item.get("path"), str)
        and safe_tree_path(item["path"])
    })[:max_files]
    directories = {
        item["path"] for item in tree
        if item.get("type") == "tree" and isinstance(item.get("path"), str)
        and safe_tree_path(item["path"])
    }
    for file_path in files:
        parent = Path(file_path).parent
        while str(parent) not in {"", "."}:
            value = parent.as_posix()
            if safe_tree_path(value):
                directories.add(value)
            parent = parent.parent
    return sorted(directories), files


def make_instruction(row: dict[str, Any], config: str, split: str,
                     directories: list[str], files: list[str]) -> dict[str, Any]:
    full_name = str(row.get("full_name") or "").strip()
    if "/" not in full_name:
        raise ValueError("dataset row has invalid full_name")
    name = str(row.get("name") or full_name.rsplit("/", 1)[-1]).strip()
    description = str(row.get("description") or row.get("gpt_description") or "").strip()
    if not description:
        raise ValueError(f"{full_name} has no description")
    license_name = str(row.get("license") or "").strip()
    if license_name not in ALLOWED_LICENSES:
        raise ValueError(f"{full_name} has non-allowlisted license {license_name!r}")
    topics = row.get("topics") or []
    if isinstance(topics, str):
        topics = [part.strip() for part in topics.split(",") if part.strip()]
    topics = [str(topic) for topic in topics if str(topic).strip()]
    language = {"py": "Python", "java": "Java", "kt": "Kotlin",
                "android": "Android (Kotlin/Java)"}[config]
    prompt = f"Create a {language} software project based on this description: {description}"
    if topics:
        prompt += " Project topics: " + ", ".join(topics[:12]) + "."
    prompt += (
        " Choose a clear project name. Return only JSON with project_name, summary, "
        "and files as objects containing path and kind (kind must be file or directory). "
        "Include realistic folders and empty file placeholders only; do not generate code "
        "or file contents."
    )
    structured_paths = sorted(
        [{"path": path, "kind": "directory"} for path in directories]
        + [{"path": path, "kind": "file"} for path in files],
        key=lambda item: item["path"].casefold(),
    )
    return {
        "id": f"jetbrains-{config}-{split}-{safe_repo_name(full_name)}",
        "task": "project_structure_generation",
        "language": "en",
        "domain": f"jetbrains-{config}",
        "source_group": full_name.casefold(),
        "input": prompt,
        "expected_output": {
            "project_name": safe_repo_name(name),
            "summary": description[:500],
            "files": structured_paths,
        },
        "metadata": {
            "source": DATASET_ID,
            "source_url": str(row.get("html_url") or f"https://github.com/{full_name}"),
            "source_repository": full_name,
            "source_license": license_name,
            "dataset_config": config,
            "dataset_split": split,
            "tree_source": "GitHub REST Git Trees API",
            "tree_paths_only": True,
            "source_code_downloaded": False,
            "tree_retrieval_fallback": "git clone --filter=blob:none --no-checkout",
        },
    }


def _get_json(client: Any, url: str) -> dict[str, Any]:
    import httpx
    last_error: Exception | None = None
    for attempt in range(3):
        try:
            response = client.get(url)
            if response.status_code == 403 and response.headers.get("X-RateLimit-Remaining") == "0":
                raise RuntimeError("GitHub API rate limit exhausted; set GITHUB_TOKEN")
            if response.status_code in {429, 500, 502, 503, 504} and attempt < 2:
                continue
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, dict):
                raise ValueError(f"GitHub API returned a non-object for {url}")
            return payload
        except (httpx.HTTPError, ValueError) as exc:
            last_error = exc
            if attempt == 2:
                break
    raise RuntimeError(f"GitHub API request failed: {url}: {last_error}") from last_error


def fetch_repository_tree(client: Any, full_name: str) -> list[dict[str, Any]]:
    """Fetch the default branch's recursive tree in one API call; never fetch blobs."""
    payload = _get_json(
        client, f"https://api.github.com/repos/{full_name}/git/trees/HEAD?recursive=1"
    )
    if payload.get("truncated"):
        raise ValueError(f"{full_name} Git tree is truncated")
    tree = payload.get("tree")
    if not isinstance(tree, list):
        raise ValueError(f"{full_name} GitHub tree response is malformed")
    return tree



def fetch_repository_tree_git(full_name: str, timeout: int = 90) -> list[dict[str, Any]]:
    """Read Git tree metadata through a blob-filtered shallow clone; never checkout blobs."""
    parts = full_name.split("/")
    if len(parts) != 2 or any(not re.fullmatch(r"[A-Za-z0-9_.-]+", part) for part in parts):
        raise ValueError(f"invalid GitHub repository name: {full_name!r}")
    with tempfile.TemporaryDirectory(prefix="lionai-tree-") as temp_dir:
        repo_dir = Path(temp_dir) / "repo"
        env = os.environ.copy()
        env["GIT_TERMINAL_PROMPT"] = "0"
        clone = subprocess.run(
            [
                "git", "clone", "--quiet", "--depth=1", "--filter=blob:none",
                "--no-checkout", "--", f"https://github.com/{full_name}.git", str(repo_dir),
            ],
            capture_output=True, text=True, timeout=timeout, env=env, check=False,
        )
        if clone.returncode:
            raise RuntimeError(
                f"filtered Git clone failed for {full_name}: {(clone.stderr or clone.stdout)[-500:]}"
            )
        listing = subprocess.run(
            ["git", "-C", str(repo_dir), "ls-tree", "-r", "-z", "--name-only", "HEAD"],
            capture_output=True, timeout=timeout, env=env, check=False,
        )
        if listing.returncode:
            raise RuntimeError(
                f"git ls-tree failed for {full_name}: {listing.stderr.decode('utf-8', 'replace')[-500:]}"
            )
        paths = [
            raw.decode("utf-8", "replace")
            for raw in listing.stdout.split(b"\0") if raw
        ]
        return [{"path": path, "type": "blob"} for path in paths]


def load_huggingface_split(config: str, split: str):
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("Install training extra: pip install -e '.[training]'") from exc
    return load_dataset(DATASET_ID, config, split=split)


def import_dataset(output_dir: Path = DEFAULT_OUTPUT, *, max_files: int = 250,
                   workers: int = 8, client: Any | None = None,
                   configs: tuple[str, ...] = CONFIGS) -> dict[str, Any]:
    import httpx
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "LionAI-dataset-importer",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    owns_client = client is None
    if owns_client:
        client = httpx.Client(headers=headers, timeout=30.0, follow_redirects=True)
    if workers < 1:
        raise ValueError("workers must be positive")
    training: list[dict[str, Any]] = []
    evaluation: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    jobs: list[tuple[dict[str, Any], str, str]] = []
    try:
        for config in configs:
            for split in ("train", "dev", "test"):
                jobs.extend((dict(row), config, split)
                            for row in load_huggingface_split(config, split))

        def process(job: tuple[dict[str, Any], str, str]):
            row, config, split = job
            full_name = str(row.get("full_name") or "")
            if str(row.get("license") or "").strip() not in ALLOWED_LICENSES:
                return split, None, {"repository": full_name, "reason": "license_not_allowlisted"}
            try:
                try:
                    tree = fetch_repository_tree(client, full_name)
                    tree_source = "GitHub REST Git Trees API"
                except RuntimeError as exc:
                    if "rate limit exhausted" not in str(exc).casefold():
                        raise
                    tree = fetch_repository_tree_git(full_name)
                    tree_source = "Git blob-filtered shallow clone"
                directories, paths = extract_structure(tree, max_files=max_files)
                if not paths:
                    raise ValueError("no eligible paths in repository tree")
                record = make_instruction(row, config, split, directories, paths)
                record["metadata"]["tree_source"] = tree_source
                return split, record, None
            except Exception as exc:
                return split, None, {"repository": full_name, "reason": str(exc)[:300]}

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for split, record, problem in pool.map(process, jobs):
                if record is not None:
                    (evaluation if split == "test" else training).append(record)
                if problem is not None:
                    skipped.append(problem)
    finally:
        if owns_client:
            client.close()
    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "instruction_batch_jetbrains.jsonl"
    eval_path = output_dir / "evaluation_jetbrains.jsonl"
    train_path.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in training),
        encoding="utf-8",
    )
    eval_path.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in evaluation),
        encoding="utf-8",
    )
    source_split_counts: dict[str, int] = {}
    config_counts: dict[str, int] = {}
    tree_source_counts: dict[str, int] = {}
    for item in training + evaluation:
        metadata = item["metadata"]
        split_name = str(metadata["dataset_split"])
        config_name = str(metadata["dataset_config"])
        tree_name = str(metadata["tree_source"])
        source_split_counts[split_name] = source_split_counts.get(split_name, 0) + 1
        config_counts[config_name] = config_counts.get(config_name, 0) + 1
        tree_source_counts[tree_name] = tree_source_counts.get(tree_name, 0) + 1
    report = {
        "dataset": DATASET_ID,
        "configs": list(configs),
        "license_allowlist": sorted(ALLOWED_LICENSES),
        "training_records": len(training),
        "evaluation_records": len(evaluation),
        "source_split_counts": dict(sorted(source_split_counts.items())),
        "records_by_config": dict(sorted(config_counts.items())),
        "tree_source_counts": dict(sorted(tree_source_counts.items())),
        "dev_split_policy": "merged with train candidates, then grouped by source repository for train/validation",
        "skipped_records": len(skipped),
        "source_code_downloaded": False,
        "training_file": train_path.name,
        "evaluation_file": eval_path.name,
        "skipped": skipped,
    }
    (output_dir / "jetbrains_import_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-files", type=int, default=250)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    report = import_dataset(args.output_dir, max_files=args.max_files, workers=args.workers)
    print(json.dumps({key: report[key] for key in (
        "training_records", "evaluation_records", "skipped_records",
        "source_code_downloaded")}, indent=2))
    if not report["training_records"]:
        print("No eligible training records were imported.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
