from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

PROFILE_RULES = {
    "frontend": {
        "paths": {"components", "pages", "public", "styles", "assets"},
        "files": {"index.html", "vite.config.js", "vite.config.ts", "next.config.js", "next.config.ts", "nuxt.config.js", "angular.json"},
        "extensions": {".jsx", ".tsx", ".vue", ".svelte", ".css", ".scss"},
    },
    "backend": {
        "paths": {"controllers", "routes", "middleware", "services", "repositories"},
        "files": {"manage.py", "wsgi.py", "asgi.py", "server.js", "server.ts"},
        "extensions": set(),
    },
    "api": {
        "paths": {"api", "graphql", "proto"},
        "files": {"openapi.yaml", "openapi.yml", "swagger.yaml", "swagger.yml"},
        "extensions": {".proto"},
    },
    "database": {
        "paths": {"migrations", "alembic", "prisma", "schemas"},
        "files": {"schema.prisma"},
        "extensions": {".sql"},
    },
    "authentication": {
        "paths": {"auth", "authentication", "security", "permissions"},
        "files": {"auth.py", "auth.js", "auth.ts", "security.py"},
        "extensions": set(),
    },
    "testing": {
        "paths": {"test", "tests", "__tests__", "spec"},
        "files": {"pytest.ini", "tox.ini", "jest.config.js", "vitest.config.ts"},
        "extensions": set(),
    },
    "mobile": {
        "paths": {"android", "ios"},
        "files": {"pubspec.yaml", "app.json", "capacitor.config.ts"},
        "extensions": {".dart"},
    },
    "data_science": {
        "paths": {"notebooks", "datasets", "data"},
        "files": set(),
        "extensions": {".ipynb"},
    },
    "infrastructure": {
        "paths": {"terraform", "k8s", "kubernetes", "helm", ".github"},
        "files": {"dockerfile", "containerfile", "docker-compose.yml", "docker-compose.yaml", "makefile"},
        "extensions": {".tf"},
    },
    "documentation": {
        "paths": {"docs", "documentation"},
        "files": {"mkdocs.yml", "mkdocs.yaml", "readthedocs.yml", "readthedocs.yaml"},
        "extensions": set(),
    },
    "cli": {
        "paths": {"cli", "cmd", "commands"},
        "files": {"cli.py", "cli.js", "cli.ts"},
        "extensions": set(),
    },
    "monorepo": {
        "paths": {"packages", "apps", "services"},
        "files": {"pnpm-workspace.yaml", "lerna.json", "nx.json", "turbo.json"},
        "extensions": set(),
    },
}

def profile_tree(row: dict) -> dict:
    paths = [str(p).replace("\\", "/") for p in row.get("paths", [])]
    components = set()
    filenames = set()
    extensions = set()
    for path in paths:
        parts = path.split("/")
        components.update(part.lower() for part in parts[:-1])
        name = parts[-1].lower()
        filenames.add(name)
        suffix = Path(name).suffix.lower()
        if suffix:
            extensions.add(suffix)

    features = {}
    evidence = {}
    for feature, rules in PROFILE_RULES.items():
        hits = []
        hits.extend(f"path:{name}" for name in sorted(components & rules["paths"]))
        hits.extend(f"file:{name}" for name in sorted(filenames & rules["files"]))
        hits.extend(f"extension:{ext}" for ext in sorted(extensions & rules["extensions"]))
        if hits:
            features[feature] = min(1.0, len(hits) / 4.0)
            evidence[feature] = hits[:20]

    language_signals = row.get("language_signals", {})
    languages = sorted(
        name for name, count in language_signals.items()
        if isinstance(count, int) and count > 0
    )
    return {
        "profile_version": 1,
        "repository_id": row["repository_id"],
        "family_id": row["family_id"],
        "year": row["year"],
        "split": row["split"],
        "features": features,
        "feature_evidence": evidence,
        "language_signals": languages,
        "file_count": int(row.get("file_count", 0)),
        "directory_count": int(row.get("directory_count", 0)),
        "entry_count": int(row.get("entry_count", len(paths))),
        "top_level_directories": row.get("top_level_directories", []),
        "paths": paths,
        "labeling": "weak_path_evidence",
    }

def main() -> None:
    parser = argparse.ArgumentParser(description="Build weak architecture feature profiles from repository trees.")
    parser.add_argument("--trees", type=Path, required=True, help="repository_trees.jsonl.gz")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if not args.trees.is_file():
        raise SystemExit(f"Tree corpus not found: {args.trees}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    feature_counts = Counter()
    language_counts = Counter()
    split_counts = Counter()
    profile_count = 0
    output = args.output_dir / "architecture_profiles.jsonl.gz"
    with gzip.open(args.trees, "rt", encoding="utf-8") as source, gzip.open(
        output, "wt", encoding="utf-8", newline="\n", compresslevel=6
    ) as target:
        for line in source:
            row = json.loads(line)
            profile = profile_tree(row)
            target.write(json.dumps(profile, ensure_ascii=False, separators=(",", ":")) + "\n")
            feature_counts.update(profile["features"].keys())
            language_counts.update(profile["language_signals"])
            split_counts[profile["split"]] += 1
            profile_count += 1

    report = {
        "schema_version": 1,
        "profiles_written": profile_count,
        "split_counts": dict(split_counts),
        "feature_counts": dict(feature_counts.most_common()),
        "language_signal_counts": dict(language_counts.most_common()),
        "limitations": [
            "Feature labels are weak heuristics inferred only from repository paths and filenames.",
            "A feature hit is evidence, not proof that a capability is implemented.",
            "No natural-language requirement descriptions are inferred or fabricated.",
            "English requirement-to-tree supervision remains a separate dataset stage."
        ]
    }
    (args.output_dir / "architecture_profile_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
