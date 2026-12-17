from __future__ import annotations
import argparse, csv, gzip, hashlib, json, re
from collections import Counter
from pathlib import Path, PurePosixPath

LANGUAGE_BY_EXT = {
".py":"python",".pyi":"python",".js":"javascript",".jsx":"javascript",".mjs":"javascript",
".ts":"typescript",".tsx":"typescript",".java":"java",".kt":"kotlin",".go":"go",".rs":"rust",
".c":"c",".h":"c_header",".cc":"cpp",".cpp":"cpp",".hpp":"cpp_header",".cs":"csharp",
".php":"php",".rb":"ruby",".swift":"swift",".dart":"dart",".lua":"lua",".r":"r",
".sql":"sql",".html":"html",".css":"css",".scss":"scss",".vue":"vue",".svelte":"svelte",
".md":"documentation",".rst":"documentation",".ipynb":"notebook",".yml":"yaml",".yaml":"yaml",
".json":"json",".toml":"toml",".xml":"xml",".proto":"protobuf",".tf":"terraform"
}
SPECIAL_NAMES = {"Dockerfile":"docker","Containerfile":"docker","Makefile":"make",
"CMakeLists.txt":"cmake","Cargo.toml":"rust","go.mod":"go","package.json":"node",
"pyproject.toml":"python","requirements.txt":"python","Pipfile":"python","Gemfile":"ruby",
"composer.json":"php","pom.xml":"java","build.gradle":"java","pubspec.yaml":"dart"}
SKIP_DIRS = {".git",".hg",".svn","node_modules",".venv","venv","__pycache__"}

def safe_path(raw: str) -> str | None:
    value = raw.strip().replace("\\", "/")
    if not value or "\x00" in value or value.startswith("/") or re.match(r"^[A-Za-z]:", value):
        return None
    parts = [p for p in value.split("/") if p not in ("", ".")]
    if not parts or any(p == ".." for p in parts):
        return None
    return "/".join(parts)

def classify_file(path: str) -> set[str]:
    name = path.rsplit("/", 1)[-1]
    result = set()
    if name in SPECIAL_NAMES: result.add(SPECIAL_NAMES[name])
    suffix = Path(name).suffix
    if suffix in LANGUAGE_BY_EXT: result.add(LANGUAGE_BY_EXT[suffix])
    return result

def tokenize_component(component: str) -> list[str]:
    # Normalize high-cardinality identifiers before creating a bounded vocabulary.
    value = component.lower()
    value = re.sub(r"[0-9a-f]{8}-[0-9a-f-]{27,}", " <uuid> ", value)
    value = re.sub(r"(?<![a-z0-9])[0-9a-f]{12,}(?![a-z0-9])", " <hex> ", value)
    value = re.sub(r"(?<![a-z])[0-9]{2,}(?![a-z])", " <num> ", value)
    value = re.sub(r"([a-z])([A-Z])", r"\\1 \\2", component)
    tokens = re.findall(r"[a-z]+|<uuid>|<hex>|<num>", value.lower())
    return tokens or ["<other>"]

def repo_family(filename: str) -> str:
    return filename[:-4] if filename.lower().endswith(".csv") else filename

def split_for(family: str, seed: int) -> str:
    digest = hashlib.sha256(f"{seed}:{family}".encode()).digest()
    bucket = int.from_bytes(digest[:8], "big") % 100
    return "test" if bucket < 10 else ("validation" if bucket < 20 else "train")

def read_repository(csv_path: Path):
    entries, rejected, languages = {}, Counter(), Counter()
    with csv_path.open("r", encoding="utf-8-sig", newline="", errors="replace") as stream:
        for row in csv.reader(stream):
            if len(row) != 2:
                rejected["invalid_column_count"] += 1
                continue
            path, kind = safe_path(row[0]), row[1].strip().lower()
            if path is None:
                rejected["unsafe_or_empty_path"] += 1
                continue
            if kind not in {"f", "d"}:
                rejected["unknown_kind"] += 1
                continue
            if path not in entries or kind == "d": entries[path] = kind
            if kind == "f": languages.update(classify_file(path))
    for path in list(entries):
        parent = PurePosixPath(path).parent
        while str(parent) not in (".", ""):
            entries.setdefault(str(parent), "d")
            parent = parent.parent
    return entries, rejected, languages, sorted(entries)

def write_row(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")

def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare weak structural supervision from repository path CSVs.")
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-entries", type=int, default=5)
    parser.add_argument("--max-path-depth", type=int, default=40)
    parser.add_argument("--max-vocabulary-size", type=int, default=100000)
    args = parser.parse_args()
    if not args.raw_dir.is_dir(): raise SystemExit(f"Raw dataset directory not found: {args.raw_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_files = sorted(args.raw_dir.glob("*/*.csv"))
    components, extensions, kinds = Counter(), Counter(), Counter()
    splits, years, rejected = Counter(), Counter(), Counter()
    family_splits = {}
    kept_repositories = edge_count = 0

    # Stream output: the source contains millions of path rows, so never hold all edges in RAM.
    with gzip.open(args.output_dir/"repository_trees.jsonl.gz", "wt", encoding="utf-8", newline="\n", compresslevel=6) as tree_out, \
         gzip.open(args.output_dir/"path_edges.jsonl.gz", "wt", encoding="utf-8", newline="\n", compresslevel=6) as edge_out:
        for csv_path in csv_files:
            year, family = csv_path.parent.name, repo_family(csv_path.name)
            split = split_for(family, args.seed)
            previous = family_splits.setdefault(family, split)
            if previous != split: raise RuntimeError(f"Repository family leaked across splits: {family}")
            entries, bad, languages, paths = read_repository(csv_path)
            rejected.update(bad)
            if len(entries) < args.min_entries:
                rejected["repository_below_min_entries"] += 1
                continue
            kept = []
            for path in paths:
                parts = path.split("/")
                if len(parts) > args.max_path_depth:
                    rejected["path_too_deep"] += 1
                    continue
                if any(part in SKIP_DIRS for part in parts):
                    rejected["generated_or_dependency_path"] += 1
                    continue
                kept.append(path)
            if len(kept) < args.min_entries:
                rejected["repository_too_small_after_filter"] += 1
                continue
            file_count = directory_count = 0
            top_level = set()
            for path in kept:
                kind, parts = entries[path], path.split("/")
                name, parent = parts[-1], "/".join(parts[:-1]) or "."
                suffix = Path(name).suffix.lower() if kind == "f" else ""
                for part in parts:
                    components.update(tokenize_component(part))
                kinds[kind] += 1
                top_level.add(parts[0])
                if kind == "f": file_count += 1
                else: directory_count += 1
                if suffix: extensions[suffix] += 1
                write_row(edge_out, {"family_id":family,"year":year,"split":split,"parent":parent,
                    "child":name,"kind":"directory" if kind=="d" else "file","depth":len(parts),
                    "extension":suffix or None,"language_signals":sorted(classify_file(path)) if kind=="f" else []})
                edge_count += 1
            write_row(tree_out, {"repository_id":f"{year}/{csv_path.stem}","family_id":family,
                "year":year,"split":split,"entry_count":len(kept),"file_count":file_count,
                "directory_count":directory_count,"top_level_directories":sorted(top_level),
                "language_signals":dict(languages.most_common()),"paths":kept})
            kept_repositories += 1
            splits[split] += 1
            years[year] += 1

    vocab={"path_components":[{"token":k,"count":v} for k,v in components.most_common(args.max_vocabulary_size)],
           "vocabulary_limit":args.max_vocabulary_size,
           "vocabulary_truncated":max(0, len(components)-args.max_vocabulary_size),
           "extensions":[{"extension":k,"count":v} for k,v in extensions.most_common()],
           "entry_kinds":dict(kinds)}
    (args.output_dir/"path_vocabulary.json").write_text(json.dumps(vocab,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    report={"schema_version":1,"source_files_found":len(csv_files),"repositories_kept":kept_repositories,
        "path_edges":edge_count,"splits":dict(splits),"years":dict(years),"rejections":dict(rejected),
        "unique_path_components":len(components),"unique_extensions":len(extensions),
        "notes":["Weak structural supervision only; not natural-language requirement supervision.",
        "Yearly snapshots sharing a filename stem stay in the same split.",
        "Language signals are inferred conservatively from paths and extensions.",
        "Common dependency/generated directories are excluded from structural examples.",
        "Curated requirement-to-tree pairs are still required for supervised requirement understanding."]}
    (args.output_dir/"dataset_report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__ == "__main__": main()
