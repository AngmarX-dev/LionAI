"""Build bilingual, weakly-supervised project-tree instruction examples.

The source corpus contains repository paths only. Prompts therefore describe
only broad, path-supported technology/category signals; they do not invent
application features or claim unverified frameworks.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Any

from lionai.data.repository_analysis import (
    FRAMEWORK_MARKERS,
    LANGUAGE_EXTENSIONS,
    classify_repository,
)
from lionai.data.repository_corpus import SPLITS, normalise_repository_path

PERSIAN_LANGUAGES = {
    "Python": "پایتون",
    "JavaScript": "جاوااسکریپت",
    "TypeScript": "تایپ‌اسکریپت",
    "Java": "جاوا",
    "Kotlin": "کاتلین",
    "C#": "سی‌شارپ",
    "C++": "سی‌پلاس‌پلاس",
    "C": "سی",
    "Go": "گو",
    "Rust": "راست",
    "PHP": "پی‌اچ‌پی",
    "Ruby": "روبی",
    "Swift": "سوئیفت",
    "Dart": "دارت",
    "Lua": "لوآ",
    "R": "آر",
    "Scala": "اسکالا",
    "Elixir": "الیکسیر",
    "Erlang": "ارلنگ",
    "Haskell": "هسکل",
    "Perl": "پرل",
    "PowerShell": "پاورشل",
    "Shell": "شل",
    "HTML": "اچ‌تی‌ام‌ال",
    "CSS": "سی‌اس‌اس",
    "SQL": "اس‌کیو‌ال",
    "Vue": "ویو",
    "Svelte": "اسولت",
}
CATEGORY_LABELS = {
    "web_application": ("web application", "وب‌اپلیکیشن"),
    "web_backend": ("web backend", "بک‌اند وب"),
    "mobile_application": ("mobile application", "اپلیکیشن موبایل"),
    "desktop_or_native": ("desktop or native application", "برنامه دسکتاپ یا بومی"),
    "systems_or_cli": ("systems or command-line project", "پروژه سیستمی یا خط فرمان"),
    "game": ("game project", "پروژه بازی"),
    "web_or_service_project": ("web or service project", "پروژه وب یا سرویس"),
    "software_project": ("software project", "پروژه نرم‌افزاری"),
}
FRAMEWORK_CATEGORIES = {
    "Django": "web_backend",
    "Next.js": "web_application",
    "Angular": "web_application",
    "Vue CLI": "web_application",
    "Svelte": "web_application",
    "Flutter": "mobile_application",
    "Android": "mobile_application",
    "Unity": "game",
    "Unreal Engine": "game",
}
FRAMEWORK_NAME = {
    "Django": "Django",
    "Next.js": "NextJS",
    "Angular": "Angular",
    "Vue CLI": "Vue",
    "Svelte": "Svelte",
    "Flutter": "Flutter",
    "Android": "Android",
    "Unity": "Unity",
    "Unreal Engine": "Unreal",
}
PERSIAN_PROMPTS = (
    "برای یک پروژه {technology} از نوع {category}، یک ساختار پوشه و فایل حرفه‌ای و قابل توسعه طراحی کن. نام مناسبی برای پروژه انتخاب کن. فقط JSON معتبر مطابق قالب خواسته‌شده برگردان.",
    "یک اسکلت پروژه {category} با فناوری {technology} پیشنهاد بده. نام پروژه را خودت انتخاب کن و ساختار فایل‌ها و پوشه‌ها را در خروجی JSON ارائه کن؛ هیچ محتوایی برای فایل‌ها ننویس.",
)
ENGLISH_PROMPTS = (
    "Design a maintainable directory and file structure for a {technology} {category}. Invent a suitable project name. Return only valid JSON in the required schema.",
    "Create a practical project-tree blueprint for a {technology} {category}. Choose the project name yourself and return the folders and files as JSON only; do not generate file contents.",
)
OUTPUT_SCHEMA = {
    "project_name": "A concise, newly invented project name",
    "summary": "A short description of the project type and technology",
    "files": [{"path": "relative/path", "kind": "file"}],
}


def _primary_language(entries: list[dict[str, str]]) -> str | None:
    counts: Counter[str] = Counter()
    for entry in entries:
        if entry.get("kind") != "file":
            continue
        suffix = PurePosixPath(entry["path"]).suffix.casefold()
        language = LANGUAGE_EXTENSIONS.get(suffix)
        if language:
            counts[language] += 1
    if not counts:
        return None
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0][0]


def _stable_index(value: str, size: int) -> int:
    digest = hashlib.sha256(value.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % size


def _select_labels(entries: list[dict[str, str]]) -> tuple[str | None, str | None, str | None]:
    signals = classify_repository(entries)
    language = _primary_language(entries)
    if language is None:
        return None, None, None

    # Only use a framework when its explicit marker exists. Weak Flask-like
    # inference is intentionally excluded.
    strong_frameworks = [
        item for item in signals["frameworks"]
        if item in FRAMEWORK_MARKERS
    ]
    if len(strong_frameworks) > 1:
        return None, None, None
    framework = strong_frameworks[0] if strong_frameworks else None

    categories = signals["categories"]
    if framework:
        category = FRAMEWORK_CATEGORIES.get(framework)
    else:
        priority = (
            "game", "mobile_application", "desktop_or_native",
            "systems_or_cli", "web_backend", "web_application",
            "web_or_service_project", "software_project",
        )
        category = next((item for item in priority if item in categories), None)
    if category is None:
        return None, None, None
    return language, framework, category


def _project_name(language: str, framework: str | None, category: str, key: str) -> str:
    technology = FRAMEWORK_NAME.get(framework, language.replace("/", ""))
    category_word = {
        "web_application": "Web",
        "web_backend": "Backend",
        "mobile_application": "Mobile",
        "desktop_or_native": "Desktop",
        "systems_or_cli": "System",
        "game": "Game",
        "web_or_service_project": "Service",
        "software_project": "Software",
    }[category]
    suffix = hashlib.sha256(key.encode("utf-8")).hexdigest()[:4].upper()
    return f"{technology}{category_word}{suffix}"


def _make_example(
    record: dict[str, Any],
    entries: list[dict[str, str]],
    language: str,
    framework: str | None,
    category: str,
    prompt_language: str,
) -> dict[str, Any]:
    english_category, persian_category = CATEGORY_LABELS[category]
    if framework:
        technology_en = framework
        technology_fa = framework
    else:
        technology_en = language
        technology_fa = PERSIAN_LANGUAGES.get(language, language)

    key = f'{record.get("group_id", "")}:{record.get("project_id", "")}'
    variant = _stable_index(key + prompt_language, 2)
    if prompt_language == "fa":
        prompt = PERSIAN_PROMPTS[variant].format(
            technology=technology_fa, category=persian_category
        )
    else:
        prompt = ENGLISH_PROMPTS[variant].format(
            technology=technology_en, category=english_category
        )

    project_name = _project_name(language, framework, category, key)
    summary = f"{technology_en} {english_category} project structure."
    target = {
        "project_name": project_name,
        "summary": summary,
        "files": entries,
    }
    return {
        "prompt": prompt,
        "target": json.dumps(target, ensure_ascii=False, separators=(",", ":")),
        "metadata": {
            "prompt_language": prompt_language,
            "primary_language": language,
            "framework_signal": framework,
            "category_signal": category,
            "source_year": str(record.get("year", "")),
            "source_project_id": str(record.get("project_id", "")),
            "source_group_id": str(record.get("group_id", "")),
            "source_entry_count": len(entries),
            "supervision": "path-derived-weak-label",
        },
    }


def build_instruction_dataset(
    input_dir: str | Path,
    output_dir: str | Path,
    *,
    min_entries: int = 5,
    max_entries: int = 128,
) -> dict[str, Any]:
    """Build train/validation/holdout bilingual JSONL.GZ files.

    Oversized trees are skipped, never silently truncated. Each accepted
    source snapshot creates one Persian and one English example in the same
    split as its source repository.
    """
    if min_entries < 1:
        raise ValueError("min_entries must be >= 1")
    if max_entries < min_entries:
        raise ValueError("max_entries must be >= min_entries")

    source_root = Path(input_dir)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    temporary = {s: destination / f".{s}.jsonl.gz.tmp" for s in SPLITS}
    final = {s: destination / f"{s}.jsonl.gz" for s in SPLITS}
    handles: dict[str, Any] = {}
    report: dict[str, Any] = {
        "source_dir": str(source_root.resolve()),
        "output_dir": str(destination.resolve()),
        "method": "bilingual_path_derived_weak_supervision",
        "limitations": [
            "The source contains paths and entry kinds, not source contents or user requirements.",
            "Technology/category prompts are weak labels inferred from repository paths.",
            "No application features are invented from absent evidence.",
            "Only explicit framework marker files are used; weak Flask-like clues are excluded.",
            "Oversized and undersized trees are skipped rather than truncated.",
            "Generated project names are synthetic and do not reuse source repository names.",
        ],
        "limits": {"min_entries": min_entries, "max_entries": max_entries},
        "source_projects": Counter(),
        "accepted_projects": Counter(),
        "examples": Counter(),
        "skipped": Counter(),
        "languages": Counter(),
        "frameworks": Counter(),
        "categories": Counter(),
        "prompt_languages": Counter(),
        "outputs": {},
    }

    seen_tree_fingerprints: dict[str, set[str]] = {split: set() for split in SPLITS}
    published = False
    try:
        for split in SPLITS:
            path = source_root / f"{split}.jsonl.gz"
            if not path.is_file():
                raise FileNotFoundError(f"Missing corpus split: {path}")
            handles[split] = gzip.open(
                temporary[split], "wt", encoding="utf-8", newline="\n", compresslevel=6
            )

        for split in SPLITS:
            source_path = source_root / f"{split}.jsonl.gz"
            with gzip.open(source_path, "rt", encoding="utf-8") as source:
                for line_number, line in enumerate(source, 1):
                    try:
                        record = json.loads(line)
                        entries = record["entries"]
                        if not isinstance(entries, list):
                            raise TypeError("entries must be a list")
                    except (json.JSONDecodeError, KeyError, TypeError) as exc:
                        raise ValueError(
                            f"Invalid record in {source_path} at line {line_number}: {exc}"
                        ) from exc

                    report["source_projects"][split] += 1
                    if len(entries) < min_entries:
                        report["skipped"]["too_few_entries"] += 1
                        continue
                    if len(entries) > max_entries:
                        report["skipped"]["too_many_entries"] += 1
                        continue

                    normalized: dict[str, str] = {}
                    invalid = False
                    for entry in entries:
                        if not isinstance(entry, dict):
                            invalid = True
                            break
                        path_value, problem = normalise_repository_path(
                            str(entry.get("path", ""))
                        )
                        kind = entry.get("kind")
                        if problem or kind not in ("file", "directory"):
                            invalid = True
                            break
                        if path_value in normalized:
                            invalid = True
                            break
                        normalized[path_value] = kind
                    if invalid:
                        report["skipped"]["invalid_tree"] += 1
                        continue

                    clean_entries = [
                        {"path": path, "kind": kind}
                        for path, kind in sorted(normalized.items())
                    ]
                    group_key = str(record.get("group_id") or record.get("project_name") or "")
                    tree_payload = json.dumps(clean_entries, ensure_ascii=False, separators=(",", ":"))
                    fingerprint = hashlib.sha256(tree_payload.encode("utf-8")).hexdigest()
                    tree_identity = f"{group_key}:{fingerprint}"
                    if tree_identity in seen_tree_fingerprints[split]:
                        report["skipped"]["identical_tree_snapshot"] += 1
                        continue
                    seen_tree_fingerprints[split].add(tree_identity)

                    language, framework, category = _select_labels(clean_entries)
                    if language is None or category is None:
                        report["skipped"]["insufficient_signals"] += 1
                        continue

                    for prompt_language in ("fa", "en"):
                        example = _make_example(
                            record, clean_entries, language, framework,
                            category, prompt_language
                        )
                        handles[split].write(
                            json.dumps(example, ensure_ascii=False, separators=(",", ":"))
                            + "\n"
                        )
                        report["examples"][split] += 1
                        report["prompt_languages"][prompt_language] += 1

                    report["accepted_projects"][split] += 1
                    report["languages"][language] += 1
                    if framework:
                        report["frameworks"][framework] += 1
                    report["categories"][category] += 1

        for handle in handles.values():
            handle.close()
        handles.clear()
        for split in SPLITS:
            os.replace(temporary[split], final[split])
        published = True
    finally:
        for handle in handles.values():
            handle.close()
        if not published:
            for path in temporary.values():
                try:
                    path.unlink()
                except FileNotFoundError:
                    pass

    for key in (
        "source_projects", "accepted_projects", "examples", "skipped",
        "languages", "frameworks", "categories", "prompt_languages",
    ):
        report[key] = dict(sorted(report[key].items()))
    report["outputs"] = {split: str(final[split].resolve()) for split in SPLITS}
    report["total_examples"] = sum(report["examples"].values())
    report["total_accepted_projects"] = sum(report["accepted_projects"].values())
    return report
