"""Strict JSON parsing and filesystem-safe project tree validation."""
from __future__ import annotations

import json
import re
from typing import Any


def extract_json_object(text: str) -> dict[str, Any]:
    """Extract the first complete JSON object from model output."""
    start = text.find("{")
    if start < 0:
        raise ValueError("model output contains no JSON object")
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                value = json.loads(text[start:index + 1])
                if not isinstance(value, dict):
                    raise ValueError("top-level JSON value must be an object")
                return value
    raise ValueError("model output contains an incomplete JSON object")


def validate_project_tree(value: dict[str, Any]) -> dict[str, Any]:
    """Validate the canonical project-name/summary/files schema and path graph."""
    if not isinstance(value, dict) or set(value) != {"project_name", "summary", "files"}:
        raise ValueError("top-level keys must be exactly project_name, summary, files")
    for field in ("project_name", "summary"):
        if not isinstance(value[field], str) or not value[field].strip():
            raise ValueError(f"{field} must be a non-empty string")
    if not isinstance(value["files"], list) or not value["files"]:
        raise ValueError("files must be a non-empty array")

    paths: dict[str, str] = {}
    for index, entry in enumerate(value["files"]):
        if not isinstance(entry, dict) or set(entry) != {"path", "kind"}:
            raise ValueError(f"files[{index}] must contain exactly path and kind")
        path, kind = entry["path"], entry["kind"]
        if not isinstance(path, str) or not path or not isinstance(kind, str) or kind not in {"file", "directory"}:
            raise ValueError(f"files[{index}] has invalid path or kind")
        if path.startswith("/") or re.match(r"^[A-Za-z]:", path):
            raise ValueError(f"absolute path is forbidden: {path!r}")
        parts = path.split("/")
        if any(part in {"", ".", ".."} for part in parts) or "\\" in path:
            raise ValueError(f"unsafe or non-POSIX path: {path!r}")
        key = path.casefold()
        if key in paths:
            raise ValueError(f"duplicate or case-colliding path: {path!r}")
        paths[key] = kind

    for key in paths:
        parts = key.split("/")
        for depth in range(1, len(parts)):
            parent = "/".join(parts[:depth])
            if parent not in paths:
                raise ValueError(f"missing parent directory: {parent!r}")
            if paths[parent] != "directory":
                raise ValueError(f"file used as parent: {parent!r}")
    for key, kind in paths.items():
        if kind == "file" and any(other.startswith(key + "/") for other in paths):
            raise ValueError(f"file has descendants: {key!r}")
    return value
