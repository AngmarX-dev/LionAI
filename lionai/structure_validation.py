"""Strict JSON parsing and filesystem-safe project tree validation."""
from __future__ import annotations

import json
import re
from typing import Any

_WINDOWS_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}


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
    if not isinstance(value["project_name"], str) or not value["project_name"].strip():
        raise ValueError("project_name must be a non-empty string")
    if len(value["project_name"]) > 64 or not re.fullmatch(r"[A-Za-z0-9._-]+", value["project_name"]):
        raise ValueError("project_name must be a filesystem-safe ASCII name of at most 64 characters")
    if value["project_name"].split(".", 1)[0].upper() in _WINDOWS_RESERVED:
        raise ValueError("project_name uses a reserved Windows device name")
    if not isinstance(value["summary"], str) or not value["summary"].strip() or len(value["summary"]) > 500:
        raise ValueError("summary must be a non-empty string of at most 500 characters")
    if not isinstance(value["files"], list) or not value["files"] or len(value["files"]) > 500:
        raise ValueError("files must be a non-empty array with at most 500 entries")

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
        if len(path) > 240 or any(part in {"", ".", ".."} for part in parts) or "\\" in path:
            raise ValueError(f"unsafe or non-POSIX path: {path!r}")
        for part in parts:
            if part[-1:] in {".", " "} or any(ord(char) < 32 or char in '<>:"|?*' for char in part):
                raise ValueError(f"path contains characters not portable to Windows: {path!r}")
            if part.split(".", 1)[0].upper() in _WINDOWS_RESERVED:
                raise ValueError(f"path uses a reserved Windows device name: {path!r}")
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
