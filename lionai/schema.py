"""Validated, cross-platform project plan schema."""
from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

_WINDOWS_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}
_INVALID_WINDOWS_CHARS = set('<>:"|?*')


class ProjectFile(BaseModel):
    path: str = Field(min_length=1, max_length=240)
    kind: Literal["file", "directory"] = "file"

    @field_validator("path")
    @classmethod
    def safe_relative_path(cls, value: str) -> str:
        value = value.strip().replace("\\", "/")
        if not value or value.startswith("/") or re.match(r"^[A-Za-z]:", value):
            raise ValueError("path must be relative")
        parts = value.split("/")
        if any(part in ("", ".", "..") for part in parts):
            raise ValueError("unsafe path segment")
        for part in parts:
            if part[-1:] in (".", " ") or any(ord(char) < 32 or char in _INVALID_WINDOWS_CHARS for char in part):
                raise ValueError("path contains characters not portable to Windows")
            if part.split(".", 1)[0].upper() in _WINDOWS_RESERVED:
                raise ValueError("path uses a reserved Windows device name")
        return "/".join(parts)


class ProjectPlan(BaseModel):
    project_name: str = Field(min_length=1, max_length=64)
    summary: str = Field(default="", max_length=500)
    files: list[ProjectFile] = Field(min_length=1, max_length=500)

    @field_validator("project_name")
    @classmethod
    def safe_name(cls, value: str) -> str:
        value = re.sub(r"[^A-Za-z0-9._-]+", "-", value.strip()).strip(".-_")
        if not value:
            raise ValueError("project name is empty after normalization")
        if value.split(".", 1)[0].upper() in _WINDOWS_RESERVED:
            raise ValueError("project name is a reserved Windows device name")
        return value[:64]

    @model_validator(mode="after")
    def consistent_paths(self) -> "ProjectPlan":
        entries: dict[str, ProjectFile] = {}
        for item in self.files:
            key = item.path.casefold()
            previous = entries.get(key)
            if previous and previous.kind != item.kind:
                raise ValueError(f"path has conflicting kinds: {item.path}")
            entries[key] = item

        for key, item in entries.items():
            parent = key
            while "/" in parent:
                parent = parent.rsplit("/", 1)[0]
                ancestor = entries.get(parent)
                if ancestor and ancestor.kind == "file":
                    raise ValueError(f"file is used as a parent directory: {ancestor.path}")
        return self

    def normalized(self, max_files: int) -> "ProjectPlan":
        if max_files < 1:
            raise ValueError("max_files must be at least 1")
        seen: set[str] = set()
        result: list[ProjectFile] = []
        for item in self.files:
            key = item.path.casefold()
            if key not in seen:
                seen.add(key)
                result.append(item)
            if len(result) >= max_files:
                break
        if not result:
            raise ValueError("plan contains no files")
        return self.model_copy(update={"files": result})
