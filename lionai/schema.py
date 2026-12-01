"""Validated, provider-independent project plan schema."""
from __future__ import annotations
import re
from pydantic import BaseModel, Field, field_validator

class ProjectFile(BaseModel):
    path: str = Field(min_length=1, max_length=240)
    kind: str = "file"

    @field_validator("path")
    @classmethod
    def safe_relative_path(cls, value: str) -> str:
        value = value.strip().replace("\\", "/")
        if value.startswith("/") or re.match(r"^[A-Za-z]:", value):
            raise ValueError("absolute paths are not allowed")
        parts = value.split("/")
        if any(part in ("", ".", "..") for part in parts):
            raise ValueError("unsafe path segment")
        if any("\x00" in part for part in parts):
            raise ValueError("NUL byte in path")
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
        return value[:64]

    def normalized(self, max_files: int) -> "ProjectPlan":
        seen: set[str] = set()
        result: list[ProjectFile] = []
        for item in self.files:
            path = item.path
            if path not in seen:
                seen.add(path)
                result.append(item)
            if len(result) >= max_files:
                break
        if not result:
            raise ValueError("plan contains no files")
        return self.model_copy(update={"files": result})
