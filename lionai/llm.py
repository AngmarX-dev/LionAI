"""OpenAI-compatible local inference client with schema-constrained project generation."""
from __future__ import annotations

import json
from typing import Any

import httpx

from .config import settings


class LocalModelError(RuntimeError):
    """Raised when a local inference server cannot satisfy a LionAI request."""


def project_json_schema(max_files: int | None = None) -> dict[str, Any]:
    """Return the strict JSON contract used to constrain decoder output."""
    limit = max_files or settings.max_files
    return {
        "type": "object",
        "properties": {
            "project_name": {
                "type": "string",
                "minLength": 1,
                "maxLength": 64,
                "description": "A short, distinctive, filesystem-safe ASCII project name.",
            },
            "summary": {
                "type": "string",
                "minLength": 1,
                "maxLength": 500,
            },
            "files": {
                "type": "array",
                "minItems": 1,
                "maxItems": limit,
                "items": {
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "minLength": 1,
                            "maxLength": 240,
                            "description": "Relative POSIX path; never absolute or containing '..'.",
                        },
                        "kind": {"type": "string", "enum": ["file", "directory"]},
                    },
                    "required": ["path", "kind"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["project_name", "summary", "files"],
        "additionalProperties": False,
    }


class LocalModel:
    def __init__(self) -> None:
        self.base_url = settings.base_url
        self.url = f"{self.base_url}/chat/completions"
        self.headers = {"Authorization": f"Bearer {settings.api_key}"}

    @staticmethod
    def _content_from_response(body: dict[str, Any]) -> str:
        content = body["choices"][0]["message"]["content"]
        if isinstance(content, list):
            content = "".join(
                part.get("text", "") for part in content if isinstance(part, dict)
            )
        if not isinstance(content, str) or not content.strip():
            raise ValueError("The model returned empty or unsupported message content.")
        return content

    def list_models(self) -> list[str]:
        """Return model identifiers exposed by the local OpenAI-compatible server."""
        try:
            response = httpx.get(
                f"{self.base_url}/models",
                headers=self.headers,
                timeout=min(settings.timeout_seconds, 10),
            )
            response.raise_for_status()
            data = response.json().get("data")
            if not isinstance(data, list):
                raise ValueError("The /models response does not contain a data array.")
            return [
                str(item["id"])
                for item in data
                if isinstance(item, dict) and item.get("id")
            ]
        except (httpx.HTTPError, ValueError, TypeError, KeyError) as exc:
            raise LocalModelError(
                f"Could not read models from {self.base_url}/models: {exc}. "
                "Start LM Studio or llama.cpp server and load a GGUF model."
            ) from exc

    def complete_json(self, system_prompt: str, user_prompt: str) -> dict:
        """Generate a project object, preferring grammar-backed JSON Schema decoding.

        Supported servers convert response_format.json_schema into a constrained
        decoding grammar. Older servers fall back to JSON mode, then plain JSON
        parsing plus the mandatory Pydantic/tree validators in ProjectPlanner.
        """
        payload: dict[str, Any] = {
            "model": settings.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": settings.temperature,
            "max_tokens": settings.max_tokens,
            "stream": False,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "lionai_project_tree",
                    "strict": True,
                    "schema": project_json_schema(),
                },
            },
        }
        try:
            with httpx.Client(timeout=settings.timeout_seconds) as client:
                response = client.post(self.url, headers=self.headers, json=payload)
                if response.status_code in {400, 404, 422}:
                    # Compatibility for older LM Studio / llama.cpp releases:
                    # JSON mode is weaker than schema-constrained decoding but
                    # still avoids ordinary prose generation.
                    compatible = dict(payload)
                    compatible["response_format"] = {"type": "json_object"}
                    response = client.post(self.url, headers=self.headers, json=compatible)
                if response.status_code in {400, 404, 422}:
                    compatible = {key: value for key, value in payload.items()
                                  if key != "response_format"}
                    response = client.post(self.url, headers=self.headers, json=compatible)
                response.raise_for_status()
                result = json.loads(self._content_from_response(response.json()))
                if not isinstance(result, dict):
                    raise ValueError("The model response must be a JSON object.")
                return result
        except (
            httpx.HTTPError,
            KeyError,
            IndexError,
            TypeError,
            ValueError,
            json.JSONDecodeError,
        ) as exc:
            raise LocalModelError(
                f"Local model request failed at {self.url}: {exc}. "
                "Check that the server is running, a GGUF is loaded, and the "
                "selected model supports chat completion."
            ) from exc
