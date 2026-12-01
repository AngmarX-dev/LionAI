"""OpenAI-compatible local inference client for LM Studio and llama.cpp."""
from __future__ import annotations
import json
from typing import Any
import httpx
from .config import settings

class LocalModelError(RuntimeError):
    """Raised when a local inference server cannot satisfy a LionAI request."""

class LocalModel:
    def __init__(self) -> None:
        self.base_url = settings.base_url
        self.url = f"{self.base_url}/chat/completions"
        self.headers = {"Authorization": f"Bearer {settings.api_key}"}

    @staticmethod
    def _content_from_response(body: dict[str, Any]) -> str:
        content = body["choices"][0]["message"]["content"]
        if isinstance(content, list):
            content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
        if not isinstance(content, str) or not content.strip():
            raise ValueError("The model returned empty or unsupported message content.")
        return content

    def list_models(self) -> list[str]:
        """Return model identifiers exposed by the local OpenAI-compatible server."""
        try:
            response = httpx.get(f"{self.base_url}/models", headers=self.headers,
                                 timeout=min(settings.timeout_seconds, 10))
            response.raise_for_status()
            data = response.json().get("data")
            if not isinstance(data, list):
                raise ValueError("The /models response does not contain a data array.")
            return [str(item["id"]) for item in data
                    if isinstance(item, dict) and item.get("id")]
        except (httpx.HTTPError, ValueError, TypeError, KeyError) as exc:
            raise LocalModelError(
                f"Could not read models from {self.base_url}/models: {exc}. "
                "Start LM Studio or llama.cpp server and load a GGUF model."
            ) from exc

    def complete_json(self, system_prompt: str, user_prompt: str) -> dict:
        payload = {
            "model": settings.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": settings.temperature,
            "max_tokens": settings.max_tokens,
            "stream": False,
            "response_format": {"type": "json_object"},
        }
        try:
            with httpx.Client(timeout=settings.timeout_seconds) as client:
                response = client.post(self.url, headers=self.headers, json=payload)
                # Older llama.cpp builds and some compatible servers reject response_format.
                # Retry once without it; LionAI still validates the returned JSON schema.
                if response.status_code in {400, 404, 422}:
                    compatible = {k: v for k, v in payload.items() if k != "response_format"}
                    response = client.post(self.url, headers=self.headers, json=compatible)
                response.raise_for_status()
                result = json.loads(self._content_from_response(response.json()))
                if not isinstance(result, dict):
                    raise ValueError("The model response must be a JSON object.")
                return result
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError,
                json.JSONDecodeError) as exc:
            raise LocalModelError(
                f"Local model request failed at {self.url}: {exc}. "
                "Check that the server is running, a GGUF is loaded, and the "
                "selected model supports chat completion."
            ) from exc
