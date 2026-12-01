"""OpenAI-compatible local inference client for LM Studio and llama.cpp."""
from __future__ import annotations
import json
import httpx
from .config import settings

class LocalModelError(RuntimeError):
    pass

class LocalModel:
    def __init__(self) -> None:
        self.url = f"{settings.base_url}/chat/completions"
        self.headers = {"Authorization": f"Bearer {settings.api_key}"}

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
                response.raise_for_status()
                body = response.json()
                content = body["choices"][0]["message"]["content"]
                if isinstance(content, list):
                    content = "".join(x.get("text", "") for x in content)
                return json.loads(content)
        except (httpx.HTTPError, KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
            raise LocalModelError(
                f"Local model request failed at {self.url}: {exc}. "
                "Check that LM Studio/llama.cpp server is running and a GGUF is loaded."
            ) from exc
