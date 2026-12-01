"""Runtime configuration with conservative CPU-first defaults."""
from __future__ import annotations
import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()

@dataclass(frozen=True)
class Settings:
    base_url: str = os.getenv("LIONAI_BASE_URL", "http://127.0.0.1:1234/v1").rstrip("/")
    model: str = os.getenv("LIONAI_MODEL", "local-model")
    api_key: str = os.getenv("LIONAI_API_KEY", "lm-studio")
    temperature: float = float(os.getenv("LIONAI_TEMPERATURE", "0.15"))
    max_tokens: int = int(os.getenv("LIONAI_MAX_TOKENS", "1800"))
    context_size: int = int(os.getenv("LIONAI_CONTEXT_SIZE", "4096"))
    threads: int = int(os.getenv("LIONAI_THREADS", str(max(1, (os.cpu_count() or 4) - 1))))
    max_files: int = int(os.getenv("LIONAI_MAX_FILES", "120"))
    timeout_seconds: float = float(os.getenv("LIONAI_TIMEOUT", "90"))

settings = Settings()
