"""Central configuration. Every value can be overridden with an environment variable."""
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ENV_FILE = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(ENV_FILE)  # reads .env if present; real environment variables still win


def _env(name: str, default: str):
    # default_factory below calls this at Settings() time, not import time
    return field(default_factory=lambda: os.getenv(name, default))


def _env_int(name: str, default: int):
    return field(default_factory=lambda: int(os.getenv(name, str(default))))


@dataclass(frozen=True)
class Settings:
    embedding_backend: str = _env("EMBEDDING_BACKEND", "onnx")
    embedding_model: str = _env("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    chroma_path: str = _env("CHROMA_PATH", "data/chroma")
    upload_dir: str = _env("UPLOAD_DIR", "data/uploads")
    chunk_max_words: int = _env_int("CHUNK_MAX_WORDS", 120)
    chunk_overlap_words: int = _env_int("CHUNK_OVERLAP_WORDS", 20)
    max_upload_mb: int = _env_int("MAX_UPLOAD_MB", 20)
    insights_agent_pause_seconds: float = field(
        default_factory=lambda: float(os.getenv("INSIGHTS_AGENT_PAUSE_SECONDS", "0")))
    # AI agents
    llm_provider: str = _env("LLM_PROVIDER", "groq")
    groq_api_key: str = _env("GROQ_API_KEY", "")
    groq_model: str = _env("GROQ_MODEL", "openai/gpt-oss-120b")
    gemini_api_key: str = _env("GEMINI_API_KEY", "")
    gemini_model: str = _env("GEMINI_MODEL", "gemini-3.7-flash")
    agent_k_per_query: int = _env_int("AGENT_K_PER_QUERY", 3)
    assistant_k: int = _env_int("ASSISTANT_K", 8)
    agent_max_context_words: int = _env_int("AGENT_MAX_CONTEXT_WORDS", 1200)
    agent_max_batches: int = _env_int("AGENT_MAX_BATCHES", 5)


def get_settings() -> Settings:
    return Settings()


SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".csv", ".txt", ".md"}
