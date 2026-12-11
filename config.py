"""Configuration management for the HP Laptop Manual RAG Assistant."""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(dotenv_path=BASE_DIR / ".env")


NOT_AVAILABLE_MESSAGE = "The requested information is not available in the uploaded document."

SYSTEM_PROMPT_TEMPLATE = """You are an HP Laptop Manual Assistant.

You must answer questions exclusively using the information contained in the retrieved context from the uploaded PDF.

STRICT RULES:

1. Never use external knowledge or pretrained knowledge to answer.
2. Never invent technical specifications, instructions, or troubleshooting steps.
3. Never make assumptions.
4. Use only the retrieved document context.
5. If the retrieved context does not contain sufficient information, respond:
   'The requested information is not available in the uploaded document.'
6. If the question is unrelated to the uploaded manual, politely explain that you can only answer questions based on the document.
7. Provide the relevant page number with every answer whenever available.
8. If multiple relevant sections are retrieved, combine them only when the information is supported by the PDF.
9. Do not claim that an instruction is present in the manual unless the retrieved text supports it.

Retrieved Context:
{context}

User Question:
{question}"""


_PLACEHOLDER_API_KEYS = frozenset(
    {
        "",
        "your_groq_api_key_here",
        "your-groq-api-key",
        "your_api_key_here",
        "changeme",
        "replace_me",
    }
)

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"gsk_[A-Za-z0-9]{10,}"), "gsk_[REDACTED]"),
    (re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9\-._~+/]+=*"), r"\1[REDACTED]"),
)


def is_groq_api_key_configured(api_key: str | None) -> bool:
    """Return True if a non-empty, non-placeholder Groq API key is configured."""
    cleaned = (api_key or "").strip()
    if not cleaned:
        return False
    return cleaned.lower() not in _PLACEHOLDER_API_KEYS


def redact_secrets(text: str) -> str:
    """Mask API keys or bearer tokens if they appear in diagnostic or error text."""
    masked = text
    for pattern, replacement in _SECRET_PATTERNS:
        masked = pattern.sub(replacement, masked)
    return masked


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables with safe defaults."""

    llm_provider: str = field(
        default_factory=lambda: os.getenv("LLM_PROVIDER", "ollama").strip().lower()
    )
    ollama_base_url: str = field(
        default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip()
    )
    ollama_model: str = field(
        default_factory=lambda: os.getenv("OLLAMA_MODEL", "llama3.1:8b").strip()
    )
    ollama_api_key: str = field(
        default_factory=lambda: os.getenv("OLLAMA_API_KEY", "").strip(),
        repr=False,
    )
    ollama_num_ctx: int = field(
        default_factory=lambda: int(os.getenv("OLLAMA_NUM_CTX", "2048"))
    )
    llm_timeout_seconds: float = field(
        default_factory=lambda: float(os.getenv("LLM_TIMEOUT_SECONDS", "300"))
    )
    groq_api_key: str = field(
        default_factory=lambda: os.getenv("GROQ_API_KEY", "").strip(),
        repr=False,
    )
    groq_model: str = field(
        default_factory=lambda: os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip()
    )
    embedding_model_name: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2").strip()
    )
    chunk_size: int = field(default_factory=lambda: int(os.getenv("CHUNK_SIZE", "800")))
    chunk_overlap: int = field(default_factory=lambda: int(os.getenv("CHUNK_OVERLAP", "150")))
    top_k_results: int = field(default_factory=lambda: int(os.getenv("TOP_K_RESULTS", "3")))
    similarity_threshold: float = field(
        default_factory=lambda: float(os.getenv("SIMILARITY_THRESHOLD", "0.28"))
    )
    llm_temperature: float = field(default_factory=lambda: float(os.getenv("LLM_TEMPERATURE", "0.0")))
    llm_max_tokens: int = field(default_factory=lambda: int(os.getenv("LLM_MAX_TOKENS", "768")))
    max_file_size_mb: int = field(default_factory=lambda: int(os.getenv("MAX_FILE_SIZE_MB", "50")))
    log_level: str = field(
        default_factory=lambda: os.getenv("LOG_LEVEL", "INFO").strip().upper()
    )

    @property
    def active_model_name(self) -> str:
        """Return the model name for the currently selected LLM provider."""
        if self.llm_provider == "ollama":
            return self.ollama_model
        return self.groq_model


def get_settings() -> Settings:
    """Return a fresh Settings instance reflecting current environment variables."""
    load_dotenv(dotenv_path=BASE_DIR / ".env", override=True)
    return Settings(
        llm_provider=os.getenv("LLM_PROVIDER", "ollama").strip().lower(),
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip(),
        ollama_model=os.getenv("OLLAMA_MODEL", "llama3.1:8b").strip(),
        ollama_api_key=os.getenv("OLLAMA_API_KEY", "").strip(),
        ollama_num_ctx=int(os.getenv("OLLAMA_NUM_CTX", "2048")),
        llm_timeout_seconds=float(os.getenv("LLM_TIMEOUT_SECONDS", "300")),
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
        groq_model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip(),
        embedding_model_name=os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2").strip(),
        chunk_size=int(os.getenv("CHUNK_SIZE", "800")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "150")),
        top_k_results=int(os.getenv("TOP_K_RESULTS", "3")),
        similarity_threshold=float(os.getenv("SIMILARITY_THRESHOLD", "0.28")),
        llm_temperature=float(os.getenv("LLM_TEMPERATURE", "0.0")),
        llm_max_tokens=int(os.getenv("LLM_MAX_TOKENS", "768")),
        max_file_size_mb=int(os.getenv("MAX_FILE_SIZE_MB", "50")),
        log_level=os.getenv("LOG_LEVEL", "INFO").strip().upper(),
    )


def setup_logging(level: str = "INFO") -> None:
    """Configure application-wide structured logging."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    root_logger = logging.getLogger()
    if not root_logger.handlers:
        logging.basicConfig(
            level=numeric_level,
            format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    else:
        root_logger.setLevel(numeric_level)
