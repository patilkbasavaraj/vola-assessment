"""All settings in one place. Values come from environment variables or the .env file."""
import os
from dataclasses import dataclass, field

from dotenv import load_dotenv  # reads the .env file into environment variables

load_dotenv()


def env(name: str, default, cast=str):
    """Return a factory that reads an environment variable when Settings() is created."""
    return field(default_factory=lambda: cast(os.getenv(name, default)))


@dataclass
class Settings:
    # LLM
    api_key: str = env("OPENROUTER_API_KEY", "")
    model: str = env("LLM_MODEL", "recursive/flint-v1.1:free")
    fallback_model: str = env("LLM_FALLBACK_MODEL", "google/gemma-4-31b-it:free")
    mock: bool = env("MOCK_LLM", "0", lambda v: str(v) == "1")

    # LangSmith tracing (names and merchants are redacted first, see tracing.py)
    trace: bool = env("TRACE_TO_LANGSMITH", "0", lambda v: str(v) == "1")
    langsmith_key: str = env("LANGSMITH_API_KEY", "")
    langsmith_project: str = env("LANGSMITH_PROJECT", "vola-assessment")
    # US dollars per 1 million tokens, for cost in the evaluation (free models = 0)
    price_input: float = env("PRICE_INPUT_PER_M", "0", float)
    price_output: float = env("PRICE_OUTPUT_PER_M", "0", float)

    # Resilience
    timeout_seconds: float = env("LLM_TIMEOUT", "30", float)
    attempts_per_model: int = env("LLM_ATTEMPTS", "2", int)
    backoff_seconds: float = env("LLM_BACKOFF", "1", float)  # 1s, 2s, 4s ...
    breaker_failures: int = env("BREAKER_FAILURES", "3", int)
    breaker_cooldown: float = env("BREAKER_COOLDOWN", "60", float)

    # Limits
    max_prompt_chars: int = env("MAX_PROMPT_CHARS", "500", int)
    token_budget: int = env("TOKEN_BUDGET", "10000", int)  # input + output, per request
    max_output_tokens: int = env("MAX_OUTPUT_TOKENS", "1500", int)

    # Cache
    cache_ttl_seconds: float = env("CACHE_TTL", "3600", float)
    history_size: int = env("HISTORY_SIZE", "5", int)

    # Paths
    output_dir: str = env("OUTPUT_DIR", "./output")
    log_file: str = env("LOG_FILE", "./logs/audit.log")
