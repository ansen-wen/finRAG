"""Settings read from environment variables (and from a local .env file)."""

import os
from urllib.parse import urlsplit

from dotenv import load_dotenv

from .answer_rules import parse_answer_rules

load_dotenv()

# Embedding model (ADR 0013). The default and sql/schema.sql use BAAI/bge-small-en-v1.5 with
# vector(384). A model with another dimension needs its own database branch (see
# scripts/load_embeddings.py); the schema file changes only when a new default is adopted.
EMBED_MODEL = os.environ.get("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
EMBED_MODEL_DIMS = {"BAAI/bge-small-en-v1.5": 384, "Qwen/Qwen3-Embedding-0.6B": 1024}
if EMBED_MODEL not in EMBED_MODEL_DIMS:
    raise ValueError(f"Unknown EMBED_MODEL {EMBED_MODEL!r}; known: {sorted(EMBED_MODEL_DIMS)}")
EMBED_DIM = EMBED_MODEL_DIMS[EMBED_MODEL]
# Optional cross-encoder that reorders vector candidates in search_filings (step 8).
# Empty means no reranking; the evaluated models are listed in finrag.rerank.RERANK_MODELS.
RERANK_MODEL = os.environ.get("RERANK_MODEL", "")


def parse_page_window(raw: str) -> int | None:
    """Parse PAGE_WINDOW: empty disables expansion; 0..3 expands hit pages by +/- N."""
    value = raw.strip()
    if not value:
        return None
    try:
        window = int(value)
    except ValueError as exc:
        raise ValueError(f"Invalid PAGE_WINDOW {raw!r}; expected an integer 0..3") from exc
    if window < 0 or window > 3:
        raise ValueError(f"Invalid PAGE_WINDOW {window}; expected 0..3")
    return window


# Optional page expansion for search_filings: None (off), 0 (full hit page), 1 (+/- 1 page).
PAGE_WINDOW = parse_page_window(os.environ.get("PAGE_WINDOW", ""))
# Optional answer rules appended to the agent system prompt: None (off) or a version ("v1").
ANSWER_RULES = parse_answer_rules(os.environ.get("ANSWER_RULES", ""))
EMBED_BACKEND = os.environ.get("EMBED_BACKEND", "fastembed")  # "hash" is for offline tests only
# Model providers (ADR 0012). The model name carries the provider as a prefix:
#   azure:<deployment>  OpenAI Responses API of an Azure OpenAI resource (default)
#   amd:<model>         Anthropic Messages API at AMD Radeon Cloud (ADR 0008)
# The prefix is kept in logs and results and removed before the API call.
AGENT_MODEL = os.environ.get("AGENT_MODEL", "azure:gpt-6-luna")
# Model that grades the answers of a run; empty means the agent model.
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "")
AMD_BASE_URL = os.environ.get("AMD_ANTHROPIC_BASE_URL", "https://developer.amd.com.cn/radeon/api")
PROVIDERS = ("azure", "amd")
MODEL_TIMEOUT_SECONDS = 120.0
MODEL_MAX_RETRIES = 4  # the SDKs retry 429 and 5xx with backoff and honor Retry-After
AMD_TEMPERATURE = 0.2  # AMD only; sent in the request body (the SDK has no argument)
MAX_TOOL_ROUNDS = 8


def provider_of(model: str) -> str:
    """Return the provider prefix of a model name. Raise ValueError if it is unknown."""
    provider, sep, _ = model.partition(":")
    if not sep or provider not in PROVIDERS:
        raise ValueError(f"Model {model!r} needs a provider prefix: one of {PROVIDERS}")
    return provider


def api_model_id(model: str) -> str:
    """Return the model id sent to the API: the model name without its provider prefix."""
    _, sep, rest = model.partition(":")
    return rest if sep else model


def _required(variable: str) -> str:
    value = os.environ.get(variable)
    if not value:
        raise RuntimeError(f"{variable} is not set. Add it to .env to run the agent.")
    return value


def provider_settings(provider: str) -> tuple[str, str]:
    """Return (base URL, API key) of a provider. Raise RuntimeError if one is missing."""
    if provider == "azure":
        return _required("AZURE_OPENAI_ENDPOINT"), _required("AZURE_OPENAI_API_KEY")
    if provider == "amd":
        return AMD_BASE_URL, _required("AMD_API_KEY")
    raise ValueError(f"Unknown provider {provider!r}")


def database_url() -> str:
    """Return DATABASE_URL. Raise RuntimeError if it is not set."""
    url = os.environ.get("DATABASE_URL")
    if not url:
        raise RuntimeError(
            "DATABASE_URL is not set. Copy .env.example to .env and add your connection string."
        )
    return url


def describe_database(url: str) -> str:
    """Name the database a URL points to, without the user name or password.

    For Neon this is the endpoint id, which identifies the branch, for example
    "ep-dawn-pond-behjjail (pooled), database neondb".
    """
    parts = urlsplit(url)
    host = parts.hostname or "unknown host"
    first = host.split(".")[0]
    pooled = first.endswith("-pooler")
    endpoint = first.removesuffix("-pooler") if "neon.tech" in host else host
    database = parts.path.lstrip("/") or "default"
    return f"{endpoint}{' (pooled)' if pooled else ''}, database {database}"
