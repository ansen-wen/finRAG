"""Contextual retrieval: a short generated description added to each chunk before embedding.

A model reads the page that holds the chunk and writes one or two sentences that place the
chunk in its filing (company, filing, section or table, topic). The sentences are added
after the chunk's context line, and the chunk is embedded again. The chunk text and the
chunk boundaries do not change. Pure functions here; model and database calls are in
scripts/contextualize.py.
"""

import re
from collections.abc import Callable

from .llm import has_foreign_script

PROMPT_VERSION = "page-context v1"
MAX_CONTEXT_TOKENS = 80  # the chunk is at most 350 tokens with its context line (ADR 0007)
PAGE_CHAR_LIMIT = 12_000  # characters of page text given to the model

SYSTEM_PROMPT = (
    "You write a short context for a passage taken from a company filing, so that the "
    "passage can be found by a search engine. You get the filing name, the full text of "
    "the page that holds the passage, and the passage. Reply with one or two sentences, "
    "at most 50 words, that state the company, the filing, the section or table the "
    "passage belongs to, and what the passage covers. Use only the page text. Do not "
    "copy numbers. Reply with the sentences only."
)


class ContextError(ValueError):
    """A generated context cannot be used."""


def user_prompt(context_line: str, page_text: str, chunk_text: str) -> str:
    """Return the user message: filing line, page text (truncated) and the passage."""
    page = page_text[:PAGE_CHAR_LIMIT]
    return (
        f"Filing: {context_line}\n\n<page>\n{page}\n</page>\n\n<passage>\n{chunk_text}\n</passage>"
    )


def clean_context(reply: str, count_tokens: Callable[[str], int]) -> str:
    """Return the reply on one line; raise ContextError if it is empty, too long or not English."""
    text = re.sub(r"\s+", " ", reply).strip()
    if not text:
        raise ContextError("empty context")
    if has_foreign_script(text):
        raise ContextError("context contains Chinese, Japanese or Korean characters")
    tokens = count_tokens(text)
    if tokens > MAX_CONTEXT_TOKENS:
        raise ContextError(f"context has {tokens} tokens; the limit is {MAX_CONTEXT_TOKENS}")
    return text


def combined_context(context_line: str, generated: str) -> str:
    """Return the stored context: the original context line, then the generated sentences."""
    return f"{context_line}\n{generated}"
