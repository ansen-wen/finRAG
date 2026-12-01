"""Decide whether two PostgreSQL URLs point to the same database."""

from urllib.parse import urlsplit


def database_identity(url: str) -> tuple[str, str]:
    """Return (host, database name) for a PostgreSQL URL.

    Neon's pooled and direct hosts differ only by "-pooler" in the first label,
    so both forms of the same branch give the same identity.
    """
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    first, _, rest = host.partition(".")
    first = first.removesuffix("-pooler")
    host = f"{first}.{rest}" if rest else first
    return host, parts.path.lstrip("/")


def same_database(url: str, other_urls: list[str | None]) -> bool:
    """True if url points to the same database as any of other_urls."""
    target = database_identity(url)
    return any(other and database_identity(other) == target for other in other_urls)
