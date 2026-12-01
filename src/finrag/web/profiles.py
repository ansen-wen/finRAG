"""Demo user profiles of the local console. Pure logic, no database or network calls.

Each profile maps to a Principal, so the role filters and row-level security of ADR 0017
apply to every question asked in the console.
"""

import os
from dataclasses import dataclass

from ..access import Principal

DEFAULT_ALLOWLIST = "3M"  # companies the "restricted" profile may read, separated by ";"


@dataclass(frozen=True)
class Profile:
    """A selectable console profile: its name, a short description and its Principal."""

    name: str
    description: str
    principal: Principal


def _allowlist(raw: str) -> frozenset[str]:
    companies = frozenset(part for p in raw.split(";") if (part := p.strip()))
    if not companies:
        raise ValueError("FINRAG_CONSOLE_ALLOWLIST must name at least one company.")
    return companies


def build_profiles(allowlist: str | None = None) -> dict[str, Profile]:
    """Return the console profiles by name.

    allowlist sets the companies of the "restricted" profile ("A;B"); by default it is read
    from FINRAG_CONSOLE_ALLOWLIST, else DEFAULT_ALLOWLIST.
    """
    raw = allowlist if allowlist is not None else os.environ.get("FINRAG_CONSOLE_ALLOWLIST")
    companies = _allowlist(raw or DEFAULT_ALLOWLIST)
    shown = ", ".join(sorted(companies))
    profiles = [
        Profile("public", "Public filings only", Principal("console-public", "public")),
        Profile("analyst", "Public and internal filings", Principal("console-analyst", "analyst")),
        Profile(
            "restricted",
            f"Analyst limited to: {shown}",
            Principal("console-restricted", "analyst", allowed_companies=companies),
        ),
        Profile("admin", "All filings and the review queue", Principal("console-admin", "admin")),
    ]
    return {p.name: p for p in profiles}
