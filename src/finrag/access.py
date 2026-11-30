"""Role-based access control and company allowlist helpers (ADR 0017).

Pure logic with no database or network calls.
"""

import json
import os
from dataclasses import dataclass
from typing import Any

from .query_filters import parse_company

ACCESS_TIERS: tuple[str, ...] = ("public", "internal", "restricted")
ROLE_TIERS: dict[str, tuple[str, ...]] = {
    "public": ("public",),
    "analyst": ("public", "internal"),
    "reviewer": ACCESS_TIERS,
    "admin": ACCESS_TIERS,
}
REVIEW_ROLES: frozenset[str] = frozenset({"reviewer", "admin"})


def canonical_company_key(name: str) -> str:
    """Return the normalized lowercase company key used for allowlist matching."""
    stripped = name.strip()
    if not stripped:
        raise ValueError("Company name in allowlist cannot be empty.")
    return (parse_company(stripped) or stripped).lower()


@dataclass(frozen=True)
class Principal:
    """Caller identity, role, and optional company allowlist."""

    user_id: str = "anonymous"
    role: str = "public"
    allowed_companies: frozenset[str] | None = None

    def __post_init__(self) -> None:
        uid = self.user_id.strip()
        if not uid:
            raise ValueError("Principal user_id cannot be empty.")
        if self.role not in ROLE_TIERS:
            raise ValueError(f"Unknown role {self.role!r}; expected one of {sorted(ROLE_TIERS)}")
        object.__setattr__(self, "user_id", uid)
        if self.allowed_companies is not None:
            normalized = frozenset(canonical_company_key(c) for c in self.allowed_companies)
            object.__setattr__(self, "allowed_companies", normalized)

    def tiers(self) -> list[str]:
        """Return the document access tiers visible to this principal."""
        return list(ROLE_TIERS[self.role])

    def can_review(self) -> bool:
        """True when this principal may inspect and decide review_queue items."""
        return self.role in REVIEW_ROLES


PUBLIC_PRINCIPAL = Principal("anonymous", "public")
ADMIN_PRINCIPAL = Principal("system", "admin")


def require_reviewer(principal: Principal) -> None:
    """Raise PermissionError if principal cannot access the review queue."""
    if not principal.can_review():
        raise PermissionError(
            f"Role {principal.role!r} cannot access review_queue; requires reviewer or admin."
        )


def sql_access_params(principal: Principal | None = None) -> dict[str, Any]:
    """Return fixed parameterized SQL filter values for principal (defaults to public)."""
    active = principal or PUBLIC_PRINCIPAL
    restricted = active.allowed_companies is not None
    companies = sorted(active.allowed_companies) if active.allowed_companies is not None else []
    return {
        "tiers": active.tiers(),
        "company_restricted": restricted,
        "allowed_companies": companies,
    }


def rls_settings(principal: Principal | None = None) -> tuple[str, str, str]:
    """Return (tiers_csv, company_scope, companies_json) for PostgreSQL RLS GUCs."""
    active = principal or PUBLIC_PRINCIPAL
    tiers_csv = ",".join(active.tiers())
    if active.allowed_companies is None:
        return tiers_csv, "all", "[]"
    return tiers_csv, "allowlist", json.dumps(sorted(active.allowed_companies))


def principal_from_env() -> Principal:
    """Build a Principal from FINRAG_USER, FINRAG_ROLE, and FINRAG_ALLOWED_COMPANIES."""
    user_id = os.environ.get("FINRAG_USER", "cli").strip() or "cli"
    role = os.environ.get("FINRAG_ROLE", "public").strip() or "public"
    raw_companies = os.environ.get("FINRAG_ALLOWED_COMPANIES", "").strip()
    allowed = (
        frozenset(part for p in raw_companies.split(";") if (part := p.strip()))
        if raw_companies
        else None
    )
    return Principal(user_id=user_id, role=role, allowed_companies=allowed)
