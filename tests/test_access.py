"""Offline unit tests for finrag.access."""

import json

import pytest

from finrag.access import (
    ACCESS_TIERS,
    ADMIN_PRINCIPAL,
    PUBLIC_PRINCIPAL,
    Principal,
    canonical_company_key,
    principal_from_env,
    require_reviewer,
    rls_settings,
    sql_access_params,
)


def test_role_tiers_and_review_permissions():
    assert PUBLIC_PRINCIPAL.tiers() == ["public"]
    assert not PUBLIC_PRINCIPAL.can_review()

    analyst = Principal("alice", "analyst")
    assert analyst.tiers() == ["public", "internal"]
    assert not analyst.can_review()

    reviewer = Principal("bob", "reviewer")
    assert tuple(reviewer.tiers()) == ACCESS_TIERS
    assert reviewer.can_review()

    assert tuple(ADMIN_PRINCIPAL.tiers()) == ACCESS_TIERS
    assert ADMIN_PRINCIPAL.can_review()


def test_principal_validation_and_require_reviewer():
    with pytest.raises(ValueError, match="user_id"):
        Principal("   ", "public")
    with pytest.raises(ValueError, match="Unknown role"):
        Principal("alice", "superuser")
    with pytest.raises(ValueError, match="empty"):
        canonical_company_key("  ")
    with pytest.raises(PermissionError, match="reviewer or admin"):
        require_reviewer(Principal("alice", "analyst"))
    require_reviewer(Principal("bob", "reviewer"))


def test_company_allowlist_normalization_and_empty_set():
    p = Principal("alice", "analyst", frozenset({"JPM", "Block, Inc.", "CustomCo"}))
    assert p.allowed_companies == frozenset({"jpmorgan", "block", "customco"})

    params = sql_access_params(p)
    assert params == {
        "tiers": ["public", "internal"],
        "company_restricted": True,
        "allowed_companies": ["block", "customco", "jpmorgan"],
    }
    tiers_csv, scope, companies_json = rls_settings(p)
    assert tiers_csv == "public,internal"
    assert scope == "allowlist"
    assert json.loads(companies_json) == ["block", "customco", "jpmorgan"]

    empty = Principal("alice", "analyst", frozenset())
    assert sql_access_params(empty)["company_restricted"] is True
    assert sql_access_params(empty)["allowed_companies"] == []
    assert rls_settings(empty)[1:] == ("allowlist", "[]")


def test_unrestricted_principal_params_and_env(monkeypatch):
    assert sql_access_params(None) == {
        "tiers": ["public"],
        "company_restricted": False,
        "allowed_companies": [],
    }
    assert rls_settings(None) == ("public", "all", "[]")

    monkeypatch.setenv("FINRAG_USER", "rev1")
    monkeypatch.setenv("FINRAG_ROLE", "reviewer")
    monkeypatch.setenv("FINRAG_ALLOWED_COMPANIES", "Block, Inc.; Pepsi")
    env_p = principal_from_env()
    assert env_p.user_id == "rev1"
    assert env_p.role == "reviewer"
    assert env_p.allowed_companies == frozenset({"block", "pepsico"})

    monkeypatch.delenv("FINRAG_ALLOWED_COMPANIES", raising=False)
    monkeypatch.delenv("FINRAG_USER", raising=False)
    monkeypatch.delenv("FINRAG_ROLE", raising=False)
    default_p = principal_from_env()
    assert (default_p.user_id, default_p.role, default_p.allowed_companies) == (
        "cli",
        "public",
        None,
    )
