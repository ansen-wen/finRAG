"""Tests for the console's demo profiles."""

import pytest

from finrag.web.profiles import DEFAULT_ALLOWLIST, build_profiles


def test_profiles_map_to_principals():
    profiles = build_profiles("SampleCo")
    assert list(profiles) == ["public", "analyst", "restricted", "admin"]
    assert profiles["public"].principal.role == "public"
    assert profiles["admin"].principal.can_review()
    restricted = profiles["restricted"].principal
    assert restricted.role == "analyst"
    assert restricted.allowed_companies == frozenset({"sampleco"})
    assert profiles["analyst"].principal.allowed_companies is None


def test_allowlist_comes_from_the_environment(monkeypatch):
    monkeypatch.setenv("FINRAG_CONSOLE_ALLOWLIST", "SampleCo; Other Inc")
    profiles = build_profiles()
    assert "Other Inc, SampleCo" in profiles["restricted"].description


def test_default_allowlist(monkeypatch):
    monkeypatch.delenv("FINRAG_CONSOLE_ALLOWLIST", raising=False)
    assert DEFAULT_ALLOWLIST in build_profiles()["restricted"].description


def test_empty_allowlist_is_rejected():
    with pytest.raises(ValueError, match="at least one company"):
        build_profiles(" ; ")
