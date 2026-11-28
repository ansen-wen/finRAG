"""SEC XBRL company facts public API (ADR 0010).

Responsibilities are split across three focused modules:
- sec_facts_selection: pure XBRL companyfacts parsing, current-period selection and manifests;
- sec_facts_io: SEC HTTP User-Agent configuration and PostgreSQL loading;
- sec_facts_check: pure FinanceBench answer verification helpers.
"""

from .sec_facts_check import (
    BILLIONS,
    FACT_CHECKS,
    MILLIONS,
    TOLERANCE,
    FactCheck,
    parse_answer,
    within_tolerance,
)
from .sec_facts_io import Fetcher, load_annual_filing, sec_user_agent, sync_aliases
from .sec_facts_selection import (
    ANNUAL_DAYS,
    ANNUAL_FORM,
    ANNUAL_PERIOD,
    API_URL,
    COMPANIES,
    CONCEPT_NAMES,
    CONCEPTS,
    FILING_PREFIX,
    SELECTION_VERSION,
    TAXONOMY,
    AnnualFiling,
    ConceptMap,
    Entry,
    Fact,
    Record,
    SecCompany,
    SnapshotError,
    build_manifest,
    check_entity,
    company_by_name,
    concepts_digest,
    edgar_url,
    filing_id,
    filing_row,
    fiscal_year_of,
    is_annual,
    is_current,
    manifest_entry,
    select_annual_facts,
)

__all__ = [
    "ANNUAL_DAYS",
    "ANNUAL_FORM",
    "ANNUAL_PERIOD",
    "API_URL",
    "BILLIONS",
    "COMPANIES",
    "CONCEPTS",
    "CONCEPT_NAMES",
    "FACT_CHECKS",
    "FILING_PREFIX",
    "MILLIONS",
    "SELECTION_VERSION",
    "TAXONOMY",
    "TOLERANCE",
    "AnnualFiling",
    "ConceptMap",
    "Entry",
    "Fact",
    "FactCheck",
    "Fetcher",
    "Record",
    "SecCompany",
    "SnapshotError",
    "build_manifest",
    "check_entity",
    "company_by_name",
    "concepts_digest",
    "edgar_url",
    "filing_id",
    "filing_row",
    "fiscal_year_of",
    "is_annual",
    "is_current",
    "load_annual_filing",
    "manifest_entry",
    "parse_answer",
    "pipeline_version",
    "sec_user_agent",
    "select_annual_facts",
    "sync_aliases",
    "within_tolerance",
]


def pipeline_version(concepts: ConceptMap | None = None) -> str:
    """Describe everything that changes the stored facts."""
    active = CONCEPTS if concepts is None else concepts
    return f"sec companyfacts {SELECTION_VERSION}; concepts {concepts_digest(active)}"
