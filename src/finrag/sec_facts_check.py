"""Pure verification helpers comparing loaded SEC XBRL facts with FinanceBench answers.

Labels are used only for scoring loaded facts and are never written to the database (ADR 0010).
"""

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

__all__ = [
    "BILLIONS",
    "FACT_CHECKS",
    "MILLIONS",
    "TOLERANCE",
    "FactCheck",
    "parse_answer",
    "within_tolerance",
]


@dataclass(frozen=True)
class FactCheck:
    """A FinanceBench question whose answer is a sum of stored facts, used to check loading.

    terms are (concept, sign) pairs; scale converts USD to the unit of the answer.
    """

    question_id: str
    company: str
    fiscal_year: int
    terms: tuple[tuple[str, int], ...]
    scale: Decimal


MILLIONS = Decimal(1_000_000)
BILLIONS = Decimal(1_000_000_000)
TOLERANCE = Decimal("0.01")  # FinanceBench answers are rounded; allow 1 percent

FACT_CHECKS: tuple[FactCheck, ...] = (
    FactCheck("financebench_id_03029", "3M", 2018, (("capex", 1),), MILLIONS),
    FactCheck("financebench_id_04672", "3M", 2018, (("ppe_net", 1),), BILLIONS),
    FactCheck("financebench_id_04417", "Best Buy", 2019, (("inventory", 1),), MILLIONS),
    FactCheck("financebench_id_04980", "PepsiCo", 2021, (("capex", 1),), BILLIONS),
    FactCheck(
        "financebench_id_03620",
        "PepsiCo",
        2022,
        (("operating_income", 1), ("depreciation_amortization", 1), ("capex", -1)),
        MILLIONS,
    ),
)


def parse_answer(text: str) -> Decimal:
    """Parse a FinanceBench numeric answer such as '$1577.00' or '$4.60'."""
    cleaned = text.strip().removeprefix("$").replace(",", "")
    try:
        return Decimal(cleaned)
    except InvalidOperation as exc:
        raise ValueError(f"not a plain number: {text!r}") from exc


def within_tolerance(computed: Decimal, expected: Decimal) -> bool:
    """True when computed is within TOLERANCE of expected (relative)."""
    if expected == 0:
        return computed == 0
    return abs(computed - expected) / abs(expected) <= TOLERANCE
