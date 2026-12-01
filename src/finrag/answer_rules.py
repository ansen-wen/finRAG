"""Opt-in answer rules for the agent system prompt (ANSWER_RULES setting).

The rule text is frozen per version; a result file records which version was used.
"""

ANSWER_RULES_V1 = """Definitions and conventions:
a. If the filing reports the metric the question asks for (for example tangible book value
   per share, comparable sales growth, adjusted EPS), use the reported figure and name it.
b. If a metric has more than one common definition, state the definition you use and,
   when the inputs are available, give the value under the main alternative.
c. For profitability ratios, use figures attributable to the parent company, and total
   revenues (not only net sales) as the denominator, unless the question says otherwise.
d. For "performance", "improvement" or "best/worst" questions, compare changes or growth
   rates, not levels, unless the question asks about size.
e. When asked which segment, category or line item is highest or lowest, consider every
   line in the reported table, including corporate and other lines, and say which lines
   you included.
f. If a metric is not reported but its components are, compute it and show the inputs;
   do not refuse only because the metric is not stated directly.
g. Debt means short-term plus long-term borrowings unless the question specifies otherwise."""

RULE_VERSIONS: dict[str, str] = {"v1": ANSWER_RULES_V1}


def parse_answer_rules(raw: str) -> str | None:
    """Parse ANSWER_RULES: empty means off (None); a known version name is returned."""
    value = raw.strip()
    if not value:
        return None
    if value not in RULE_VERSIONS:
        allowed = ", ".join(sorted(RULE_VERSIONS))
        raise ValueError(f"Invalid ANSWER_RULES {raw!r}; expected empty or one of: {allowed}")
    return value
