"""Rule for which database a Dagster run may write to."""

from finrag.db_identity import same_database

ALLOWED_TARGET = "development"


def target_problem(target: str, url: str, protected: list[str | None]) -> str | None:
    """Return an error message if Dagster must not write to this database, else None.

    Dagster runs write only to the development branch. Production loads stay manual
    (scripts with an explicit --target), and the test branch holds synthetic data only.
    """
    if target != ALLOWED_TARGET:
        return f"Dagster runs may write only to '{ALLOWED_TARGET}', not '{target}'."
    if same_database(url, protected):
        return (
            "DATABASE_URL points to a protected database (production or test). "
            "Check for an exported DATABASE_URL that overrides .env."
        )
    return None
