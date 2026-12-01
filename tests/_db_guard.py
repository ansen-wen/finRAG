"""Guards that keep the database tests away from development and production data.

The database tests insert and delete rows. They must run only against a database
that holds synthetic data (see ADR 0005).
"""

from finrag.db_identity import database_identity, same_database

__all__ = ["database_identity", "real_data_problem", "same_database"]

SYNTHETIC_PREFIX = "TEST-"
REAL_FILINGS_QUERY = "select count(*) as n from filings where filing_id not like %s"


def real_data_problem(real_filings: int) -> str | None:
    """Return an error message if the test database holds non-synthetic filings."""
    if real_filings > 0:
        return (
            f"The test database holds {real_filings} filing(s) whose id does not start with "
            f"'{SYNTHETIC_PREFIX}'. Point TEST_DATABASE_URL at the Neon 'test' branch."
        )
    return None
