"""Dagster resources for finRAG."""

import os

import dagster as dg

from finrag.config import database_url, describe_database
from finrag.orchestration.target import ALLOWED_TARGET, target_problem

PROTECTED_VARIABLES = ("PRODUCTION_DATABASE_URL", "TEST_DATABASE_URL")


class FinragDatabase(dg.ConfigurableResource["FinragDatabase"]):
    """Database target for Dagster runs; refuses production and test."""

    target: str = ALLOWED_TARGET

    def check_target(self) -> str:
        """Raise RuntimeError if the target is unsafe; return the database description."""
        url = database_url()
        protected = [os.environ.get(name) for name in PROTECTED_VARIABLES]
        problem = target_problem(self.target, url, protected)
        if problem:
            raise RuntimeError(problem)
        return describe_database(url)
