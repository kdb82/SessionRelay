"""Shared setup for the tests that need Postgres (marked `db`)."""

import os

import psycopg
import pytest

# A separate database: these tests drop and recreate tables, so they must never touch the service's data.
ADMIN_DSN = os.environ.get("RELAY_TEST_ADMIN_URL", "postgresql://relay:relay@localhost:5432/relay")
DSN = os.environ.get("RELAY_TEST_DATABASE_URL", "postgresql://relay:relay@localhost:5432/relay_test")


@pytest.fixture(scope="session")
def test_database() -> str:
    """Creates the relay_test database if it is missing, and returns its address."""
    with psycopg.connect(ADMIN_DSN, autocommit=True) as db:
        if not db.execute("SELECT 1 FROM pg_database WHERE datname = 'relay_test'").fetchone():
            db.execute("CREATE DATABASE relay_test")
    return DSN
