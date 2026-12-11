"""Shared fixtures. Integration fixtures use a throwaway database, never the dev data."""

from collections.abc import Iterator

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo

from app.config import get_settings

TEST_DB_NAME = "grounded_docs_test"


@pytest.fixture
def test_database_url() -> Iterator[str]:
    """Create an empty test database next to the configured one and drop it afterwards."""
    base_url = get_settings().database_url
    try:
        admin = psycopg.connect(base_url, autocommit=True, connect_timeout=3)
    except psycopg.OperationalError as exc:
        pytest.skip(f"Postgres not reachable ({exc}). Start it with `docker compose up -d db`.")

    drop = sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(TEST_DB_NAME))
    create = sql.SQL("CREATE DATABASE {}").format(sql.Identifier(TEST_DB_NAME))
    with admin:
        admin.execute(drop)
        admin.execute(create)
        try:
            yield make_conninfo(base_url, dbname=TEST_DB_NAME)
        finally:
            admin.execute(drop)
