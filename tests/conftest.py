"""Shared fixtures. Integration fixtures use a throwaway database, never the dev data."""

from collections.abc import Callable, Iterator
from pathlib import Path

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo

from app.config import get_settings

TEST_DB_NAME = "grounded_docs_test"


def write_pdf(path: Path, pages: list[str]) -> Path:
    """Write a simple text PDF with one string per page (empty string = blank page)."""
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas

    pdf = canvas.Canvas(str(path), pagesize=A4)
    for text in pages:
        y = 800
        for line in text.split("\n"):
            pdf.drawString(50, y, line)
            y -= 14
        pdf.showPage()
    pdf.save()
    return path


@pytest.fixture
def make_pdf(tmp_path: Path) -> Callable[..., Path]:
    """Factory fixture: make_pdf(["page 1 text", "page 2 text"], name="x.pdf") -> path."""

    def _make(pages: list[str], name: str = "sample.pdf") -> Path:
        return write_pdf(tmp_path / name, pages)

    return _make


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
