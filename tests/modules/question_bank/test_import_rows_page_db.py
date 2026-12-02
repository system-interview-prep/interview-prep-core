"""The staged-row list is paged and filtered on the server (PostgreSQL, rolled back)."""
import io
import os
import uuid

import pytest
from fastapi import UploadFile
from openpyxl import load_workbook
from sqlalchemy.ext.asyncio import AsyncSession

from src.infrastructure.database import engine
from src.modules.question_bank.import_parser import QUESTIONS_SHEET, TEMPLATE_COLUMNS, xlsx_template

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_DB_INTEGRATION_TESTS") != "1",
    reason="PostgreSQL integration database is not enabled",
)


@pytest.fixture(autouse=True)
async def _fresh_pool():
    await engine.dispose()
    yield
    await engine.dispose()


def _sheet(rows: list[dict]) -> bytes:
    workbook = load_workbook(io.BytesIO(xlsx_template()))
    sheet = workbook[QUESTIONS_SHEET]
    for row in rows:
        sheet.append([row.get(column) for column in TEMPLATE_COLUMNS])
    stream = io.BytesIO()
    workbook.save(stream)
    return stream.getvalue()


@pytest.mark.asyncio
async def test_rows_page_returns_light_items_and_counts() -> None:
    from src.modules.question_bank.import_service import QuestionImportService

    key = uuid.uuid4().hex[:8]
    base = {
        "canonical_locale": "vi-VN", "objective": "o", "question_type": "technical",
        "difficulty_band": "intermediate", "primary_competency_id": "skill-python",
    }
    rows = [
        {**base, "stable_key": f"page-{key}-1", "canonical_text": "Câu một"},
        {**base, "stable_key": f"page-{key}-2", "canonical_text": "Câu hai"},
        {**base, "stable_key": f"page-{key}-3", "canonical_text": ""},  # REQUIRED error
    ]
    async with engine.connect() as connection:
        transaction = await connection.begin()
        try:
            db = AsyncSession(bind=connection, expire_on_commit=False)
            service = QuestionImportService(db)
            upload = UploadFile(io.BytesIO(_sheet(rows)), filename="p.xlsx")
            run = await service.create_csv_import(upload, "expert-1")

            items, total, counts = await service.rows_page(run.id, page=1, page_size=2, status=None)
            assert total == 3 and counts == {"VALID": 2, "ERROR": 1}
            assert [item["rowNumber"] for item in items] == [2, 3]
            assert items[0]["stableKey"] == f"page-{key}-1"
            assert items[0]["canonicalText"] == "Câu một"
            assert "payload" not in items[0]

            errors, total_errors, _ = await service.rows_page(run.id, page=1, page_size=20, status="ERROR")
            assert total_errors == 1 and errors[0]["status"] == "ERROR"
            assert any(e["field"] == "canonical_text" for e in errors[0]["errors"])
        finally:
            await transaction.rollback()
