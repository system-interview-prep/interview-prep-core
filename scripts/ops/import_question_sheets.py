"""Import Question Bank sheets from the command line, exactly as the admin page does.

Each sheet goes through the same service as "Nhập câu hỏi từ tệp": it is staged,
validated and committed as DRAFT questions owned by ``--actor``. One sheet is one
transaction, so a sheet either lands completely or not at all. A sheet whose
stable keys already exist is refused by the service and reported.

    python scripts/ops/import_question_sheets.py --actor <user id> a.xlsx b.xlsx            # validate only
    python scripts/ops/import_question_sheets.py --actor <user id> a.xlsx b.xlsx --apply    # import
"""
# ruff: noqa: E501

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi import HTTPException  # noqa: E402

from src.infrastructure.database import SessionFactory, engine  # noqa: E402
from src.modules.question_bank.import_service import QuestionImportService  # noqa: E402


class _Upload:
    def __init__(self, path: Path) -> None:
        self.filename = path.name
        self._content = path.read_bytes()

    async def read(self, size: int = -1) -> bytes:
        return self._content[:size] if size >= 0 else self._content


async def import_sheets(paths: list[Path], actor: str, apply: bool) -> None:
    total = 0
    for path in paths:
        async with SessionFactory() as db:
            service = QuestionImportService(db)
            try:
                run = await service.create_csv_import(_Upload(path), actor)
                rows = await service.rows(run.id)
                invalid = [row.row_number for row in rows if row.status != "VALID"]
                if invalid:
                    print(f"{path.name}: {len(invalid)} invalid rows, first {invalid[:5]}; nothing imported")
                    await db.rollback()
                    continue
                committed = await service.commit(run.id, actor, f"cli-{uuid4().hex}")
            except HTTPException as exc:
                await db.rollback()
                print(f"{path.name}: refused ({exc.status_code}) {str(exc.detail)[:300]}")
                continue
            if apply:
                await db.commit()
                total += len(committed)
                print(f"{path.name}: imported {len(committed)} draft questions")
            else:
                await db.rollback()
                print(f"{path.name}: {len(committed)} questions would be imported")
    await engine.dispose()
    print(f"Total imported: {total}" if apply else "Dry run: nothing was written")


if __name__ == "__main__":
    arguments = [item for item in sys.argv[1:] if item != "--apply"]
    if "--actor" not in arguments or len(arguments) < 3:
        raise SystemExit(__doc__)
    actor_id = arguments[arguments.index("--actor") + 1]
    sheets = [Path(item) for item in arguments if item not in ("--actor", actor_id)]
    asyncio.run(import_sheets(sheets, actor_id, "--apply" in sys.argv))
