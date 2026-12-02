"""Bring drafts that were imported from a sheet up to date with a newer copy of that sheet.

The import refuses a stable key that already exists, so a sheet corrected after
it was imported cannot simply be uploaded again. This rewrites, in place, the
wording, objective, type, difficulty, expected points and sources of every row
of the sheet whose question is still an untouched draft: exactly one version,
status DRAFT, no review recorded. Anything else (submitted, reviewed, revised,
or not in the bank) is reported and left alone. The taxonomy mappings (skill,
field) follow the sheet too; the rubric is not changed.

    python scripts/ops/refresh_imported_drafts.py <sheet.xlsx>          # report only
    python scripts/ops/refresh_imported_drafts.py <sheet.xlsx> --apply  # write
"""
# ruff: noqa: E501

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sqlalchemy import text  # noqa: E402

from src.infrastructure.database import engine  # noqa: E402
from src.modules.question_bank.import_parser import parse_xlsx  # noqa: E402
from src.modules.question_bank.import_service import QuestionImportService  # noqa: E402
from src.modules.question_bank.schemas import clean_source_refs  # noqa: E402

_DRAFT = text(
    "SELECT v.id, v.status, v.canonical_text, v.objective, v.source_refs, "
    "(SELECT count(*) FROM interview_question_versions o WHERE o.question_id = q.id) AS versions, "
    "(SELECT count(*) FROM question_reviews r WHERE r.question_version_id = v.id) AS reviews, "
    "(SELECT coalesce(json_agg(json_build_array(p.importance, p.description) ORDER BY p.display_order), '[]') "
    " FROM expected_points p WHERE p.question_version_id = v.id) AS points, "
    "(SELECT coalesce(json_agg(json_build_array(m.purpose, m.concept_id) ORDER BY m.purpose, m.concept_id), '[]') "
    " FROM question_version_taxonomy_concepts m WHERE m.question_version_id = v.id) AS mappings "
    "FROM interview_questions q JOIN interview_question_versions v ON v.question_id = q.id "
    "WHERE q.stable_key = :key ORDER BY v.created_at DESC LIMIT 1"
)


async def refresh(sheet: Path, apply: bool) -> None:
    rows = parse_xlsx(sheet.read_bytes())
    invalid = [row.row_number for row in rows if row.errors]
    if invalid:
        raise SystemExit(f"Sheet has invalid rows: {invalid[:10]}")

    changed = unchanged = 0
    skipped: list[str] = []
    async with engine.begin() as db:
        for row in rows:
            payload = row.payload
            key = payload["stable_key"]
            current = (await db.execute(_DRAFT, {"key": key})).mappings().one_or_none()
            if current is None:
                skipped.append(f"{key}: not in the bank")
                continue
            if current["status"] != "DRAFT" or current["versions"] != 1 or current["reviews"]:
                skipped.append(f"{key}: no longer an untouched draft ({current['status']})")
                continue
            refs = clean_source_refs(payload.get("source_refs") or [])
            points = [[point["importance"], point["description"]] for point in payload["expected_points"]]
            stored_points = current["points"]
            if isinstance(stored_points, str):
                stored_points = json.loads(stored_points)
            mappings = sorted(
                [item.purpose, item.concept_id] for item in QuestionImportService._taxonomy_mappings(payload)
            )
            stored_mappings = current["mappings"]
            if isinstance(stored_mappings, str):
                stored_mappings = json.loads(stored_mappings)
            same = (
                current["canonical_text"] == payload["canonical_text"]
                and current["objective"] == payload["objective"]
                and list(current["source_refs"] or []) == refs
                and stored_points == points
                and stored_mappings == mappings
            )
            if same:
                unchanged += 1
                continue
            changed += 1
            if not apply:
                continue
            await db.execute(
                text(
                    "UPDATE interview_question_versions SET canonical_text = :text, objective = :objective, "
                    "question_type = :type, difficulty_band = :band, source_refs = CAST(:refs AS jsonb) "
                    "WHERE id = :id"
                ),
                {
                    "id": current["id"], "text": payload["canonical_text"], "objective": payload["objective"],
                    "type": payload["question_type"], "band": payload["difficulty_band"],
                    "refs": json.dumps(refs, ensure_ascii=False),
                },
            )
            if stored_mappings != mappings:
                await db.execute(
                    text("DELETE FROM question_version_taxonomy_concepts WHERE question_version_id = :id"),
                    {"id": current["id"]},
                )
                for purpose, concept_id in mappings:
                    await db.execute(
                        text(
                            "INSERT INTO question_version_taxonomy_concepts "
                            "(question_version_id, taxonomy_version, concept_id, purpose, relevance) "
                            "VALUES (:id, :version, :concept, :purpose, 1)"
                        ),
                        {
                            "id": current["id"], "version": payload["taxonomy_version"],
                            "concept": concept_id, "purpose": purpose,
                        },
                    )
            await db.execute(text("DELETE FROM expected_points WHERE question_version_id = :id"), {"id": current["id"]})
            for order, point in enumerate(payload["expected_points"]):
                await db.execute(
                    text(
                        "INSERT INTO expected_points "
                        "(id, question_version_id, stable_key, description, importance, display_order) "
                        "VALUES (:id, :version, :key, :description, :importance, :order)"
                    ),
                    {
                        "id": uuid4(), "version": current["id"], "key": point["stable_key"],
                        "description": point["description"], "importance": point["importance"], "order": order,
                    },
                )
    await engine.dispose()

    verb = "updated" if apply else "would update"
    print(f"{len(rows)} rows: {verb} {changed}, already current {unchanged}, skipped {len(skipped)}")
    for line in skipped:
        print("  skipped", line)


if __name__ == "__main__":
    arguments = [item for item in sys.argv[1:] if item != "--apply"]
    if len(arguments) != 1:
        raise SystemExit(__doc__)
    asyncio.run(refresh(Path(arguments[0]), "--apply" in sys.argv))
