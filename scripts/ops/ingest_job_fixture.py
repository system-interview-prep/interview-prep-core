"""Ingest a file of collected TopCV postings through the external-job ingestion path.

The file has the shape of src/seeds/data/topcv_it_jobs.json (see
DOC_AND_PLAN/tools/collect_topcv_jobs.py). Postings go in under the same source
as the seeded sample jobs, so a posting that is already there is updated rather
than duplicated.

    python scripts/ops/ingest_job_fixture.py <jobs.json>          # parse and report only
    python scripts/ops/ingest_job_fixture.py <jobs.json> --apply  # write
"""

from __future__ import annotations

import asyncio
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.infrastructure.database import SessionFactory, engine  # noqa: E402
from src.modules.job_descriptions.ingestion.models import (  # noqa: E402
    ExternalJobCandidate,
    IngestionConfig,
)
from src.modules.job_descriptions.ingestion.repository import JobIngestionRepository  # noqa: E402
from src.modules.job_descriptions.ingestion.service import JobIngestionService  # noqa: E402
from src.modules.job_descriptions.parsing.deterministic import (  # noqa: E402
    DeterministicJobDescriptionParser,
)
from src.modules.taxonomy.facade import load_active_skill_taxonomy  # noqa: E402
from src.seeds.job_description_seed import _BOARD_TOKEN, _SOURCE_TYPE  # noqa: E402


def candidates(path: Path) -> list[ExternalJobCandidate]:
    jobs = json.loads(path.read_text(encoding="utf-8"))["jobs"]
    return [
        ExternalJobCandidate(
            external_job_id=job["external_job_id"],
            title=job["title"],
            company_name=job["company_name"],
            company_logo_url=job["company_logo_url"],
            location=job["location"],
            raw_html=job["raw_html"],
            source_type=_SOURCE_TYPE,
            source_key=f"tenant:{_BOARD_TOKEN}",
            source_name="TopCV",
            source_url=job["source_url"],
            apply_url=job["source_url"],
            posted_at=datetime.fromisoformat(job["posted_at"]).replace(tzinfo=UTC),
        )
        for job in jobs
    ]


async def ingest(path: Path, apply: bool) -> None:
    config = IngestionConfig(board_token=_BOARD_TOKEN, company_name="TopCV", source_type=_SOURCE_TYPE)
    async with SessionFactory() as session:
        taxonomy = await load_active_skill_taxonomy(session)
        parser = DeterministicJobDescriptionParser(taxonomy.skills, taxonomy.version)
        service = JobIngestionService(JobIngestionRepository(session), parser=parser)
        summary = await service.ingest_candidates(config, candidates(path))
        if apply:
            await session.commit()
        else:
            await session.rollback()
    await engine.dispose()
    print(("Ingested: " if apply else "Dry run, nothing written: ") + json.dumps(summary.metrics))


if __name__ == "__main__":
    arguments = [item for item in sys.argv[1:] if item != "--apply"]
    if len(arguments) != 1:
        raise SystemExit(__doc__)
    asyncio.run(ingest(Path(arguments[0]), "--apply" in sys.argv))
