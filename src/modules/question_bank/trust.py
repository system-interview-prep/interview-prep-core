"""How far a question version has been checked: its trust tier.

``APPROVED`` used to mean one thing, but the seeded bank is approved by
``system-approver`` -- nobody read those questions -- and it ranked equal to a
question a person checked. The tier separates the cases, and is derived from
data the bank already keeps, so there is no column to keep in sync:

====  ==========  ==========================================================
tier  name        condition
====  ==========  ==========================================================
0     generated   not approved yet (an AI draft still in review)
1     initial     approved, but no person vouched for it (seed, legacy)
2     reviewed    approved and a person vouched for it (see below)
3     calibrated  reviewed, answered often enough, and no open finding
====  ==========  ==========================================================

A person vouches for a version in one of two ways, both recorded as they
happened (no review row is ever fabricated):

* a ``question_reviews`` row with decision APPROVE by a reviewer that is not a
  ``system-`` actor (peer review, or a verification of the seeded bank);
* a ``question_approvals`` row by a non-system approver whose
  ``approval_kind`` is an expert attestation: the expert published or
  imported the question (``EXPERT_PUBLISH``, ``EXPERT_IMPORT``), approved an
  AI proposal (``AI_APPROVAL``) or a peer's submission (``PEER_APPROVAL``).

Expert attestation is a *person checked it*, not *data confirmed it*: tier 3
still needs the calibration sample. Tier 3 is not stored either: a new finding
from real interviews (``question_bank_suggestions``) drops the question back to
tier 2 until someone deals with it. The stored status ``CALIBRATED`` is
honoured as tier 3 for versions someone set by hand.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

SYSTEM_ACTOR_PREFIX = "system-"
VERIFICATION_REVIEW_TYPE = "VERIFICATION"
# Graded answers a version needs before its item statistics count as
# calibration. A working threshold, not a statistical one: with fewer answers
# the analysis itself marks the statistics as low-data.
CALIBRATION_MIN_SAMPLE = 20

GENERATED, INITIAL, REVIEWED, CALIBRATED = 0, 1, 2, 3
TIER_NAMES = {GENERATED: "generated", INITIAL: "initial", REVIEWED: "reviewed", CALIBRATED: "calibrated"}
TIER_BY_NAME = {name: tier for tier, name in TIER_NAMES.items()}

# Where a version came from (``interview_question_versions.provenance``).
PROVENANCE_EXPERT_AUTHORED = "EXPERT_AUTHORED"
PROVENANCE_EXPERT_IMPORT = "EXPERT_IMPORT"
PROVENANCE_AI_GENERATED = "AI_GENERATED"
PROVENANCE_SEED = "SEED"
PROVENANCE_LEGACY = "LEGACY"
PROVENANCES = (
    PROVENANCE_EXPERT_AUTHORED,
    PROVENANCE_EXPERT_IMPORT,
    PROVENANCE_AI_GENERATED,
    PROVENANCE_SEED,
    PROVENANCE_LEGACY,
)

# How a version entered the active bank (``question_approvals.approval_kind``).
APPROVAL_EXPERT_PUBLISH = "EXPERT_PUBLISH"
APPROVAL_EXPERT_IMPORT = "EXPERT_IMPORT"
APPROVAL_AI = "AI_APPROVAL"
APPROVAL_PEER = "PEER_APPROVAL"
APPROVAL_SEED = "SEED"
APPROVAL_LEGACY = "LEGACY"
# Kinds that count as a person vouching for the version.
EXPERT_ATTESTATION_KINDS = (APPROVAL_EXPERT_PUBLISH, APPROVAL_EXPERT_IMPORT, APPROVAL_AI, APPROVAL_PEER)

# What a person confirms before vouching for a question (an APPROVE review, an
# AI approval or a verification). The automatic gate only shows a generated
# question is not broken; these are the judgements it cannot make. Stored on
# the review, so a rejection keeps which of them failed.
REVIEW_CHECKLIST = ("answerable", "on_skill", "right_level", "discriminates", "rubric_fits")


def clean_checklist(checklist: Any) -> dict[str, bool]:
    """The known items of a submitted checklist; anything else is dropped."""
    source = checklist if isinstance(checklist, dict) else {}
    return {key: source[key] is True for key in REVIEW_CHECKLIST if key in source}


def unconfirmed_items(checklist: Any) -> list[str]:
    """Checklist items not ticked; a person cannot approve while any remain."""
    confirmed = clean_checklist(checklist)
    return [key for key in REVIEW_CHECKLIST if not confirmed.get(key)]


_PREFIX_LENGTH = len(SYSTEM_ACTOR_PREFIX)
_ATTESTATION_KINDS_SQL = ", ".join(f"'{kind}'" for kind in EXPERT_ATTESTATION_KINDS)


def human_attestation_sql(alias: str = "qv") -> str:
    """SQL predicate: a person vouched for the version aliased ``alias``."""
    human_review = (
        "EXISTS (SELECT 1 FROM question_reviews tr "
        f"WHERE tr.question_version_id = {alias}.id AND tr.decision = 'APPROVE' "
        f"AND left(tr.reviewer_id, {_PREFIX_LENGTH}) <> '{SYSTEM_ACTOR_PREFIX}')"
    )
    expert_attestation = (
        "EXISTS (SELECT 1 FROM question_approvals ta "
        f"WHERE ta.question_version_id = {alias}.id AND ta.approval_kind IN ({_ATTESTATION_KINDS_SQL}) "
        f"AND left(ta.approver_id, {_PREFIX_LENGTH}) <> '{SYSTEM_ACTOR_PREFIX}')"
    )
    return f"({human_review} OR {expert_attestation})"


def trust_tier_sql(alias: str = "qv") -> str:
    """SQL expression for the tier of the version row aliased ``alias``.

    ``alias`` is a code constant, never user input. No bound parameter is used,
    so the expression can be dropped into any query.
    """
    calibrated = (
        "EXISTS (SELECT 1 FROM question_calibrations tc "
        f"WHERE tc.question_version_id = {alias}.id AND tc.sample_size >= {CALIBRATION_MIN_SAMPLE}) "
        "AND NOT EXISTS (SELECT 1 FROM question_bank_suggestions ts "
        f"WHERE ts.question_id = {alias}.question_id AND ts.status = 'OPEN')"
    )
    return (
        "(CASE "
        f"WHEN {alias}.status NOT IN ('APPROVED', 'CALIBRATED') THEN {GENERATED} "
        f"WHEN NOT {human_attestation_sql(alias)} THEN {INITIAL} "
        f"WHEN {alias}.status = 'CALIBRATED' OR ({calibrated}) THEN {CALIBRATED} "
        f"ELSE {REVIEWED} END)"
    )


def tier_name(tier: Any) -> str:
    try:
        return TIER_NAMES[int(tier)]
    except (KeyError, TypeError, ValueError):
        return TIER_NAMES[GENERATED]


async def trust_tiers(db: AsyncSession, version_ids: list[str]) -> dict[str, str]:
    """Current tier name of each question version id that still exists."""
    ids = [str(item) for item in dict.fromkeys(version_ids) if item]
    if not ids:
        return {}
    rows = await db.execute(
        text(
            f"SELECT CAST(qv.id AS TEXT) AS id, {trust_tier_sql('qv')} AS trust_tier "
            "FROM interview_question_versions qv WHERE CAST(qv.id AS TEXT) = ANY(:ids)"
        ),
        {"ids": ids},
    )
    return {row["id"]: tier_name(row["trust_tier"]) for row in rows.mappings().all()}


def trust_summary(tiers: list[str]) -> dict[str, int]:
    """``{"total", "reviewed"}`` for a list of tier names: reviewed counts tier 2 and 3."""
    reviewed = sum(TIER_BY_NAME.get(name, GENERATED) >= REVIEWED for name in tiers)
    return {"total": len(tiers), "reviewed": reviewed}


__all__ = [
    "APPROVAL_AI",
    "APPROVAL_EXPERT_IMPORT",
    "APPROVAL_EXPERT_PUBLISH",
    "APPROVAL_LEGACY",
    "APPROVAL_PEER",
    "APPROVAL_SEED",
    "CALIBRATED",
    "CALIBRATION_MIN_SAMPLE",
    "EXPERT_ATTESTATION_KINDS",
    "GENERATED",
    "INITIAL",
    "PROVENANCES",
    "PROVENANCE_AI_GENERATED",
    "PROVENANCE_EXPERT_AUTHORED",
    "PROVENANCE_EXPERT_IMPORT",
    "PROVENANCE_LEGACY",
    "PROVENANCE_SEED",
    "REVIEWED",
    "SYSTEM_ACTOR_PREFIX",
    "TIER_BY_NAME",
    "TIER_NAMES",
    "VERIFICATION_REVIEW_TYPE",
    "human_attestation_sql",
    "tier_name",
    "trust_summary",
    "trust_tier_sql",
    "trust_tiers",
]
