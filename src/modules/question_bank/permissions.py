"""What the signed-in person may do with one question version, and why not.

The service and the router guards stay the authority (they re-check every
call). This read model lets the question page show only the buttons that will
work, with the reason when one is locked ("you wrote this question"), and
lets the list answer "what is waiting for me".

Roles (``src/core/roles.py``), per the expert-ownership plan (29/11):

* QUESTION_AUTHOR (interview expert): owns the content. Writes drafts, edits
  and publishes their own; imports; reviews, approves or rejects a version
  someone else submitted (AI proposals in particular); starts revisions;
  verifies the seeded bank; retires questions.
* ADMIN: reads the bank and its reports; never changes content. An ADMIN
  account gets ``admin_read_only`` on every content action, even when it also
  holds QUESTION_AUTHOR (content work needs a separate expert account).
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from src.core.roles import ADMIN, QUESTION_AUTHOR
from src.modules.question_bank.trust import INITIAL

EDITABLE_STATUSES = frozenset({"DRAFT", "NEEDS_REVISION"})
REVIEW_STATUSES = frozenset({"IN_REVIEW", "PILOT_READY"})
# Finished versions: a change starts a new revision.
REVISABLE_STATUSES = frozenset({"APPROVED", "CALIBRATED", "REJECTED"})
REVIEW_TYPES = ("CONTENT", "DIFFICULTY", "FAIRNESS")

# "My work" buckets of the question list.
WORK_BUCKETS = ("drafts", "changes", "review", "approve")

CONTENT_ACTIONS = ("edit", "submit", "publish", "review", "approve", "revise", "verify", "retire")


def _held(roles: Iterable[str]) -> set[str]:
    return {str(role).upper() for role in roles}


def is_admin(roles: Iterable[str]) -> bool:
    return ADMIN in _held(roles)


def is_expert(roles: Iterable[str]) -> bool:
    """An expert account: holds QUESTION_AUTHOR and is not an ADMIN account."""
    held = _held(roles)
    return QUESTION_AUTHOR in held and ADMIN not in held


def _allowed() -> dict[str, Any]:
    return {"allowed": True, "reason": None}


def _locked(reason: str) -> dict[str, Any]:
    return {"allowed": False, "reason": reason}


def version_actions(
    *,
    status: str,
    created_by: str | None,
    actor_id: str,
    roles: Iterable[str],
    has_rubric: bool,
    approve_reviews: int = 0,
    trust_tier: int | None = None,
    retired: bool = False,
) -> dict[str, dict[str, Any]]:
    """One entry per action: ``{"allowed": bool, "reason": code | None}``.

    Reason codes: ``no_role``, ``admin_read_only``, ``not_author``,
    ``own_question``, ``not_editable``, ``not_in_review``, ``needs_rubric``,
    ``not_finished``, ``not_approved``, ``already_reviewed``, ``retired``.
    ``approve_reviews`` is kept for callers that still send it; approval no
    longer waits for a prior APPROVE review.
    """
    del approve_reviews
    roles = list(roles)
    status = str(status or "").upper()
    own = bool(created_by) and str(created_by) == str(actor_id)
    if is_admin(roles):
        return {action: _locked("admin_read_only") for action in CONTENT_ACTIONS}
    if not is_expert(roles):
        return {action: _locked("no_role") for action in CONTENT_ACTIONS}

    def author_action(*, needs_rubric: bool) -> dict[str, Any]:
        if status not in EDITABLE_STATUSES:
            return _locked("not_editable")
        if not own:
            return _locked("not_author")
        if needs_rubric and not has_rubric:
            return _locked("needs_rubric")
        return _allowed()

    if status not in REVIEW_STATUSES:
        review = approve = _locked("not_in_review")
    elif own:
        review = approve = _locked("own_question")
    else:
        review = approve = _allowed()

    revise = _allowed() if status in REVISABLE_STATUSES else _locked("not_finished")

    if status not in {"APPROVED", "CALIBRATED"}:
        verify = _locked("not_approved")
    elif trust_tier != INITIAL:
        verify = _locked("already_reviewed")
    elif own:
        verify = _locked("own_question")
    else:
        verify = _allowed()

    if retired:
        retire = _locked("retired")
    elif status not in {"APPROVED", "CALIBRATED"}:
        retire = _locked("not_approved")
    else:
        retire = _allowed()

    return {
        "edit": author_action(needs_rubric=False),
        "submit": author_action(needs_rubric=True),
        # The expert publishes their own draft straight into the active bank.
        "publish": author_action(needs_rubric=True),
        "review": review,
        "approve": approve,
        "revise": revise,
        "verify": verify,
        "retire": retire,
    }


def work_filter(bucket: str | None) -> str | None:
    """SQL condition (on ``qv``, with ``:me``) for a "my work" bucket; None for no filter."""
    if bucket == "drafts":
        return "qv.created_by = :me AND qv.status = 'DRAFT'"
    if bucket == "changes":
        return "qv.created_by = :me AND qv.status = 'NEEDS_REVISION'"
    if bucket == "review":
        return (
            "qv.status IN ('IN_REVIEW', 'PILOT_READY') AND qv.created_by <> :me "
            "AND NOT EXISTS (SELECT 1 FROM question_reviews r "
            "WHERE r.question_version_id = qv.id AND r.reviewer_id = :me)"
        )
    if bucket == "approve":
        # Everything waiting for an expert decision that is not the person's own.
        return "qv.status IN ('IN_REVIEW', 'PILOT_READY') AND qv.created_by <> :me"
    return None


def work_buckets_for(roles: Iterable[str]) -> list[str]:
    """The buckets that make sense for these roles (an admin has no content queue)."""
    if is_expert(roles):
        return ["drafts", "changes", "review", "approve"]
    return []
