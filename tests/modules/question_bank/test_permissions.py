"""Who may do what with a question version, and the reason shown when not.

Expert-ownership plan (29/11): the interview expert owns the content; an admin
account reads only, even when it also holds QUESTION_AUTHOR.
"""

from src.modules.question_bank.permissions import (
    CONTENT_ACTIONS,
    is_expert,
    version_actions,
    work_buckets_for,
    work_filter,
)


def _actions(status="DRAFT", created_by="me", roles=("QUESTION_AUTHOR",), rubric=True, retired=False):
    return version_actions(
        status=status,
        created_by=created_by,
        actor_id="me",
        roles=roles,
        has_rubric=rubric,
        retired=retired,
    )


def test_expert_edits_submits_and_publishes_only_their_own_draft_with_a_rubric() -> None:
    mine = _actions()
    assert mine["edit"]["allowed"] and mine["submit"]["allowed"] and mine["publish"]["allowed"]
    assert _actions(rubric=False)["publish"] == {"allowed": False, "reason": "needs_rubric"}
    assert _actions(rubric=False)["submit"] == {"allowed": False, "reason": "needs_rubric"}
    assert _actions(created_by="someone")["edit"]["reason"] == "not_author"
    assert _actions(created_by="someone")["publish"]["reason"] == "not_author"
    assert _actions(status="IN_REVIEW")["edit"]["reason"] == "not_editable"
    assert _actions(roles=("CANDIDATE",))["edit"]["reason"] == "no_role"


def test_admin_account_is_read_only_on_every_content_action() -> None:
    for roles in (("ADMIN",), ("ADMIN", "QUESTION_AUTHOR")):
        actions = _actions("IN_REVIEW", "other", roles)
        assert set(actions) == set(CONTENT_ACTIONS)
        assert all(item == {"allowed": False, "reason": "admin_read_only"} for item in actions.values())
        assert not is_expert(roles)
        assert work_buckets_for(list(roles)) == []


def test_expert_reviews_and_approves_a_version_in_review_that_is_not_their_own() -> None:
    other = _actions("IN_REVIEW", "other")
    assert other["review"]["allowed"] and other["approve"]["allowed"]
    assert _actions("IN_REVIEW", "me")["review"]["reason"] == "own_question"
    assert _actions("IN_REVIEW", "me")["approve"]["reason"] == "own_question"
    assert _actions("DRAFT", "other")["review"]["reason"] == "not_in_review"
    # An AI proposal (system author) is someone else's: the expert decides it.
    assert _actions("IN_REVIEW", "system-question-generator")["approve"]["allowed"]


def test_retired_reviewer_and_bank_admin_roles_grant_nothing() -> None:
    for role in ("QUESTION_REVIEWER", "QUESTION_BANK_ADMIN"):
        actions = _actions("IN_REVIEW", "other", (role,))
        assert actions["review"]["reason"] == "no_role"
        assert actions["approve"]["reason"] == "no_role"
        assert work_buckets_for([role]) == []


def test_revision_starts_from_a_finished_version() -> None:
    assert _actions("APPROVED", "other")["revise"]["allowed"]
    assert _actions("IN_REVIEW", "other")["revise"]["reason"] == "not_finished"


def test_retire_applies_to_an_active_question_only() -> None:
    assert _actions("APPROVED", "other")["retire"]["allowed"]
    assert _actions("APPROVED", "other", retired=True)["retire"]["reason"] == "retired"
    assert _actions("DRAFT", "me")["retire"]["reason"] == "not_approved"


def test_work_buckets_follow_roles() -> None:
    assert work_buckets_for(["QUESTION_AUTHOR"]) == ["drafts", "changes", "review", "approve"]
    assert work_buckets_for(["ADMIN"]) == []
    assert work_buckets_for(["CANDIDATE"]) == []


def test_work_filters_exclude_ones_own_questions_from_review_and_approval() -> None:
    assert "qv.created_by = :me" in work_filter("drafts")
    assert "qv.created_by <> :me" in work_filter("review") and "r.reviewer_id = :me" in work_filter("review")
    assert "qv.created_by <> :me" in work_filter("approve")
    assert work_filter(None) is None
