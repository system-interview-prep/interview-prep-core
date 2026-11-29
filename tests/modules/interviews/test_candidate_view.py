"""The candidate's projection of a frozen question never carries the answer."""

from __future__ import annotations

from src.modules.interviews.core.contracts.candidate_view import (
    CANDIDATE_QUESTION_KEYS,
    candidate_question_view,
)

FULL_SNAPSHOT = {
    "schemaVersion": "1.0",
    "selectorPolicyVersion": "p2",
    "questionVersionId": "qv-1",
    "stableKey": "di-basics",
    "version": "3",
    "questionType": "coding",
    "stage": "DEEP_DIVE",
    "difficulty": "intermediate",
    "locale": "vi-VN",
    "canonicalLocale": "en-US",
    "localizedFrom": "en-US",
    "questionText": "Viết hàm đảo chuỗi.",
    "spokenText": "Bạn hãy viết một hàm đảo chuỗi nhé.",
    "objective": "Kiểm tra thao tác chuỗi.",
    "thinkingSeconds": 30,
    "softAnswerSeconds": 300,
    "hardAnswerSeconds": 420,
    "taxonomyTarget": {"taxonomyVersion": "t1", "conceptId": "strings", "label": "Chuỗi", "weight": 0.7},
    "target": {"conceptId": "strings", "label": "Chuỗi", "mappingPurpose": "core", "relevance": 0.9},
    "selectionRank": 2,
    "questionSource": "bank",
    "expectedPoints": [{"text": "dùng slicing [::-1]"}],
    "rubric": {"criteria": [{"name": "correctness", "weight": 1}]},
    "canonicalSnapshot": {"solution_code": "return s[::-1]", "question_text": "Reverse a string."},
    "starterCode": "def reverse(s):\n    ...",
    "testCasesCode": "assert reverse('ab') == 'ba'",
    "solutionCode": "def reverse(s):\n    return s[::-1]",
    "language": "python",
    "blueprint": {"contract": {"coverageTarget": "all"}},
}

ANSWER_KEYS = {"expectedPoints", "rubric", "canonicalSnapshot", "solutionCode", "blueprint"}


def test_answer_material_is_removed():
    view = candidate_question_view(FULL_SNAPSHOT)
    assert ANSWER_KEYS.isdisjoint(view)
    assert "mappingPurpose" not in view["target"]
    assert "relevance" not in view["target"]
    assert "weight" not in view["taxonomyTarget"]


def test_room_fields_survive():
    view = candidate_question_view(FULL_SNAPSHOT)
    assert view["questionText"] == "Viết hàm đảo chuỗi."
    assert view["spokenText"].startswith("Bạn hãy")
    assert view["starterCode"].startswith("def reverse")
    assert view["testCasesCode"] == "assert reverse('ab') == 'ba'"
    assert view["language"] == "python"
    assert view["stage"] == "DEEP_DIVE"
    assert view["taxonomyTarget"] == {"taxonomyVersion": "t1", "conceptId": "strings", "label": "Chuỗi"}
    assert view["target"] == {"conceptId": "strings", "label": "Chuỗi"}
    assert view["softAnswerSeconds"] == 300 and view["hardAnswerSeconds"] == 420


def test_unknown_keys_are_hidden_by_default():
    view = candidate_question_view({"questionText": "q", "newInternalField": "x"})
    assert view == {"questionText": "q"}


def test_empty_and_missing_snapshots():
    assert candidate_question_view(None) == {}
    assert candidate_question_view({}) == {}


def test_snapshot_is_not_mutated():
    snapshot = dict(FULL_SNAPSHOT)
    candidate_question_view(snapshot)
    assert snapshot == FULL_SNAPSHOT


def test_allow_list_never_names_answer_material():
    assert ANSWER_KEYS.isdisjoint(CANDIDATE_QUESTION_KEYS)


class _Result:
    def __init__(self, rows):
        self._rows = rows

    def mappings(self):
        return self

    def all(self):
        return self._rows


class _DB:
    def __init__(self, rows):
        self.rows = rows

    async def execute(self, statement, params=None):
        return _Result(self.rows)


async def test_read_frozen_turns_defaults_to_the_candidate_projection():
    from src.modules.interviews.agents.planner.selection import read_frozen_turns

    db = _DB(
        [
            {
                "id": "t1",
                "turn_index": 0,
                "status": "PLANNED",
                "question_version_id": None,
                "rubric_version_id": None,
                "question_snapshot": dict(FULL_SNAPSHOT),
            }
        ]
    )
    candidate = await read_frozen_turns(db=db, session_id="s1")
    internal = await read_frozen_turns(db=db, session_id="s1", audience="internal")
    assert ANSWER_KEYS.isdisjoint(candidate[0]["question"])
    assert candidate[0]["question"]["questionText"] == FULL_SNAPSHOT["questionText"]
    assert internal[0]["question"]["solutionCode"] == FULL_SNAPSHOT["solutionCode"]


def test_message_metadata_hides_the_engine_verdict():
    from src.modules.interviews.core.contracts.candidate_view import candidate_message_metadata

    stored = {
        "missingAspect": "chưa nêu cách đo độ trễ",
        "probeKind": "gap",
        "generatedBy": "llm",
        "speechPlan": {"ack": "llm", "question": "bank"},
        "is_qna_answer": True,
        "turnIndex": 2,
        "stage": "DEEP_DIVE",
        "repeatRequest": True,
        "telemetry": {"typingMs": 1200},
    }
    view = candidate_message_metadata(stored)
    assert view == {
        "is_qna_answer": True,
        "turnIndex": 2,
        "stage": "DEEP_DIVE",
        "repeatRequest": True,
        "telemetry": {"typingMs": 1200},
    }
    assert candidate_message_metadata(None) == {}
