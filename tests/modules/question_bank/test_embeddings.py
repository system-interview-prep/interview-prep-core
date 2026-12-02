"""Question embedding text and hashing (no provider, no database)."""
from src.modules.question_bank.embeddings import content_hash, question_embedding_text


def test_embedding_text_includes_question_objective_and_points() -> None:
    body = question_embedding_text("Race condition là gì?", "Hiểu đồng thời", "Lock\nAtomic\n")
    assert body == "Race condition là gì?\nMục tiêu: Hiểu đồng thời\nÝ chấm:\n- Lock\n- Atomic"


def test_embedding_text_omits_empty_sections() -> None:
    assert question_embedding_text("Q?", "", "  ") == "Q?"


def test_content_hash_is_stable_and_sensitive_to_points() -> None:
    first = content_hash(question_embedding_text("Q?", "O", "a"))
    assert first == content_hash(question_embedding_text("Q?", "O", "a"))
    assert first != content_hash(question_embedding_text("Q?", "O", "b"))
