# tests/modules/interviews/test_evaluation_engine.py
import json
import unittest
from unittest.mock import AsyncMock

from src.modules.interviews.agents.evaluator.grading import (
    EvaluationGradingError,
    InterviewEvaluationEngine,
)
from src.modules.interviews.agents.evaluator.evaluation_types import (
    CompetencyScore,
    DecisionRecommendation,
    StarAnalysis,
    TurnEvaluationInput,
    TurnEvaluationResult,
)


class MockLLM:
    def __init__(self, json_payload=None, text_payload=None):
        self.json_payload = json_payload
        self.text_payload = text_payload

    async def generate_json(self, system_prompt: str, user_content: str):
        if self.json_payload is not None:
            return self.json_payload
        if self.text_payload is not None:
            return json.loads(self.text_payload)
        return {}

    async def generate_text(self, system_prompt: str, user_content: str):
        if self.text_payload is not None:
            return self.text_payload
        if self.json_payload is not None:
            return json.dumps(self.json_payload)
        return "{}"


class TestInterviewEvaluationEngine(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.sample_turn_input = TurnEvaluationInput(
            turn_id="turn-1",
            turn_index=0,
            competency="PostgreSQL Optimization",
            question_prompt="Hãy chia sẻ về một lần bạn tối ưu truy vấn cơ sở dữ liệu chậm trong dự án thực tế.",
            rubric_criteria="Đánh giá khả năng phân tích EXPLAIN ANALYZE, đánh chỉ mục Index và giải pháp phân vùng Partitioning.",
            candidate_answer=(
                "Ở dự án trước, API tra cứu lịch sử đơn hàng bị timeout 504 khi dữ liệu đạt 10 triệu bản ghi. "
                "Tôi đã dùng EXPLAIN ANALYZE để phân tích và phát hiện Seq Scan trên bảng orders. "
                "Sau đó, tôi tạo Composite Index (user_id, created_at) và cấu hình Partitioning theo tháng. "
                "Kết quả là thời gian phản hồi giảm từ 4.2s xuống còn 45ms, throughput tăng gấp 8 lần."
            ),
            weight=1.0,
        )

    async def test_evaluate_turn_star_extraction_success(self):
        """1. Kiểm tra trích xuất thành công 4 thành phần STAR và chứng cứ trích dẫn."""
        mock_response = {
            "score": 9.2,
            "star_analysis": {
                "situation": "Hệ thống tra cứu đơn hàng bị timeout khi dữ liệu vượt 10 triệu bản ghi.",
                "task": "Tối ưu câu truy vấn đang bị Seq Scan để hạ response time.",
                "action": "Dùng EXPLAIN ANALYZE, tạo Composite Index và phân vùng dữ liệu theo tháng.",
                "result": "Response time giảm từ 4.2s xuống 45ms, throughput tăng 8 lần.",
                "is_star_complete": True,
            },
            "evidence_quotes": [
                "API tra cứu lịch sử đơn hàng bị timeout 504 khi dữ liệu đạt 10 triệu bản ghi",
                "thời gian phản hồi giảm từ 4.2s xuống còn 45ms, throughput tăng gấp 8 lần",
            ],
            "feedback": "Ứng viên nắm rất vững phương pháp tối ưu PostgreSQL và có số liệu định lượng rõ ràng.",
            "strengths": ["Thành thạo EXPLAIN ANALYZE", "Tư duy tối ưu có số liệu đo lường cụ thể"],
            "weaknesses": [],
        }

        llm = MockLLM(json_payload=mock_response)
        engine = InterviewEvaluationEngine(llm_client=llm)

        result = await engine.evaluate_turn(self.sample_turn_input)

        self.assertEqual(result.turn_id, "turn-1")
        self.assertEqual(result.score, 9.2)
        self.assertTrue(result.star_analysis.is_star_complete)
        self.assertEqual(result.star_analysis.result, "Response time giảm từ 4.2s xuống 45ms, throughput tăng 8 lần.")
        self.assertEqual(len(result.evidence_quotes), 2)
        self.assertIn("45ms", result.evidence_quotes[1])
        self.assertIn("Thành thạo EXPLAIN ANALYZE", result.strengths)

    def test_code_switching_fairness_instruction_in_prompt(self):
        """2. Kiểm tra System Prompt bắt buộc chứa chỉ thị công bằng với hiện tượng chêm từ tiếng Anh (Code-switching)."""
        engine = InterviewEvaluationEngine()
        instructions, user_content = engine.get_turn_evaluation_prompt(self.sample_turn_input)

        # Kiểm tra chỉ thị code-switching và bảo toàn thuật ngữ kỹ thuật
        self.assertIn("Code-switching fairness", instructions)
        self.assertIn("không trừ điểm", instructions)
        self.assertIn("Deploy", instructions)
        self.assertIn("Redis", instructions)
        self.assertIn("Kubernetes", instructions)
        self.assertIn("Microservices", instructions)

    def test_voice_prompt_discloses_stt_provenance_and_forbids_repair(self):
        engine = InterviewEvaluationEngine()
        voice_input = self.sample_turn_input.model_copy(
            update={"source_modality": "VOICE", "transcript_confidence": None}
        )

        instructions, user_content = engine.get_turn_evaluation_prompt(voice_input)

        self.assertIn("VOICE TRANSCRIPT SAFETY", instructions)
        self.assertIn("Never translate, repair, infer, or invent", instructions)
        self.assertIn("Answer source: VOICE", user_content)
        self.assertIn("not supplied by provider", user_content)

    async def test_evaluate_turn_fallback_on_invalid_json(self):
        """3. Kiểm tra cơ chế Fallback an toàn khi LLM trả về dữ liệu lỗi / JSON không hợp lệ."""
        mock_llm = MockLLM(text_payload="Invalid non-json output from LLM...")
        engine = InterviewEvaluationEngine(llm_client=mock_llm)

        result = await engine.evaluate_turn(self.sample_turn_input)

        # Không quăng exception ở mức turn, nhưng cũng không bịa ra điểm 5.0:
        # lượt bị đánh dấu chưa chấm được.
        self.assertEqual(result.turn_id, "turn-1")
        self.assertFalse(result.graded)
        self.assertFalse(result.star_analysis.is_star_complete)

    async def test_evaluate_session_refuses_report_when_a_turn_cannot_be_graded(self):
        """H6: an LLM outage must not produce (and persist) a fake 5.0/CONSIDER report."""
        engine = InterviewEvaluationEngine(llm_client=MockLLM(text_payload="Invalid non-json output"))
        with self.assertRaises(EvaluationGradingError):
            await engine.evaluate_session("sess-1", [self.sample_turn_input])

    async def test_evaluate_turn_rejects_response_without_score(self):
        """A JSON reply without a score is a grader failure, not a midpoint score."""
        engine = InterviewEvaluationEngine(llm_client=MockLLM(text_payload=json.dumps({"feedback": "ok"})))
        result = await engine.evaluate_turn(self.sample_turn_input)
        self.assertFalse(result.graded)

    async def test_no_attempt_without_a_score_is_a_zero_skip_not_a_grading_failure(self):
        """The grader may omit the number for "không biết"; the policy sets it to 0 anyway.

        The same prompt gets the same omission on every retry, so refusing it
        made the whole report fail for good."""
        payload = {"answer_status": "NO_ATTEMPT", "feedback": "Ứng viên không trả lời.", "strengths": ["x"]}
        engine = InterviewEvaluationEngine(llm_client=MockLLM(json_payload=payload))
        result = await engine.evaluate_turn(self.sample_turn_input)
        self.assertTrue(result.graded)
        self.assertEqual(result.score, 0.0)
        self.assertEqual(result.outcome, "SKIPPED")
        self.assertEqual(result.strengths, [])

    async def test_a_score_written_as_text_is_still_read(self):
        for raw, expected in (("8.5", 8.5), ("8,5/10", 8.5), (7, 7.0), ("mười", None), (True, None)):
            with self.subTest(raw=raw):
                self.assertEqual(InterviewEvaluationEngine._holistic_score({"score": raw}), expected)

    async def test_aggregate_session_scoring_and_radar_chart(self):
        """4. Kiểm tra tổng hợp điểm theo Competency phục vụ vẽ Radar Chart trên Frontend."""
        engine = InterviewEvaluationEngine()

        turn_inputs = [
            TurnEvaluationInput(
                turn_id="t1",
                turn_index=0,
                competency="PostgreSQL",
                question_prompt="Q1",
                candidate_answer="A1",
                weight=1.0,
            ),
            TurnEvaluationInput(
                turn_id="t2",
                turn_index=1,
                competency="PostgreSQL",
                question_prompt="Q2",
                candidate_answer="A2",
                weight=1.0,
            ),
            TurnEvaluationInput(
                turn_id="t3",
                turn_index=2,
                competency="System Design",
                question_prompt="Q3",
                candidate_answer="A3",
                weight=2.0,
            ),
        ]

        turn_evaluations = [
            TurnEvaluationResult(turn_id="t1", score=8.0),
            TurnEvaluationResult(turn_id="t2", score=9.0),
            TurnEvaluationResult(turn_id="t3", score=7.0),
        ]

        comp_scores = engine.compute_competency_scores(turn_evaluations, turn_inputs)
        comp_map = {c.competency: c.score for c in comp_scores}

        # PostgreSQL: (8.0 + 9.0) / 2 = 8.5
        self.assertEqual(comp_map["PostgreSQL"], 8.5)
        # System Design: 7.0
        self.assertEqual(comp_map["System Design"], 7.0)

    async def test_overall_score_is_weighted_and_skips_zero_weight_turns(self):
        """Điểm tổng theo trọng số competency; WARM_UP (trọng số 0) không kéo điểm."""
        llm = MockLLM(json_payload={"recruiter_summary": "S", "candidate_feedback": "F",
                                    "next_round_topics": [], "red_flags": []})
        engine = InterviewEvaluationEngine(llm_client=llm)
        turn_inputs = [
            TurnEvaluationInput(turn_id="w", turn_index=0, competency="Khởi động",
                                question_prompt="Q", candidate_answer="A", weight=0.0),
            TurnEvaluationInput(turn_id="a", turn_index=1, competency="Node.js",
                                question_prompt="Q", candidate_answer="A", weight=3.0),
            TurnEvaluationInput(turn_id="b", turn_index=2, competency="STAR",
                                question_prompt="Q", candidate_answer="A", weight=1.0),
        ]
        evaluations = [
            TurnEvaluationResult(turn_id="w", score=0.0),
            TurnEvaluationResult(turn_id="a", score=8.0),
            TurnEvaluationResult(turn_id="b", score=4.0),
        ]
        result = await engine.aggregate_session_evaluation("s", evaluations, turn_inputs)
        # (8×3 + 4×1) / 4 = 7.0; the old plain mean was (0 + 8 + 4) / 3 = 4.0.
        self.assertEqual(result.overall_score, 7.0)
        self.assertEqual(result.decision_recommendation, DecisionRecommendation.PASS)

        only_warmup = await engine.aggregate_session_evaluation("s", evaluations[:1], turn_inputs[:1])
        self.assertEqual(only_warmup.overall_score, 0.0)

    def test_decision_thresholds(self):
        """5. Kiểm tra phân loại ngưỡng quyết định (STRONG_PASS, PASS, CONSIDER, REJECT)."""
        engine = InterviewEvaluationEngine()

        self.assertEqual(engine.calculate_decision_recommendation(9.5), DecisionRecommendation.STRONG_PASS)
        self.assertEqual(engine.calculate_decision_recommendation(8.5), DecisionRecommendation.STRONG_PASS)
        self.assertEqual(engine.calculate_decision_recommendation(7.5), DecisionRecommendation.PASS)
        self.assertEqual(engine.calculate_decision_recommendation(7.0), DecisionRecommendation.PASS)
        self.assertEqual(engine.calculate_decision_recommendation(6.2), DecisionRecommendation.CONSIDER)
        self.assertEqual(engine.calculate_decision_recommendation(5.0), DecisionRecommendation.CONSIDER)
        self.assertEqual(engine.calculate_decision_recommendation(4.9), DecisionRecommendation.REJECT)
        self.assertEqual(engine.calculate_decision_recommendation(2.0), DecisionRecommendation.REJECT)

    async def test_evaluate_session_end_to_end(self):
        """6. Kiểm tra luồng đánh giá toàn phiên End-to-End và báo cáo 2 chiều (Recruiter & Candidate)."""
        turn_inputs = [
            self.sample_turn_input,
            TurnEvaluationInput(
                turn_id="turn-2",
                turn_index=1,
                competency="System Architecture",
                question_prompt="Thiết kế hệ thống chống quá tải (Rate Limiter).",
                candidate_answer="Tôi dùng Redis Token Bucket để giới hạn 100 req/s cho mỗi IP.",
                weight=1.0,
            ),
        ]

        # Giả lập phản hồi đánh giá turn và báo cáo toàn phiên
        llm = MockLLM(
            json_payload={
                "score": 8.0,
                "star_analysis": {"situation": "S", "task": "T", "action": "A", "result": "R", "is_star_complete": True},
                "evidence_quotes": ["Redis Token Bucket 100 req/s"],
                "feedback": "Tốt",
                "strengths": ["Hiểu rõ Token Bucket"],
                "weaknesses": [],
                "recruiter_summary": "Ứng viên có kỹ năng xử lý hệ thống tốt, nắm vững cơ chế tối ưu.",
                "candidate_feedback": "Bạn thể hiện rất tốt phần kỹ thuật, tiếp tục phát huy.",
                "next_round_topics": ["Distributed Caching", "Event-driven"],
                "red_flags": [],
            }
        )

        engine = InterviewEvaluationEngine(llm_client=llm)
        session_result = await engine.evaluate_session(session_id="sess-test-123", turns_input=turn_inputs)

        self.assertEqual(session_result.session_id, "sess-test-123")
        self.assertEqual(session_result.overall_score, 8.0)
        self.assertEqual(session_result.decision_recommendation, DecisionRecommendation.PASS)
        self.assertEqual(len(session_result.turn_evaluations), 2)
        self.assertIn("kỹ năng xử lý hệ thống tốt", session_result.recruiter_summary)
        self.assertIn("tiếp tục phát huy", session_result.candidate_feedback)
        self.assertEqual(len(session_result.next_round_topics), 2)


if __name__ == "__main__":
    unittest.main()


class TestConcurrentGrading(unittest.IsolatedAsyncioTestCase):
    async def test_grading_is_bounded_and_keeps_turn_order(self):
        """M7: turns are graded in parallel (bounded) and reported in session order."""
        import asyncio

        in_flight = 0
        peak = 0

        class _SlowLLM:
            async def generate_json(self, system_prompt: str, user_content: str):
                nonlocal in_flight, peak
                in_flight += 1
                peak = max(peak, in_flight)
                await asyncio.sleep(0.01)
                in_flight -= 1
                return {"score": 7}

        engine = InterviewEvaluationEngine(llm_client=_SlowLLM())
        turns = [
            TurnEvaluationInput(
                turn_id=f"t{i}", turn_index=i, competency=f"C{i}",
                question_prompt="Q", candidate_answer="A", weight=1.0,
            )
            for i in range(9)
        ]
        result = await engine.evaluate_session("sess", turns)

        self.assertLessEqual(peak, InterviewEvaluationEngine.GRADING_CONCURRENCY)
        self.assertGreater(peak, 1)
        self.assertEqual([te.turn_id for te in result.turn_evaluations], [t.turn_id for t in turns])
