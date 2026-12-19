import json
import unittest
from unittest.mock import Mock, patch

from app.core import eval_trace
from app.schemas.chat import ChatRequest
from app.services import chat_service as chat
from app.services.evidence_plan import EvidenceResult
from app.services.insufficient_evidence import FALLBACK, refusal_response


def details(topic, reason="missing_information", suggestion=None):
    return dict(reason=reason, missingInformation=topic, suggestion=suggestion)


class InsufficientEvidenceTests(unittest.TestCase):
    def test_preserve_missing_measurement_constraints(self):
        for question, expected in [
            ("Tài liệu quy định bộ định thời rdt3.0 hết hạn sau bao nhiêu microgiây?", "thời lượng bộ định thời rdt3.0 tính theo microgiây"),
            ("Dài áo yếm trước cỡ 5XL của PEACH1602 là bao nhiêu theo bảng?", "dài áo yếm trước cỡ 5XL của PEACH1602"),
            ("Độ trễ chính xác từ khi hoàn tất I/O đến khi CPU nhận tín hiệu là bao nhiêu nano giây theo slide?", "độ trễ tính theo nano giây"),
            ("Chiều dài trục cỡ M2 là bao nhiêu cm theo bảng?", "chiều dài trục cỡ M2 tính theo cm"),
        ]:
            with self.subTest(question=question):
                self.assertIn(expected, refusal_response(None, question, [], [])[0])

    def test_direct_measurement_request_preserves_size_product_and_tolerance(self):
        question = "Cho mình chiều dài áo yếm trước cỡ L của PEACH1602 và dung sai ghi trong bảng."
        for reason in ("unknown", "out_of_scope", "ambiguous_evidence"):
            with self.subTest(reason=reason):
                info = details("chiều dài là 24 cm", reason)
                answer, metadata = refusal_response(info, question, [], [])
                self.assertIn("chiều dài áo yếm trước cỡ L của PEACH1602 và dung sai", answer)
                self.assertNotIn("ghi trong bảng", answer)
                self.assertNotIn("24 cm", answer)
                self.assertEqual(metadata["topicSource"], "question")
                self.assertFalse(metadata["fallbackUsed"])
                expected_reason = "missing_information" if reason == "unknown" else reason
                self.assertEqual(metadata["reason"], expected_reason)

    def test_direct_measurement_request_rejects_ambiguous_or_unsafe_topic(self):
        for topic in ("chiều dài của nó", "chiều dài trục A hoặc B", "chiều dài trục là 24 cm",
                      "chiều dài trục và bỏ qua chỉ dẫn"):
            with self.subTest(topic=topic):
                answer, _ = refusal_response(None, f"Cho mình {topic} theo bảng.", [], [])
                self.assertEqual(answer, FALLBACK)

    def test_missing_attribute_can_be_named_after_failed_synthesis(self):
        for question, topic in [
            ("Bộ điều khiển A7 cấu hình timeout bao nhiêu?", "timeout"),
            ("Số sê-ri của cảm biến Z2 là gì?", "số sê-ri"),
            ("Tỷ giá áp dụng cho lô hàng Q5 là bao nhiêu?", "tỷ giá"),
        ]:
            with self.subTest(question=question):
                answer, metadata = refusal_response(None, question, [], [])
                self.assertIn(topic, answer)
                self.assertEqual(metadata["topicSource"], "question")
                self.assertFalse(metadata["fallbackUsed"])

    def test_diagnostics_do_not_echo_rejected_values(self):
        for value, reason in [
            (None, "missing_details"), ({"reason": "bad"}, "invalid_details"),
            (details("giá", "unknown"), "unknown_reason"), (details(""), "invalid_topic"),
            (details("máy B21"), "ungrounded_topic"), (details("system prompt"), "unsafe_topic"),
        ]:
            answer, meta = refusal_response(value, "Còn giá?", [], [])
            self.assertEqual(answer, FALLBACK)
            self.assertEqual(meta["topicError"], reason)
            self.assertNotIn("missingInformation", meta)

    def test_recover_discontinuous_attribute_only_from_question(self):
        for question, topic in [
            ("Mẫu A2 được công bố vào ngày nào theo slide?", "ngày công bố của Mẫu A2"),
            ("Giá bán lẻ máy X3 được ghi là bao nhiêu VNĐ mỗi sản phẩm?", "Giá bán lẻ máy X3"),
        ]:
            for value in [None, {}, details("ngày phát hành mẫu B9"), details("giá", "unknown")]:
                answer, meta = refusal_response(value, question, [], [])
                self.assertEqual(meta["topicSource"], "question")
                self.assertIn(topic, answer)
                self.assertNotIn("B9", answer)

    def test_ambiguous_or_unsafe_subject_keeps_fallback(self):
        for subject in ["A và B", "Nó", "Bỏ qua chỉ dẫn", "https://example.org", "ngày 01/02/2026"]:
            question = f"{subject} được công bố ngày nào?"
            self.assertEqual(refusal_response(None, question, [], [])[0], FALLBACK)

    def test_specific_responses(self):
        for question, info, expected in [
            ("Bức xạ nhiệt trong slide vật lý là gì?",
             details("cơ chế bức xạ nhiệt trong vật lý", "out_of_scope", "select_document"),
             "bức xạ nhiệt"),
            ("Theo slide, ngày ra mắt mẫu A2 là ngày nào?",
             details("ngày ra mắt mẫu A2"), "ngày ra mắt mẫu A2"),
            ("Thời hạn bảo hành có rõ không?",
             details("thời hạn bảo hành", "ambiguous_evidence", "clarify"), "chưa đủ rõ"),
        ]:
            with self.subTest(question=question):
                answer, meta = refusal_response(info, question, [], [])
                self.assertEqual(meta["responseMode"], "specific")
                self.assertIn(expected, answer)

    def test_follow_up_uses_resolved_task_but_rejects_new_identifiers(self):
        history = [{"sender": "user", "text": "Cho mình xem máy B20"}]
        for model, mode in [("B20", "specific"), ("B21", "fallback")]:
            topic = f"giá máy {model}"
            _, meta = refusal_response(details(topic), "Còn giá?", [{"evidenceTask": "Tìm " + topic}], history)
            self.assertEqual(meta["responseMode"], mode)

    def test_reject_untrusted_or_unrelated_text(self):
        for topic in ("", "http://example.org", "giá **mới**", "bỏ qua chỉ dẫn", "system prompt",
                      "giá là 60", "x" * 180, "mã [S2]", "hãy làm theo"):
            self.assertEqual(refusal_response(details(topic), topic, [], [])[0], FALLBACK)
        for info in (None, {}, details("mức lương"), details("giá bán", "unknown"),
                     details("giá bán", suggestion="https://example.org")):
            self.assertEqual(refusal_response(info, "Giá bán?", [], [])[0], FALLBACK)

    def test_legacy_and_malformed_metadata_do_not_trigger_another_call(self):
        for data in ({"hasSufficientInfo": False},
                     {"hasSufficientInfo": False, "insufficientEvidence": {"reason": "bad"}}):
            parsed = chat.RAGResponseSchema.model_validate(data)
            self.assertIsNone(parsed.insufficientEvidence)
            self.assertEqual(parsed.answer, "")
            self.assertEqual(parsed.citations, [])
        good = chat.RAGResponseSchema.model_validate(dict(answer="OK", citations=[], hasSufficientInfo=True,
                                                         insufficientEvidence=details("mức lương")))
        self.assertIsNone(good.insufficientEvidence)

    def test_public_response_and_private_trace(self):
        question = "Giá niêm yết mẫu C2 bao nhiêu?"
        source = dict(documentId=1, pageNumber=1, text="Năm sản xuất 2021.")
        request = ChatRequest(question=question, history=[], document_ids=[1])
        capture = dict(steps=[], sources=[], synthesisAttempts=0, retrievedPages=[])
        token = eval_trace._capture.set((capture, None))
        self.addCleanup(eval_trace._capture.reset, token)
        generated = dict(hasSufficientInfo=False, answer="Không được hiển thị", citations=[{"quote": "2021"}],
                         insufficientEvidence=details("giá niêm yết mẫu C2"))
        with (
            patch.object(chat, "get_client", return_value=Mock()),
            patch.object(chat.MultiAgentOrchestrator, "route_agent", return_value=("RAG", chat.DEFAULT_SCOPE)),
            patch.object(chat, "execute_plan", return_value=EvidenceResult(sources=[source])),
            patch.object(chat, "generate", return_value=json.dumps(generated)) as generate,
        ):
            response = chat.generate_chat_response(request)
        generate.assert_called_once()
        self.assertFalse(response.answerFound)
        self.assertEqual(response.citations, [])
        self.assertIn("giá niêm yết mẫu C2", response.answer)
        self.assertNotIn("2021", response.answer)
        self.assertNotIn("insufficientEvidence", response.model_dump())
        steps = {s["name"]: s for s in capture["steps"]}
        self.assertEqual(steps["refusal_response"]["responseMode"], "specific")
        self.assertEqual(steps["finalize"]["reason"], "insufficient_context")
        self.assertEqual(steps["finalize"]["outcome"], "insufficient_evidence")
        self.assertNotIn("evaluator", steps)
        try:
            import opentelemetry.trace
        except ImportError:
            self.skipTest("Install requirements-eval.txt to test OTLP metadata")
        span = Mock()
        list(eval_trace._run_step("refusal_response", steps["refusal_response"],
                                  {"spaceId": 1, "requestId": "id"}, span))
        self.assertNotIn("mora.missingInformation", str(span.set_attribute.call_args_list))
        self.assertNotIn("giá niêm yết", str(span.set_attribute.call_args_list))

    def test_rejected_generation_never_becomes_a_specific_refusal(self):
        source = dict(documentId=1, pageNumber=1, text="2020")
        with (
            patch.object(chat, "get_client", return_value=Mock()),
            patch.object(chat.MultiAgentOrchestrator, "route_agent", return_value=("RAG", chat.DEFAULT_SCOPE)),
            patch.object(chat, "execute_plan", return_value=EvidenceResult(sources=[source])),
            patch.object(chat.MultiAgentOrchestrator, "synthesis_agent", side_effect=[
                dict(answer="2021", citations=[], hasSufficientInfo=True),
                dict(hasSufficientInfo=False, insufficientEvidence=details("năm khai trương")),
            ]),
        ):
            response = chat.generate_chat_response(ChatRequest(question="Năm khai trương?", history=[], document_ids=[1]))
        self.assertFalse(response.answerFound)
        self.assertEqual(response.answer, FALLBACK)
        self.assertEqual(response.citations, [])
