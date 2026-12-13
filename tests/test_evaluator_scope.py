import json
import unittest
from unittest.mock import Mock, patch

from app.schemas.chat import ChatRequest
from app.services import chat_service as chat
from app.services.evidence_plan import EvidenceResult


QUESTION = "Bên gửi làm gì khi hết thời gian chờ ACK?"
SOURCE = dict(documentId=1, pageNumber=4, text="Truyền lại gói tin.\nYêu cầu bộ định thời.")
PASS = dict(is_complete=True, missing_points=[], is_faithful=True, hallucinations=[],
            numerical_consistency="not_applicable", numerical_errors=[], score=1)


class EvaluatorScopeTests(unittest.TestCase):
    def evaluate(self, question, task, history=None):
        with (
            patch.object(chat, "get_client", return_value=Mock()),
            patch.object(chat, "generate", return_value=json.dumps(PASS)) as generate,
        ):
            chat.MultiAgentOrchestrator().evaluator_agent(
                "Trả lời", [dict(SOURCE, evidenceTask=task)], question=question,
                citations=[dict(sourceId="S1")], history=history,
            )
        return json.loads(generate.call_args.args[2])

    def test_planner_expansion_cannot_change_qc_input(self):
        original = self.evaluate(QUESTION, "Tìm cơ chế định thời")
        expanded = self.evaluate(QUESTION, "Tìm cả cách xử lý ACK trùng lặp")
        self.assertEqual(original, expanded)
        self.assertEqual(original["sourceRequirements"][0]["requirement"], "Yêu cầu bộ định thời.")
        for question in [QUESTION + " Còn ACK trùng lặp?", "So sánh chỉ cotton và Polyester"]:
            self.assertEqual(self.evaluate(question, "Tìm một ý")["question"], question)

    def test_followup_uses_conversation_without_expanding_cited_evidence(self):
        history = [dict(sender="user", text="Chiều dài áo cỡ L và dung sai?")]
        payload = self.evaluate("Còn XL?", "Đo thêm chiều rộng", history)
        self.assertEqual(payload["history"], history)
        self.assertEqual(payload["citedSources"], [dict(SOURCE, sourceId="S1")])

    def test_retry_preserves_checks_and_conversation(self):
        history = [dict(sender="user", text="Đang hỏi về rdt3.0")]
        for answer, field, feedback in [
            ("Truyền lại gói tin.", "missing_points", "Thiếu bộ định thời"),
            ("Dùng bộ định thời.", "missing_points", "Thiếu truyền lại"),
            ("Dùng bộ định thời và truyền lại sau 43 giây.", "hallucinations", "Sai thời gian chờ"),
        ]:
            draft = dict(answer=answer, hasSufficientInfo=True,
                         citations=[dict(sourceId="S1", quote=SOURCE["text"])])
            failure = dict(PASS, is_complete=field != "missing_points", is_faithful=field != "hallucinations")
            failure[field] = [feedback]
            with (
                self.subTest(feedback=feedback),
                patch.object(chat, "get_client", return_value=Mock()),
                patch.object(chat.MultiAgentOrchestrator, "route_agent", return_value=("RAG", chat.DEFAULT_SCOPE)),
                patch.object(chat, "execute_plan", return_value=EvidenceResult(sources=[SOURCE])),
                patch.object(chat, "generate", side_effect=[
                    json.dumps(draft), json.dumps(failure),
                ] * 2) as generate,
            ):
                result = chat.generate_chat_response(ChatRequest(question=QUESTION, history=history, document_ids=[1]))
                self.assertFalse(result.answerFound)
                self.assertFalse(result.citations)
                self.assertEqual(generate.call_count, 4)
                self.assertIn(feedback, generate.call_args_list[2].args[2])
                for call in generate.call_args_list[1::2]:
                    self.assertEqual(json.loads(call.args[2])["history"], history)
