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


class EvidenceRevisionTests(unittest.TestCase):
    def test_revision_keeps_original_on_rejection_or_timeout(self):
        agent = Mock()
        original = "The rated current is 10 A."
        revised = "The rated current is 10 amperes."
        source = dict(documentId=1, pageNumber=1, text="Rated current: 10 A")
        citations = [{"sourceId": "S2", "quote": source["text"]}]
        context = [dict(documentId=1, pageNumber=3, text="Introduction"), source]
        args = (agent, "What is the rated current?", [], original, context, citations, {})
        with patch.object(chat, "generate", return_value=json.dumps({"answer": revised})) as generate:
            for complete in (True, False):
                with self.subTest(complete=complete):
                    agent.evaluator_agent.return_value = chat.EvaluationSchema(**{**PASS, "is_complete": complete})
                    self.assertEqual(chat._revise_grounded_answer(*args), revised if complete else original)
                    data = json.loads(generate.call_args.args[2])
                    self.assertEqual([s["sourceId"] for s in data["citedSources"]], ["S2"])
                    self.assertEqual(data["citedSources"][0]["text"], source["text"])
            agent.evaluator_agent.return_value = chat.EvaluationSchema(**{**PASS, "hallucinations": ["Unsupported unit conversion"]})
            self.assertEqual(chat._revise_grounded_answer(*args), original)
            agent.evaluator_agent.side_effect = RuntimeError("timeout")
            self.assertEqual(chat._revise_grounded_answer(*args), original)
            agent.evaluator_agent.reset_mock()
            with patch.object(chat.time, "monotonic", side_effect=[10.0, 14.1]):
                self.assertEqual(chat._revise_grounded_answer(*args), original)
            agent.evaluator_agent.assert_not_called()
            agent.evaluator_agent.side_effect = None
            agent.evaluator_agent.return_value = chat.EvaluationSchema(**PASS)
            with patch.object(chat.time, "monotonic", side_effect=[10.0, 12.5, 14.1]):
                self.assertEqual(chat._revise_grounded_answer(*args), original)
            self.assertEqual(agent.evaluator_agent.call_args.kwargs["timeout"], 1.5)


class EvaluatorScopeTests(unittest.TestCase):
    def test_qc_retry_uses_remaining_time_and_respects_rate_limits(self):
        with patch.object(chat, "get_client", return_value=Mock()):
            agent = chat.MultiAgentOrchestrator()
        for status, budget, calls in [(None, 10, 2), (429, 10, 1), (None, 4, 1)]:
            failure = chat.RetryableGenerationError("temporary failure")
            failure.status_code = status
            with (self.subTest(status=status, budget=budget),
                  patch.object(chat.time, "monotonic", side_effect=[10, 12]),
                  patch.object(chat, "generate", side_effect=[failure, json.dumps(PASS)]) as generate):
                args = dict(question=QUESTION, citations=[dict(sourceId="S1")], timeout=budget)
                if calls == 2:
                    verdict = agent.evaluator_agent("Example", [SOURCE], **args)
                    self.assertTrue(verdict.is_faithful)
                    agent.client.with_options.assert_called_with(timeout=8, max_retries=0)
                    self.assertEqual(generate.call_args_list[0].args[1:], generate.call_args_list[1].args[1:])
                else:
                    with self.assertRaises(RuntimeError):
                        agent.evaluator_agent("Example", [SOURCE], **args)
                self.assertEqual(generate.call_count, calls)

    def setUp(self):
        self.enterContext(patch.object(chat, "_revise_grounded_answer",
                                       side_effect=lambda agent, question, history, answer, *args: answer))

    def test_table_section_is_bound_to_its_source_in_synthesis_and_qc(self):
        first = dict(documentId=1, pageNumber=1, sectionPath="Trial A",
                     chunkType="TABLE", text="| North | 12 |")
        second = dict(first, pageNumber=2, sectionPath="Trial B", text="| North | 24 |")
        question = "What is the North value in Trial A?"
        draft = dict(answer="12", hasSufficientInfo=True,
                     citations=[dict(sourceId="S1", quote=first["text"])])
        with (patch.object(chat, "get_client", return_value=Mock()),
              patch.object(chat, "generate", side_effect=[json.dumps(draft), json.dumps(PASS)]) as generate):
            agent = chat.MultiAgentOrchestrator()
            agent.synthesis_agent(question, [first, second], "", [], limitations=[])
            agent.evaluator_agent("12", [first, second], question=question, citations=draft["citations"])
        synthesis, evaluation = [call.args[2] for call in generate.call_args_list]
        self.assertIn('"Trial A"\nNội dung:\n| North | 12 |', synthesis)
        self.assertIn('"Trial B"\nNội dung:\n| North | 24 |', synthesis)
        payload = json.loads(evaluation)
        self.assertEqual(payload["citedSources"][0]["sectionPath"], "Trial A")
        self.assertEqual(payload["citedSources"][0]["text"], first["text"])
        self.assertEqual(payload["otherContext"][0]["sectionPath"], "Trial B")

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

    def test_retry_prioritizes_missing_evidence_and_keeps_source_ids(self):
        sources = [dict(SOURCE, pageNumber=i, text=f"Passage {i}") for i in range(1, 4)]
        draft = dict(answer="Example", hasSufficientInfo=True, citations=[])
        with (patch.object(chat, "get_client", return_value=Mock()),
              patch.object(chat, "generate", return_value=json.dumps(draft)) as generate):
            agent = chat.MultiAgentOrchestrator()
            for feedback, order in [(None, [1, 2, 3]), ({"missingPoints": ["Review S3 and S99."]}, [3, 1, 2])]:
                agent.synthesis_agent("Example?", sources, "", [], limitations=[], validation_reason=feedback)
                prompt = generate.call_args.args[2]
                positions = [prompt.index(f"[S{i}] TEXT — sourceId=S{i} ") for i in order]
                self.assertEqual(positions, sorted(positions))
                for i in order:
                    self.assertIn(f"Passage {i}", prompt.split(f"[S{i}]", 1)[1].split("---", 1)[0])

    def test_planner_expansion_cannot_change_qc_input(self):
        original = self.evaluate(QUESTION, "Tìm cơ chế định thời")
        expanded = self.evaluate(QUESTION, "Tìm cả cách xử lý ACK trùng lặp")
        self.assertEqual(original, expanded)
        for question in [QUESTION + " Còn ACK trùng lặp?", "So sánh chỉ cotton và Polyester"]:
            self.assertEqual(self.evaluate(question, "Tìm một ý")["question"], question)

    def test_followup_uses_conversation_without_expanding_cited_evidence(self):
        history = [dict(sender="user", text="Chiều dài áo cỡ L và dung sai?")]
        payload = self.evaluate("Còn XL?", "Đo thêm chiều rộng", history)
        self.assertEqual(payload["history"], history)
        self.assertEqual(payload["citedSources"], [dict(SOURCE, sourceId="S1")])

    def test_delayed_ack_first_synthesis_receives_requirement_and_example_sources(self):
        question = ("Bên gửi làm gì với pkt1 khi hết thời gian chờ ACK, "
                    "và bên nhận làm gì khi nhận pkt1 trùng?")
        diagram = dict(documentId=1, pageNumber=6, text="Gửi lại pkt1. Bên nhận phát hiện trùng và gửi lại ack1.")
        draft = dict(
            answer="Bên gửi truyền lại pkt1 khi bộ định thời hết hạn. Bên nhận phát hiện trùng và gửi lại ack1.",
            hasSufficientInfo=True,
            citations=[
                dict(sourceId="S1", quote="Yêu cầu bộ định thời."),
                dict(sourceId="S2", quote=diagram["text"]),
            ],
        )
        with (
            patch.object(chat, "get_client", return_value=Mock()),
            patch.object(chat.MultiAgentOrchestrator, "route_agent", return_value=("RAG", chat.DEFAULT_SCOPE)),
            patch.object(chat, "execute_plan", return_value=EvidenceResult(sources=[SOURCE, diagram])),
            patch.object(chat, "generate", side_effect=[json.dumps(draft), json.dumps(PASS)]) as generate,
        ):
            result = chat.generate_chat_response(ChatRequest(question=question, history=[], document_ids=[1]))
        self.assertTrue(result.answerFound)
        self.assertEqual([citation.pageNumber for citation in result.citations], [4, 6])
        self.assertEqual([call.kwargs["operation"] for call in generate.call_args_list],
                         ["rag_generation", "rag_evaluation"])
        synthesis = generate.call_args_list[0]
        self.assertIn("[S2] TEXT", synthesis.args[2])

    def test_buffer_comparison_checks_requested_clauses_and_cited_sources(self):
        question = ("Dữ liệu I/O đi qua bộ đệm cục bộ như thế nào, "
                    "và bên nhận Selective Repeat giữ các gói đến sai thứ tự đến khi nào?")
        sources = [
            dict(documentId=1, pageNumber=15, text="CPU chuyển dữ liệu giữa bộ đệm cục bộ và bộ nhớ chính."),
            dict(documentId=2, pageNumber=19, text="Bên nhận giữ các gói đến sai thứ tự đến khi nhận pkt2."),
            dict(SOURCE, documentId=2),
        ]
        citations = [dict(sourceId=f"S{i}", quote=source["text"]) for i, source in enumerate(sources[:2], 1)]
        supported = "CPU chuyển dữ liệu giữa bộ đệm cục bộ và bộ nhớ chính. Bên nhận giữ gói đến khi pkt2 tới."
        missing = dict(PASS, is_complete=False, missing_points=["Thiếu thời điểm giải phóng gói đệm."])
        unsupported = dict(missing, is_faithful=False, missing_points=["S2 hỗ trợ thời điểm nhận pkt2."])
        for answer, cited, qc in [
            (supported, citations, PASS),
            (supported.split(".")[0] + ".", citations[:1], missing),
            (supported, citations[:1], unsupported),
        ]:
            draft = dict(answer=answer, hasSufficientInfo=True, citations=cited)
            with (
                self.subTest(answer=answer, cited=len(cited)),
                patch.object(chat, "get_client", return_value=Mock()),
                patch.object(chat.MultiAgentOrchestrator, "route_agent", return_value=("RAG", chat.DEFAULT_SCOPE)),
                patch.object(chat, "execute_plan", return_value=EvidenceResult(sources=sources)),
                patch.object(chat, "generate", side_effect=[json.dumps(draft), json.dumps(qc)] * 2) as generate,
            ):
                result = chat.generate_chat_response(ChatRequest(question=question, history=[], document_ids=[1, 2]))
            self.assertIs(result.answerFound, qc["is_complete"])
            for call in generate.call_args_list[1::2]:
                payload = json.loads(call.args[2])
                self.assertEqual(payload["question"], question)
                self.assertEqual([src["sourceId"] for src in payload["citedSources"]],
                                 [citation["sourceId"] for citation in cited])
                self.assertIn("thiếu hoặc thiếu trích dẫn trực tiếp", call.args[3])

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
