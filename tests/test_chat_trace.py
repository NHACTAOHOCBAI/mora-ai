import json
import unittest
from unittest.mock import MagicMock, patch
from uuid import uuid4

from app.api.v1.endpoints import chat
from app.core import chat_trace
from app.schemas.chat import ChatRequest, ChatResponse
from app.services.document_context import DEFAULT_SCOPE
from app.services import chat_service
from app.services.evidence_plan import EvidencePlan, execute_plan


class ChatTraceTests(unittest.TestCase):
    def test_opt_in_is_authenticated_and_does_not_change_chat_response(self):
        request = ChatRequest(request_id=uuid4(), question="Hello", history=[], trace_enabled=True)
        expected = ChatResponse(answerFound=True, answer="Hello", citations=[])
        with (
            patch.object(chat_trace.settings, "ai_service_internal_key", "internal"),
            patch.object(chat_trace, "urlopen", return_value=MagicMock()) as sender,
            patch.object(chat, "generate_chat_response", return_value=expected),
        ):
            self.assertEqual(expected, chat.chat_endpoint(request, "wrong"))
            sender.assert_not_called()
            self.assertEqual(expected, chat.chat_endpoint(request, "internal"))
            events = [json.loads(call.args[0].data)["events"][0] for call in sender.call_args_list]
        self.assertEqual(["branch", "running", "done", "done"], [item["state"] for item in events])
        self.assertEqual("pipeline", events[0]["target"])
        self.assertEqual(events[0]["targetInstanceId"], events[1]["instanceId"])
        self.assertEqual({"expectedLast": 12, "truncated": False}, events[-1]["data"])

    def test_sends_missing_events_and_preserves_nested_failure(self):
        error = RuntimeError("private upstream response")
        error.error_type = "APITimeoutError"
        request_id = uuid4()
        with (
            patch.object(chat_trace.settings, "ai_service_internal_key", "internal"),
            patch.object(chat_trace, "urlopen", side_effect=[OSError, *[MagicMock()] * 4]) as sender,
            self.assertRaises(RuntimeError),
        ):
            with chat_trace.capture_chat_trace(request_id, True):
                with chat_trace.trace_step("hybrid"):
                    with chat_trace.trace_step("embedding"):
                        raise error
        batches = [json.loads(call.args[0].data) for call in sender.call_args_list]
        self.assertTrue(all(batch["requestId"] == str(request_id) for batch in batches))
        self.assertEqual(batches[0]["events"][0], batches[-1]["events"][0])
        event = batches[2]["events"][0]
        self.assertEqual(("embedding", "failed", "hybrid:1"), (event["stepId"], event["state"], event["parentId"]))
        self.assertEqual("APITimeoutError", event["data"]["errorType"])
        self.assertNotIn("private upstream response", json.dumps(batches))

    def test_markdown_path_is_selected_when_the_index_is_empty(self):
        plan = EvidencePlan.model_validate({"tasks": [{"action": "search", "query": "CPU ngắt"}]})
        pages = [{"documentId": 60, "documentName": "Slide.pdf", "pageNumber": 9, "text": "CPU xử lý ngắt"}]
        with (
            patch.object(chat_trace.settings, "ai_service_internal_key", "internal"),
            patch.object(chat_trace, "urlopen", return_value=MagicMock()) as sender,
        ):
            with chat_trace.capture_chat_trace(uuid4(), True):
                result = execute_plan(MagicMock(), "model", "CPU ngắt", plan, DEFAULT_SCOPE,
                                      {60: "Slide.pdf"}, pages, True, lambda query, ids: [])
        self.assertEqual(9, result.sources[0]["pageNumber"])
        events = [json.loads(call.args[0].data)["events"][0] for call in sender.call_args_list]
        self.assertTrue(any(event["stepId"] == "search" and event["target"] == "keywords" for event in events))
        self.assertEqual(9, next(event for event in events if event["stepId"] == "keywords"
                                 and event["state"] == "done")["data"]["sources"][0]["pageNumber"])

    def test_round_two_is_only_started_if_the_follow_up_returns_tasks(self):
        plan = EvidencePlan.model_validate({"tasks": [{"action": "search", "query": "CPU"}], "needs_follow_up": True})
        pages = [{"documentId": 60, "documentName": "Slide.pdf", "pageNumber": 9, "text": "CPU xử lý ngắt"}]
        for tasks in ([], [{"action": "search", "query": "ngắt"}]):
            with (
                self.subTest(tasks=tasks),
                patch.object(chat_trace.settings, "ai_service_internal_key", "internal"),
                patch.object(chat_trace, "urlopen", return_value=MagicMock()) as sender,
                patch("app.services.evidence_plan.generate", return_value=json.dumps({"tasks": tasks})),
            ):
                with chat_trace.capture_chat_trace(uuid4(), True):
                    execute_plan(MagicMock(), "model", "CPU", plan, DEFAULT_SCOPE,
                                 {60: "Slide.pdf"}, pages, True, lambda query, ids: pages)
            events = [json.loads(call.args[0].data)["events"][0] for call in sender.call_args_list]
            self.assertEqual(bool(tasks), any(event["stepId"] == "round_start" for event in events))
            rounds = [event["round"] for event in events if event["stepId"] == "search"
                      and event["state"] == "running"]
            self.assertEqual([1, 2] if tasks else [1], rounds)

    def test_footer_survives_event_limit(self):
        with (
            patch.object(chat_trace.settings, "ai_service_internal_key", "internal"),
            patch.object(chat_trace.TraceRun, "send", return_value=True) as sender,
        ):
            with chat_trace.capture_chat_trace(uuid4(), True):
                for _ in range(400):
                    chat_trace.trace_note("search", "done")
        self.assertEqual({"expectedLast": 398, "truncated": True}, sender.call_args.args[0][-1]["data"])

    def test_missing_plan_uses_the_same_verified_rag_path(self):
        request = ChatRequest(question="CPU", history=[], document_ids=[60], use_document_page_api=True, context=[
            {"documentId": 60, "documentName": "Slide.pdf", "pageNumber": 9, "text": "CPU xử lý ngắt"},
        ])
        agent = chat_service.MultiAgentOrchestrator
        with (
            patch.object(chat_trace.settings, "ai_service_internal_key", "internal"),
            patch.object(chat_trace, "urlopen", return_value=MagicMock()) as sender,
            patch.object(chat_service, "get_client", return_value=MagicMock()),
            patch.object(agent, "route_agent", return_value=("RAG", DEFAULT_SCOPE)),
            patch.object(agent, "synthesis_agent", return_value={
                "answer": "CPU xử lý ngắt", "hasSufficientInfo": True, "citations": [
                    {"documentId": 60, "pageNumber": 9, "quote": "CPU xử lý ngắt"},
                ],
            }),
            patch.object(agent, "fetch_pages", return_value=[page.model_dump() for page in request.context]),
            patch.object(agent, "evaluator_agent", return_value=chat_service.EvaluationSchema(
                is_faithful=True, score=1.0, hallucinations=[],
            )),
        ):
            with chat_trace.capture_chat_trace(uuid4(), True):
                self.assertTrue(chat_service.generate_chat_response(request).answerFound)
        events = [json.loads(call.args[0].data)["events"][0] for call in sender.call_args_list]
        edges = {(event["stepId"], event["target"]) for event in events if event.get("target")}
        self.assertTrue({
            ("router", "plan_fallback"), ("plan_fallback", "plan"), ("search", "keywords"),
            ("synthesis", "verify"), ("verify", "evaluate"),
        }.issubset(edges))
        self.assertFalse({"legacy", "legacy_pages", "rewrite"}.intersection(event["stepId"] for event in events))
