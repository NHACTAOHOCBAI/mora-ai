import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
from uuid import uuid4

from app.core import eval_trace
from app.core.usage_tracking import collect_usage
from app.services.openai_service import embed, generate
from app.schemas.chat import ChatRequest
from app.services import chat_service
from app.services.document_context import DEFAULT_SCOPE
from app.services.evidence_plan import EvidencePlan, EvidenceTask


class EvalTraceTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(chat_service, "_revise_grounded_answer",
                                       side_effect=lambda agent, question, history, answer, *args: answer))

    def test_capture_directory_is_shared_with_runner(self):
        ai_root = Path(__file__).resolve().parents[1]
        expected = ai_root.parent / "eval" / "captures"
        for directory in ("eval/captures", expected, ai_root / "eval" / "captures"):
            self.assertEqual(eval_trace.capture_directory(directory), expected)
        with TemporaryDirectory() as custom:
            self.assertEqual(eval_trace.capture_directory(custom), Path(custom).resolve())

    def run_chat(self, directory, tracer, *, space_id=14, has_source=True):
        request = ChatRequest(
            question="How does I/O signal completion?", request_id=uuid4(), history=[],
            space_id=space_id, document_ids=[1], document_names={1: "Slides.pdf"},
        )
        scope = DEFAULT_SCOPE.model_copy(update={
            "evidence_plan": EvidencePlan(tasks=[EvidenceTask(action="search", query="I/O completion")]),
        })
        source = {
            "documentId": 1, "documentName": "Slides.pdf", "pageNumber": 1,
            "text": "The device signals an interrupt.",
        }
        # This candidate exceeds the evidence budget and never reaches synthesis.
        extra = {**source, "pageNumber": 2, "text": "x" * 50_000}
        orchestrator = Mock()
        orchestrator.route_agent.return_value = ("RAG", scope)
        orchestrator.retrieval_agent.return_value = [source, extra, source] if has_source else []
        orchestrator.fetch_pages.return_value = []
        orchestrator.synthesis_agent.side_effect = [
            {"answer": "Interrupt.", "citations": [{"sourceId": "S1", "quote": "private invalid quote"}]},
            {"answer": source["text"], "citations": [{**source, "quote": source["text"]}]},
        ]
        orchestrator.evaluator_agent.return_value = Mock(score=1, is_complete=True, missing_points=[], numerical_consistency="not_applicable", numerical_errors=[], is_faithful=True, hallucinations=[])
        with (
            patch.object(eval_trace.settings, "eval_space_id", 14),
            patch.object(eval_trace.settings, "eval_capture_dir", directory),
            patch.object(eval_trace.settings, "eval_otlp_endpoint", "local" if tracer else None),
            patch.object(eval_trace, "_tracer", return_value=tracer),
            patch.object(chat_service, "MultiAgentOrchestrator", return_value=orchestrator),
            patch("app.services.evidence_plan.generate", return_value='{"tasks":[]}'),
            eval_trace.capture_eval(request, authenticated=True),
        ):
            response = chat_service.generate_chat_response(request)
        path = Path(directory) / f"{request.request_id}.json"
        return response, json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def test_retrieval_and_retry_are_children_of_chat(self):
        try:
            from opentelemetry.sdk.trace import TracerProvider
            from opentelemetry.sdk.trace.export import SimpleSpanProcessor
            from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
        except ImportError:
            self.skipTest("Install requirements-eval.txt to test OpenTelemetry spans")

        exporter = InMemorySpanExporter()
        provider = TracerProvider()
        self.addCleanup(provider.shutdown)
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        with TemporaryDirectory() as directory:
            response, capture = self.run_chat(directory, provider.get_tracer(__name__))

        self.assertTrue(response.answerFound)
        spans = exporter.get_finished_spans()
        chat = spans[-1]
        stages = {span.name: span for span in spans}
        first, second = (span for span in spans if span.name == "synthesis")
        checks = [span for span in spans if span.name == "citation_validation"]
        retrieval = stages["retrieval"]
        for span in (stages["setup"], stages["router"], retrieval, first, second,
                     *checks, stages["evaluator"], stages["finalize"]):
            self.assertEqual(span.parent, chat.context)
        self.assertEqual(stages["hybrid_search"].parent, stages["evidence_task"].context)
        self.assertEqual(stages["evidence_task"].parent, stages["evidence_round"].context)
        self.assertEqual(stages["evidence_round"].parent, retrieval.context)
        self.assertEqual(retrieval.attributes["openinference.span.kind"], "RETRIEVER")
        self.assertEqual(chat.status.status_code.name, "OK")
        self.assertEqual(retrieval.attributes["mora.retrieved_pages"], ("1:1", "1:2"))
        self.assertEqual(stages["hybrid_search"].attributes["mora.output_pages"], ("1:1", "1:2"))
        self.assertEqual(stages["evidence_task"].attributes["mora.kept_pages"], ("1:1",))
        self.assertEqual(stages["evidence_task"].attributes["mora.stop_reason"], "context_budget")
        for attempt, span in enumerate((first, second), 1):
            self.assertEqual(span.attributes["mora.attempt"], attempt)
            self.assertEqual(span.attributes["mora.source_pages"], ("1:1",))
        details = [step["citationDetails"] for step in capture["steps"] if step["name"] == "citation_validation"]
        self.assertEqual(details[0]["rejected"][0]["quote"], "private invalid quote")
        self.assertEqual(details[0]["rejected"][0]["reason"], "quote_not_found")
        self.assertEqual(details[1]["accepted"][0]["sourceId"], "S1")
        self.assertEqual(capture["sources"][0]["sourceId"], "S1")
        self.assertFalse(any("private invalid quote" in str(dict(span.attributes)) for span in spans))
        self.assertTrue(checks[0].attributes["mora.retry"])
        self.assertFalse(checks[1].attributes["mora.retry"])
        self.assertEqual(chat.attributes["mora.synthesis_attempts"], 2)
        self.assertEqual(capture["synthesisAttempts"], 2)
        self.assertEqual(next(step for step in capture["steps"] if step["name"] == "retrieval")["retrievedPages"],
                         ["1:1", "1:2"])
        self.assertEqual(next(step for step in capture["steps"] if step["name"] == "synthesis")["sourcePages"],
                         ["1:1"])
        self.assertTrue(all(step["durationMs"] >= 0 for step in capture["steps"]))

    def test_capture_without_otlp_and_without_sources(self):
        with TemporaryDirectory() as directory:
            response, capture = self.run_chat(directory, None, has_source=False)
            self.assertFalse(response.answerFound)
            self.assertEqual(capture["synthesisAttempts"], 0)
            steps = {step["name"]: step for step in capture["steps"]}
            self.assertEqual(steps["retrieval"]["retrievedPages"], [])
            self.assertEqual(steps["saved_page_search"]["output_pages"], [])
            self.assertEqual(steps["finalize"]["reason"], "no_context")
            self.assertNotIn("synthesis", steps)

    def test_chat_outside_eval_space(self):
        with TemporaryDirectory() as directory:
            response, capture = self.run_chat(directory, None, space_id=15)
            self.assertTrue(response.answerFound)
            self.assertIsNone(capture)

    def test_capture_survives_tracer_initialization_failure(self):
        request = ChatRequest(question="test", request_id=uuid4(), space_id=14, history=[])
        with (
            TemporaryDirectory() as directory,
            patch.object(eval_trace.settings, "eval_space_id", 14),
            patch.object(eval_trace.settings, "eval_capture_dir", directory),
            patch.object(eval_trace.settings, "eval_otlp_endpoint", "local"),
            patch.object(eval_trace, "_tracer", side_effect=OSError("unavailable")),
        ):
            with eval_trace.capture_eval(request, authenticated=True):
                with eval_trace.eval_span("router", {}):
                    eval_trace.annotate_eval(intent="GENERAL")
                eval_trace.record_eval_result("answered")
            capture = json.loads((Path(directory) / f"{request.request_id}.json").read_text(encoding="utf-8"))
        self.assertEqual(capture["outcome"], "answered")
        self.assertEqual(capture["steps"][0]["intent"], "GENERAL")
        self.assertNotIn("traceId", capture)

    def test_parallel_capture_keeps_provider_usage_and_errors_separate(self):
        requests = [
            ChatRequest(question="private", request_id=uuid4(), space_id=14, history=[])
            for _ in range(2)
        ]
        barrier = Barrier(2)

        def run_request(index):
            with eval_trace.capture_eval(requests[index], authenticated=True), collect_usage() as usage:
                barrier.wait(timeout=5)
                provider = Mock()
                if index == 0:
                    provider.responses.create.return_value = SimpleNamespace(
                        status="completed", output_text="private answer",
                        usage={"input_tokens": 10, "output_tokens": 5},
                    )
                    generate(provider, "fake-chat", "private prompt", "private instructions", operation="router_call")
                    with self.assertRaises(TimeoutError):
                        with eval_trace.eval_span("failed_lookup", {}):
                            raise TimeoutError("private exception message")
                else:
                    provider.embeddings.create.return_value = SimpleNamespace(
                        data=[SimpleNamespace(index=0, embedding=[0.0] * 1536)],
                        usage={"prompt_tokens": 7, "total_tokens": 7},
                    )
                    embed(provider, ["private text"], operation="embedding_call")
                return usage

        with (
            TemporaryDirectory() as directory,
            patch.object(eval_trace.settings, "eval_space_id", 14),
            patch.object(eval_trace.settings, "eval_capture_dir", directory),
            patch.object(eval_trace.settings, "eval_otlp_endpoint", None),
            patch.object(eval_trace.settings, "openai_embedding_model", "fake-embedding"),
            patch.object(eval_trace.settings, "ai_usage_vnd_per_usd", 25000),
            patch.object(eval_trace.settings, "ai_usage_pricing_version", "test"),
            patch.object(type(eval_trace.settings), "model_prices", return_value={
                "fake-chat": {"input": 2, "output": 4},
                "fake-embedding": {"input": 1},
            }),
        ):
            with ThreadPoolExecutor(max_workers=2) as pool:
                router_usage, embedding_usage = list(pool.map(run_request, range(2)))
            captures = [
                (Path(directory) / f"{request.request_id}.json").read_text(encoding="utf-8")
                for request in requests
            ]

        self.assertEqual([item["inputTokens"] for item in router_usage], [10])
        self.assertEqual([item["inputTokens"] for item in embedding_usage], [7])
        self.assertTrue(all("private" not in capture for capture in captures))
        router, failed, _ = json.loads(captures[0])["steps"]
        embedding, _ = json.loads(captures[1])["steps"]
        self.assertEqual(router["llm.token_count.total"], 15)
        self.assertAlmostEqual(router["llm.cost.total"], 0.00004)
        self.assertEqual(embedding["llm.token_count.prompt"], 7)
        self.assertEqual((failed["status"], failed["error_type"]), ("error", "TimeoutError"))
