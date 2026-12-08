import json
import unittest
from uuid import uuid4
from unittest.mock import Mock, patch

from app.schemas.chat import ChatRequest
from app.services import chat_service, document_context
from app.services.document_context import DEFAULT_SCOPE, DocumentScope


def document_scope(**overrides):
    return DocumentScope.model_validate({**DEFAULT_SCOPE.model_dump(), **overrides})


def page(number, text, doc_id=1, name="He dieu hanh.pdf"):
    return {"pageNumber": number, "text": text, "documentId": doc_id, "documentName": name}


class DocumentContextTests(unittest.TestCase):
    def run_chat(self, scope, pages, document_ids, *, explicit=False):
        with (
            patch.object(chat_service, "get_client", return_value=Mock()),
            patch.object(chat_service, "generate") as generate,
            patch.object(chat_service.MultiAgentOrchestrator, "retrieval_agent") as targeted,
            patch.object(chat_service.MultiAgentOrchestrator, "fetch_pages") as fetch,
        ):
            fetch.side_effect = lambda request, ids, first, last: document_context.select_pages(
                scope, {item["documentId"]: item["documentName"] for item in pages if item["documentId"] in ids},
                pages, explicit)[0]
            def model(*args, operation):
                if operation == "chat_router":
                    return json.dumps({"intent": "RAG", "source_required": True,
                                       "document_scope": scope.model_dump()})
                if operation == "rag_generation":
                    citations = [
                        {**item, "quote": item["text"]}
                        for item in pages if item["text"] in args[2]
                    ]
                    return json.dumps({"answer": "Supported answer", "citations": citations,
                                       "hasSufficientInfo": True})
                return json.dumps({"is_faithful": True, "score": 1, "hallucinations": []})

            generate.side_effect = model
            response = chat_service.generate_chat_response(ChatRequest(
                question="Review the requested sources", history=[], document_ids=document_ids,
                document_scope_explicit=explicit, use_document_page_api=True,
                document_names={item["documentId"]: item["documentName"] for item in pages},
            ))
            targeted.assert_not_called()
            operations = [call.kwargs["operation"] for call in generate.call_args_list]
            return response, operations

    def test_overview_uses_pages_in_order_and_keeps_citations_for_start_middle_end(self):
        pages = [page(20, "End"), page(1, "Start"), page(10, "Middle")]
        response, _ = self.run_chat(document_scope(mode="overview"), pages, [1])
        self.assertTrue(response.answerFound)
        self.assertEqual({item.pageNumber for item in response.citations}, {1, 10, 20})
        ordered, _ = document_context.select_pages(
            document_scope(mode="overview"), {1: "He dieu hanh.pdf"}, pages, False,
        )
        self.assertEqual([item["pageNumber"] for item in ordered], [1, 10, 20])

    def test_comparison_needs_explicit_scope_or_names(self):
        pages = [page(1, "Operating systems"), page(1, "SQL databases", 2, "SQL.pdf")]
        scope = document_scope(mode="overview", extent="multiple")
        response, operations = self.run_chat(scope, pages, [1, 2])
        self.assertFalse(response.answerFound)
        self.assertEqual(operations, ["chat_router"])
        response, _ = self.run_chat(scope, pages, [1, 2], explicit=True)
        self.assertTrue(response.answerFound)
        self.assertEqual({item.documentId for item in response.citations}, {1, 2})
        scope.documents = ["He dieu hanh.pdf", "SQL.pdf"]
        response, _ = self.run_chat(scope, pages, [1, 2])
        self.assertTrue(response.answerFound)

    def test_named_out_of_scope_document_never_reaches_synthesis(self):
        pages = [page(1, "Allowed"), page(1, "Outside scope", 2, "Other.pdf")]
        response, operations = self.run_chat(
            document_scope(mode="overview", documents=["Other.pdf"]), pages, [1],
        )
        self.assertFalse(response.answerFound)
        self.assertEqual(operations, ["chat_router"])
        self.assertEqual(response.citations, [])

    def test_single_document_overview_asks_for_source_in_multi_document_space(self):
        pages = [page(1, "First file"), page(1, "Second file", 2, "SQL.pdf")]
        response, operations = self.run_chat(document_scope(mode="overview"), pages, [1, 2])
        self.assertFalse(response.answerFound)
        self.assertIn("chọn hoặc nêu tên", response.answer)
        self.assertEqual(operations, ["chat_router"])

    def test_exact_document_count_rejects_ambiguous_selection(self):
        pages = [page(1, str(doc_id), doc_id) for doc_id in (1, 2, 3)]
        response, operations = self.run_chat(
            document_scope(mode="overview", extent="multiple", document_count=2),
            pages, [1, 2, 3], explicit=True,
        )
        self.assertFalse(response.answerFound)
        self.assertIn("đúng 2 tài liệu", response.answer)
        self.assertEqual(operations, ["chat_router"])

    def test_page_lookup_reads_only_requested_range(self):
        pages = [page(1, "Start"), page(2, "Middle"), page(3, "End")]
        response, _ = self.run_chat(document_scope(mode="page", first_page=2, last_page=3), pages, [1])
        self.assertTrue(response.answerFound)
        self.assertEqual({item.pageNumber for item in response.citations}, {2, 3})
        response, operations = self.run_chat(document_scope(mode="page", first_page=4), pages, [1])
        self.assertFalse(response.answerFound)
        self.assertEqual(operations, ["chat_router"])

    def test_long_context_verifies_each_group_and_rejects_unavailable_evidence(self):
        pages = [page(i, marker + " " * 11_000) for i, marker in enumerate(("Start", "Middle", "End"), 1)]
        with patch.object(document_context, "generate") as generate:
            generate.side_effect = [
                json.dumps({"excerpts": [{"pageNumber": i, "quote": marker}, {"pageNumber": i, "quote": "Invented"}]})
                for i, marker in enumerate(("Start", "Middle", "End"), 1)
            ]
            evidence, notice = document_context.prepare_document_context(Mock(), "test", "Summarize", pages)
            self.assertIsNone(notice)
            self.assertEqual([(item["pageNumber"], item["text"]) for item in evidence],
                             [(1, "Start"), (2, "Middle"), (3, "End")])
            generate.side_effect = None
            generate.return_value = json.dumps({"excerpts": [{"pageNumber": 1, "quote": "Invented"}]})
            self.assertEqual(document_context.prepare_document_context(Mock(), "test", "Summarize", pages), ([], None))


class PageFetchContractTests(unittest.TestCase):
    def _request(self):
        return ChatRequest(
            question="Read pages", history=[], space_id=3, request_id=uuid4(),
            use_document_page_api=True, page_access_token="capability",
        )

    def _response(self, pages):
        response = Mock()
        response.read.return_value = json.dumps({"pages": pages}).encode()
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        return response

    def test_page_api_response_is_scope_checked_and_sorted(self):
        agent = chat_service.MultiAgentOrchestrator.__new__(chat_service.MultiAgentOrchestrator)
        response = self._response([
            {"documentId": 2, "documentName": "second", "pageNumber": 3, "text": "three"},
            {"documentId": 1, "documentName": "first", "pageNumber": 2, "text": "two"},
            {"documentId": 1, "documentName": "first", "pageNumber": 1, "text": "one"},
        ])
        with patch("app.services.chat_service.urllib.request.urlopen", return_value=response):
            pages = agent.fetch_pages(self._request(), [1, 2])
        self.assertEqual([(page["documentId"], page["pageNumber"]) for page in pages], [(1, 1), (1, 2), (2, 3)])

    def test_page_api_response_cannot_expand_capability_scope(self):
        agent = chat_service.MultiAgentOrchestrator.__new__(chat_service.MultiAgentOrchestrator)
        response = self._response([
            {"documentId": 99, "documentName": "forbidden", "pageNumber": 1, "text": "no"},
        ])
        with patch("app.services.chat_service.urllib.request.urlopen", return_value=response):
            with self.assertRaisesRegex(RuntimeError, "Dịch vụ AI"):
                agent.fetch_pages(self._request(), [1])

    def test_incomplete_requested_range_does_not_supply_partial_context(self):
        agent = chat_service.MultiAgentOrchestrator.__new__(chat_service.MultiAgentOrchestrator)
        response = self._response([
            {"documentId": 1, "documentName": "first", "pageNumber": 2, "text": "two"},
        ])
        with patch("app.services.chat_service.urllib.request.urlopen", return_value=response):
            self.assertEqual(agent.fetch_pages(self._request(), [1], 2, 3), [])


class PipelineContractTests(unittest.TestCase):
    def test_empty_search_does_not_generate_or_evaluate(self):
        with patch.object(chat_service, "MultiAgentOrchestrator") as factory:
            agent = factory.return_value
            agent.route_agent.return_value = ("RAG", DEFAULT_SCOPE)
            agent.retrieval_agent.return_value = []
            response = chat_service.generate_chat_response(ChatRequest(
                question="Explain this", history=[], space_id=3, document_ids=[1],
                document_names={1: "source"}, use_document_page_api=True,
            ))
            self.assertFalse(response.answerFound)
            agent.synthesis_agent.assert_not_called()
            agent.evaluator_agent.assert_not_called()

    def test_summary_only_rewrite_and_trace_privacy(self):
        from app.core.execution_trace import execution_trace
        trace = {}
        token = execution_trace.set(trace)
        try:
            with (
                patch.object(chat_service, "generate", return_value='{"query":"deadlock"}') as generate,
                patch.object(chat_service.settings, "chat_trace_include_questions", False),
            ):
                result = chat_service.rewrite_retrieval_query(
                    Mock(), "model", "Explain it", [], "Discussion about deadlocks",
                )
                self.assertEqual(result.query, "deadlock")
                self.assertEqual(result.original, "Explain it")
                self.assertEqual(json.loads(generate.call_args.args[2])["summary"], "Discussion about deadlocks")
                self.assertEqual(trace["normalization"]["status"], "rewritten")
                self.assertNotIn("original", trace["normalization"])
                self.assertNotIn("normalized", trace["normalization"])
        finally:
            execution_trace.reset(token)

    def test_targeted_comparison_retries_when_one_document_is_uncited(self):
        sources = [page(1, "First"), page(1, "Second", 2, "Second.pdf")]
        scope = document_scope(extent="multiple")
        request = ChatRequest(question="Compare these files", history=[], document_ids=[1, 2],
                              document_scope_explicit=True, use_document_page_api=True)
        for repaired in (True, False):
            with (
                self.subTest(repaired=repaired),
                patch.object(chat_service, "get_client"),
                patch.object(chat_service.MultiAgentOrchestrator, "route_agent", return_value=("RAG", scope)),
                patch.object(chat_service.MultiAgentOrchestrator, "retrieval_agent", return_value=sources),
                patch.object(chat_service.MultiAgentOrchestrator, "fetch_pages") as fetch,
                patch.object(chat_service.MultiAgentOrchestrator, "evaluator_agent", return_value=chat_service.EvaluationSchema(
                    is_faithful=True, score=1.0, hallucinations=[],
                )) as evaluate,
                patch.object(chat_service.MultiAgentOrchestrator, "synthesis_agent") as synthesize,
            ):
                first, second = ({**item, "quote": item["text"]} for item in sources)
                synthesize.side_effect = [
                    {"answer": "Comparison", "citations": [first]},
                    {"answer": "Comparison", "citations": [first, second] if repaired else [first]},
                ]
                response = chat_service.generate_chat_response(request)
                self.assertEqual(response.answerFound, repaired)
                self.assertEqual(len(response.citations), 2 if repaired else 0)
                self.assertEqual(synthesize.call_count, 2)
                self.assertIs(synthesize.call_args_list[0].args[1], synthesize.call_args_list[1].args[1])
                self.assertIn("[2]", synthesize.call_args.kwargs["validation_reason"])
                self.assertEqual(evaluate.call_count, int(repaired))
                fetch.assert_not_called()

    def test_metadata_uses_one_retry_budget_for_citations_and_evaluator(self):
        from app.core.chat_logging import ChatLog, active_chat_log
        from time import perf_counter
        from loguru import logger

        source = page(1, "Source")
        citation = {**source, "quote": "Source"}
        valid = {"answer": "Answer", "citations": [citation], "hasSufficientInfo": True}
        invalid = {**valid, "citations": []}
        rejected = chat_service.EvaluationSchema(
            is_faithful=False, score=0.4, hallucinations=["Private evaluator feedback"],
        )
        accepted = chat_service.EvaluationSchema(is_faithful=True, score=0.9, hallucinations=[])
        for first, verdicts, found, evaluations in (
            (valid, [rejected, accepted], True, 2),
            (valid, [rejected, rejected], False, 2),
            (invalid, [rejected], False, 1),
        ):
            with (
                self.subTest(first=first, found=found, evaluations=evaluations),
                patch.object(chat_service, "get_client"),
                patch.object(chat_service.MultiAgentOrchestrator, "route_agent",
                             return_value=("RAG", document_scope())),
                patch.object(chat_service.MultiAgentOrchestrator, "retrieval_agent",
                             return_value=[source]) as retrieval,
                patch.object(chat_service.MultiAgentOrchestrator, "synthesis_agent",
                             side_effect=[first, valid]) as synthesis,
                patch.object(chat_service.MultiAgentOrchestrator, "evaluator_agent",
                             side_effect=verdicts) as evaluator,
            ):
                lines = []
                sink = logger.add(lambda message: lines.append(message.record["message"]))
                token = active_chat_log.set(ChatLog("retry-test", perf_counter()))
                try:
                    result = chat_service.generate_chat_response(ChatRequest(
                        question="Explain the source", history=[], document_ids=[1],
                        use_document_page_api=True,
                    ))
                finally:
                    active_chat_log.reset(token)
                    logger.remove(sink)
                self.assertEqual(result.answerFound, found)
                self.assertEqual(len(result.citations), int(found))
                retrieval.assert_called_once()
                self.assertEqual(synthesis.call_count, 2)
                self.assertEqual(evaluator.call_count, evaluations)
                self.assertEqual(synthesis.call_args_list[0].args, synthesis.call_args_list[1].args)
                if first is valid:
                    self.assertEqual(synthesis.call_args.kwargs["validation_reason"], "Private evaluator feedback")
                    self.assertTrue(any("chat.retry" in line and "evaluator_unsupported" in line for line in lines))
                self.assertFalse(any("Private evaluator feedback" in line for line in lines))

    def test_blank_pages_and_insufficient_synthesis_stop_without_evaluation(self):
        for text, synthesis_calls in (("   ", 0), ("Available", 1)):
            with (
                self.subTest(text=text),
                patch.object(chat_service, "get_client"),
                patch.object(chat_service.MultiAgentOrchestrator, "route_agent", return_value=(
                    "RAG", document_scope(mode="page", first_page=1),
                )),
                patch.object(chat_service.MultiAgentOrchestrator, "fetch_pages", return_value=[page(1, text)]),
                patch.object(chat_service.MultiAgentOrchestrator, "synthesis_agent",
                             return_value={"hasSufficientInfo": False}) as synthesis,
                patch.object(chat_service.MultiAgentOrchestrator, "evaluator_agent") as evaluator,
            ):
                result = chat_service.generate_chat_response(ChatRequest(
                    question="Explain page 1", history=[], document_ids=[1], use_document_page_api=True,
                ))
                self.assertFalse(result.answerFound)
                self.assertEqual(result.citations, [])
                self.assertEqual(synthesis.call_count, synthesis_calls)
                evaluator.assert_not_called()

    def test_unavailable_hybrid_retrieval_is_a_processing_error(self):
        request = ChatRequest(question="Find a detail", history=[], space_id=1, document_ids=[1],
                              use_document_page_api=True)
        with (
            patch.object(chat_service, "get_client"),
            patch.object(chat_service.settings, "retrieval_enabled", False),
            patch.object(chat_service.MultiAgentOrchestrator, "route_agent", return_value=(
                "RAG", document_scope(),
            )),
            patch.object(chat_service.MultiAgentOrchestrator, "synthesis_agent") as synthesize,
            self.assertRaises(RuntimeError),
        ):
            chat_service.generate_chat_response(request)
        synthesize.assert_not_called()

    def test_invalid_page_plan_clarifies_before_fetching(self):
        request = ChatRequest(question="Explain page range", history=[], document_ids=[1],
                              use_document_page_api=True)
        for first, last in ((0, 2), (5, 2), (None, 2)):
            with (
                self.subTest(first=first, last=last),
                patch.object(chat_service, "get_client"),
                patch.object(chat_service.MultiAgentOrchestrator, "route_agent", return_value=(
                    "RAG", document_scope(mode="page", first_page=first, last_page=last),
                )),
                patch.object(chat_service.MultiAgentOrchestrator, "fetch_pages") as fetch,
            ):
                response = chat_service.generate_chat_response(request)
                self.assertFalse(response.answerFound)
                fetch.assert_not_called()

    def test_rollback_uses_legacy_pipeline(self):
        from app.services import legacy_chat_service
        with patch.object(legacy_chat_service, "generate_chat_response") as legacy:
            request = ChatRequest(question="Hello", history=[], use_document_page_api=False)
            self.assertIs(chat_service.generate_chat_response(request), legacy.return_value)
            legacy.assert_called_once_with(request)
