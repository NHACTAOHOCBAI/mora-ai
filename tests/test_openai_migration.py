import io
import base64
import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pypdf
from PIL import Image
from pypdf.generic import DecodedStreamObject, NameObject
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance

# Import the app without touching a running database.
memory = QdrantClient(":memory:")
with patch("qdrant_client.QdrantClient", return_value=memory):
    from app.main import app
    from app.services.vector_service import vector_store

from app.core.config import settings
from app.schemas.chunk import SemanticChunk
from app.services import openai_service, chat_service, legacy_chat_service, parser_service
from app.services.chunking_service import extract_semantic_chunks_from_pages


class OpenAiMigrationTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_follow_ups_use_contextual_retrieval(self):
        history = [{"sender": "assistant", "text": "Bốn điều kiện gây bế tắc (deadlock)."}]
        source = {"chunkId": "deadlock", "documentId": 12, "pageNumber": 5,
                  "content": "Điều kiện thứ ba là không thu hồi tài nguyên."}
        for question, query in (
            ("Điều kiện thứ ba nghĩa là gì?", "Điều kiện thứ ba gây deadlock có ý nghĩa gì?"),
            ("So sánh nó với phần trên", "So sánh các điều kiện gây deadlock đã nêu."),
            ("Cho ví dụ cụ thể hơn đi", "Cho ví dụ cụ thể về điều kiện gây deadlock."),
        ):
            with (
                self.subTest(question=question),
                patch.object(settings, "retrieval_enabled", True),
                patch.object(settings, "retrieval_top_k", 1),
                patch.object(chat_service, "get_client", return_value=Mock()),
                patch.object(chat_service, "generate") as generate,
                patch("app.services.retrieval_service.embed", return_value=[[1.0]]) as embed,
                patch("app.services.retrieval_service.vector_store") as store,
                patch("app.services.retrieval_service.get_ranker") as get_ranker,
            ):
                generate.side_effect = lambda *args, operation, **kwargs: json.dumps({
                    "chat_router": {"intent": "RAG", "resolved_query": query},
                    "rag_generation": {"answer": "Câu trả lời", "hasSufficientInfo": True, "citations": [
                        {"documentId": 12, "pageNumber": 5, "quote": source["content"]},
                    ]},
                    "rag_evaluation": {"is_faithful": True, "hallucinations": [], "score": 1},
                }[operation])
                store.search_dense.return_value = [
                    {"chunkId": "other", "documentId": 12, "pageNumber": 2, "content": "Điều kiện của định lý Bayes."}
                ]
                store.search_sparse.side_effect = lambda **args: [source] if "deadlock" in args["query"] else []
                get_ranker.return_value.rerank.return_value = [{"meta": source.copy(), "score": 0.9}]
                response = self.client.post("/api/chat", json={
                    "question": question, "spaceId": 4, "documentIds": [12], "use_document_page_api": True,
                    "history": history + [{"sender": "user", "text": question}],
                })
                self.assertEqual(response.status_code, 200)
                self.assertEqual([call.kwargs["operation"] for call in generate.call_args_list],
                                 ["chat_router", "rag_generation", "rag_evaluation"])
                self.assertIn(history[0]["text"], generate.call_args_list[0].args[2])
                self.assertEqual(embed.call_args.args[1], [query])
                self.assertEqual(store.search_sparse.call_args.kwargs,
                                 {"space_id": 4, "query": query,
                                  "limit": settings.retrieval_sparse_limit, "document_ids": [12]})
                request = get_ranker.return_value.rerank.call_args.args[0]
                self.assertEqual(request.query, query)
                self.assertEqual({item["id"] for item in request.passages}, {"deadlock", "other"})
                self.assertEqual(set(response.json()), {"answerFound", "answer", "citations", "usage"})
                self.assertTrue(response.json()["answerFound"])
                prompt = next(call.args[2] for call in generate.call_args_list
                              if call.kwargs["operation"] == "rag_generation")
                self.assertIn(question, prompt)
                self.assertIn(source["content"], prompt)
                self.assertNotIn("Điều kiện của định lý Bayes.", prompt)


    def test_rewrite_skips_or_falls_back_to_original_question(self):
        question = "Điều kiện thứ ba nghĩa là gì?"
        history = [{"sender": "assistant", "text": "Đang học về bế tắc."}]
        client = Mock()
        with patch.object(legacy_chat_service, "generate") as generate:
            for standalone, messages in (("Định lý Bayes là gì?", history), (question, [])):
                self.assertEqual(legacy_chat_service.rewrite_retrieval_query(client, "model", standalone, messages),
                                 standalone)
            generate.assert_not_called()
            for result in (json.dumps({"query": question}), '{"query": " "}', "{}", TimeoutError(), RuntimeError()):
                with self.subTest(result=result):
                    generate.side_effect = [result]
                    self.assertEqual(legacy_chat_service.rewrite_retrieval_query(client, "model", question, history),
                                     question)

    def test_general_chat_and_disabled_retrieval_skip_index(self):
        payload = {"question": "Cho ví dụ cụ thể hơn đi", "spaceId": 4,
                   "history": [{"sender": "assistant", "text": "Deadlock"}]}
        with (
            patch.object(legacy_chat_service, "get_client", return_value=Mock()),
            patch.object(settings, "retrieval_enabled", False),
            patch("app.services.retrieval_service.hybrid_retrieve") as retrieve,
            patch.object(legacy_chat_service, "rewrite_retrieval_query") as rewrite,
            patch.object(legacy_chat_service.MultiAgentOrchestrator, "route_agent", side_effect=[
                ("GENERAL", legacy_chat_service.DEFAULT_SCOPE), ("RAG", legacy_chat_service.DEFAULT_SCOPE),
            ]),
            patch.object(legacy_chat_service.MultiAgentOrchestrator, "general_chat_agent", return_value=("Example", "")),
        ):
            for document_ids, expected_found in (([], True), ([12], False)):
                response = self.client.post("/api/chat", json={**payload, "documentIds": document_ids})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()["answerFound"], expected_found)
                self.assertEqual(response.json()["citations"], [])
            retrieve.assert_not_called()

    def test_liveness_health_endpoint_is_public_and_lightweight(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})

    def test_missing_server_key_is_service_error_and_settings_endpoints_are_removed(self):
        with patch.object(settings, "openai_api_key", None), patch.object(openai_service, "refresh_runtime_config"):
            response = self.client.post("/api/chat", json={"question": "Xin chào", "history": []})
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("API Key", response.json()["detail"])
        self.assertEqual(self.client.post("/api/chat/validate-key", json={}).status_code, 404)
        for name in ("ChatRequest", "ChatSummarizeRequest", "IndexRequest"):
            properties = app.openapi()["components"]["schemas"][name]["properties"]
            self.assertFalse(set(properties) & {"api_key", "apiKey", "chat_model", "summarizer_model"})

    def test_server_key_timeout_retry_and_no_credentials_from_request(self):
        with patch.object(openai_service, "refresh_runtime_config"), patch.object(settings, "openai_api_key", "server-owned"), patch.object(openai_service, "OpenAI") as sdk:
            openai_service.get_client()
        self.assertEqual(sdk.call_args.kwargs["api_key"], "server-owned")
        self.assertEqual(sdk.call_args.kwargs["timeout"], 60)
        self.assertEqual(sdk.call_args.kwargs["max_retries"], 2)

    def test_general_chat_and_provider_failures(self):
        sdk = Mock()
        sdk.responses.parse.return_value = SimpleNamespace(
            status="completed", output_parsed=chat_service.RouteSchema(
                intent="GENERAL", reason="greeting", source_required=False, general_reason="social",
                document_scope=chat_service.DEFAULT_SCOPE))
        sdk.responses.create.return_value = SimpleNamespace(status="completed", output_text="Xin chào bạn!")
        with patch.object(chat_service, "get_client", return_value=sdk):
            response = self.client.post("/api/chat", json={"question": "Chào", "history": [], "use_document_page_api": True})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["answer"], "Xin chào bạn!")
            self.assertFalse(sdk.responses.create.call_args.kwargs["store"])
            for failure in ("401 invalid key secret-value", "429 quota secret-value", "timeout secret-value"):
                sdk.responses.create.side_effect = RuntimeError(failure)
                response = self.client.post("/api/chat", json={"question": "Chào", "history": [], "use_document_page_api": True})
                self.assertEqual(response.status_code, 503)
                self.assertNotIn("secret-value", response.text)

    def test_chat_collects_usage_in_json_response(self):
        sdk = Mock()
        sdk.responses.parse.return_value = SimpleNamespace(
            status="completed", output_parsed=chat_service.RouteSchema(
                intent="GENERAL", reason="greeting", source_required=False, general_reason="social",
                document_scope=chat_service.DEFAULT_SCOPE),
        )
        sdk.responses.create.return_value = SimpleNamespace(
            status="completed", output_text="Hello.", usage={"input_tokens": 10, "output_tokens": 5},
        )
        with (
            patch.object(chat_service, "get_client", return_value=sdk),
            patch.object(settings, "openai_model", "test-model"),
            patch.object(settings, "ai_usage_vnd_per_usd", 25000),
            patch.object(settings, "ai_usage_pricing_version", "test"),
            patch.object(type(settings), "model_prices", return_value={"test-model": {"input": 1, "output": 1}}),
        ):
            response = self.client.post("/api/chat", json={"question": "Hello", "history": [], "use_document_page_api": True})
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["answerFound"])
        usage, = response.json()["usage"]
        self.assertEqual(usage["operation"], "chat_generation")
        self.assertEqual(usage["totalTokens"], 15)

    def test_router_requires_an_explicit_exception_to_use_general_knowledge(self):
        general = {"intent": "GENERAL", "source_required": False}
        scenarios = (
            ("Theo giáo trình, điều này nghĩa là gì?", [], {
                **general, "source_required": True, "general_reason": "explicit_general_knowledge",
            }, False),
            ("Giải thích định lý Bayes", [], general, False),
            ("Cho ví dụ cụ thể hơn", [{"sender": "assistant", "text": "Giáo trình đang nói về bế tắc."}],
             {"intent": "RAG", "source_required": True}, False),
            ("Tính chất này áp dụng khi nào?", [],
             {**general, "general_reason": "missing_documents"}, False),
            ("Chào Mora", [], {**general, "general_reason": "social"}, True),
            ("Viết email xin nghỉ", [], {**general, "general_reason": "standalone_non_study_task"}, True),
            ("Hãy giải thích bằng kiến thức chung", [],
             {**general, "general_reason": "explicit_general_knowledge"}, True),
        )
        for question, history, verdict, expected in scenarios:
            with (
                self.subTest(question=question),
                patch.object(chat_service, "get_client", return_value=Mock()),
                patch.object(chat_service, "generate", return_value=json.dumps(verdict)) as router,
                patch.object(chat_service.MultiAgentOrchestrator, "general_chat_agent",
                             return_value=("Trả lời chung", "")) as general_chat,
            ):
                response = self.client.post("/api/chat", json={
                    "question": question, "history": history, "documentIds": [], "use_document_page_api": True,
                })
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()["answerFound"], expected)
                self.assertEqual(response.json()["citations"], [])
                if expected:
                    general_chat.assert_called_once()
                else:
                    general_chat.assert_not_called()
                    self.assertIn("chưa tìm được đủ căn cứ", response.json()["answer"])
                route_call = next(call for call in router.call_args_list if call.kwargs["operation"] == "chat_router")
                self.assertIn(question, route_call.args[2])
                for message in history:
                    self.assertIn(message["text"], route_call.args[2])

    def test_citations_and_summary_preserve_contract(self):
        citation = {"pageNumber": 2, "quote": "Nguồn", "documentId": 7, "documentName": "Bài học"}
        with (
            patch.object(chat_service, "get_client", return_value=Mock()),
            patch.object(legacy_chat_service, "get_client", return_value=Mock()),
            patch.object(chat_service, "generate", return_value="Tóm tắt"),
            patch.object(legacy_chat_service, "generate") as generate,
        ):
            generate.side_effect = [
                json.dumps({"intent": "RAG", "reason": "learning"}),
                json.dumps({"answer": "Nội dung", "citations": [citation, citation],
                            "hasSufficientInfo": True}),
                json.dumps({"is_faithful": True, "hallucinations": [], "score": 1.0})
            ]
            response = self.client.post("/api/chat", json={"question": "Nguồn", "history": [],
                "context": [{"pageNumber": 2, "text": "Nguồn", "documentId": 7, "documentName": "Bài học"}]})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["citations"], [citation])
            self.assertNotIn("promptSent", response.json())
            self.assertNotIn("condensedQuestion", response.json())
            response = self.client.post("/api/chat/summarize", json={"history": [{"sender": "user", "text": "Hỏi"}]})
            self.assertEqual(response.json(), {"summary": "Tóm tắt", "usage": []})

    def test_evaluator_failure_returns_api_error(self):
        with patch.object(chat_service, "get_client", return_value=Mock()), patch.object(
            chat_service, "generate"
        ) as generate, patch.object(chat_service.MultiAgentOrchestrator, "retrieval_agent", return_value=[
            {"documentId": 7, "documentName": "Lesson", "pageNumber": 1, "text": "Document text"},
        ]):
            generate.side_effect = [
                json.dumps({"intent": "RAG"}),
                json.dumps({"answer": "Unverified", "citations": [{"documentId": 7, "pageNumber": 1, "quote": "Document text"}], "hasSufficientInfo": True}),
                RuntimeError("Evaluator unavailable"),
            ]
            response = self.client.post("/api/chat", json={
                "question": "What does the document say?",
                "history": [],
                "use_document_page_api": True, "document_ids": [7],
            })
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("Unverified", response.text)

    def test_metadata_page_range_endpoint_fetches_only_requested_pages(self):
        from uuid import uuid4
        request_id = uuid4()
        progress_id = uuid4()
        source = {"documentId": 7, "documentName": "Lesson", "pageNumber": 2, "text": "Full page " * 1000}
        scope = chat_service.DEFAULT_SCOPE.model_copy(update={"mode": "page", "first_page": 2})
        citation = {"documentId": 7, "pageNumber": 2, "quote": "Full page"}
        page_response = Mock()
        page_response.read.return_value = json.dumps({"pages": [source]}).encode()
        with (
            patch.object(chat_service, "get_client"),
            patch.object(chat_service.MultiAgentOrchestrator, "route_agent", return_value=("RAG", scope)),
            patch.object(chat_service.MultiAgentOrchestrator, "retrieval_agent") as retrieve,
            patch.object(chat_service, "report_progress") as progress,
            patch.object(chat_service.urllib.request, "urlopen") as fetch,
            patch.object(chat_service, "generate") as generate,
        ):
            fetch.return_value.__enter__.return_value = page_response
            generate.side_effect = [
                json.dumps({"answer": "Explanation", "citations": [citation], "hasSufficientInfo": True}),
                json.dumps({"is_faithful": True, "hallucinations": [], "score": 1.0}),
            ]
            response = self.client.post("/api/chat", json={
                "question": "Explain page 2", "history": [], "space_id": 1,
                "document_ids": [7], "document_names": {"7": "Lesson"}, "use_document_page_api": True,
                "page_access_token": "scoped-token", "request_id": str(request_id), "progress_id": str(progress_id),
            })
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["answerFound"])
        self.assertEqual(json.loads(fetch.call_args.args[0].data), {
            "documentIds": [7], "firstPage": 2, "lastPage": None,
            "requestId": str(request_id), "token": "scoped-token",
        })
        self.assertIn(source["text"], generate.call_args_list[0].args[2])
        retrieve.assert_not_called()
        self.assertEqual([call.args for call in progress.call_args_list],
                         [(progress_id, stage) for stage in ("retrieving", "writing", "checking")])

    def test_terminal_logs_correlate_both_pipelines_and_gate_previews(self):
        from uuid import uuid4
        from loguru import logger

        question = "Câu hỏi riêng\n" + "x" * 490 + "hidden-tail"
        answer = "Câu trả lời riêng\nDòng thứ hai"
        for service, metadata in ((chat_service, True), (legacy_chat_service, False)):
            for include in (False, True):
                with self.subTest(metadata=metadata, include=include):
                    lines = []
                    sink = logger.add(lambda message: lines.append(message.record["message"]))
                    request_id = str(uuid4())
                    attempt_id = str(uuid4())
                    try:
                        with (
                            patch.object(settings, "chat_trace_include_questions", include),
                            patch.object(service, "get_client"),
                            patch.object(service.MultiAgentOrchestrator, "route_agent",
                                         return_value=("GENERAL", service.DEFAULT_SCOPE)),
                            patch.object(service.MultiAgentOrchestrator, "general_chat_agent",
                                         return_value=(answer, "prompt-secret")),
                        ):
                            response = self.client.post("/api/chat", json={
                                "request_id": request_id, "progress_id": attempt_id, "space_id": 4,
                                "question": question, "history": [], "use_document_page_api": metadata,
                            })
                    finally:
                        logger.remove(sink)
                    self.assertEqual(response.status_code, 200)
                    trace = [line for line in lines if f"request_id={request_id}" in line]
                    self.assertEqual(sum(line.startswith("chat.completed ") for line in trace), 1)
                    self.assertTrue(all(f'attempt_id="{attempt_id}"' in line for line in trace))
                    self.assertTrue(all(f'pipeline="{"metadata" if metadata else "legacy"}"' in line for line in trace))
                    output = "\n".join(trace)
                    self.assertIn('outcome="answered"', output)
                    self.assertNotIn("prompt-secret", output)
                    self.assertNotIn("hidden-tail", output)
                    self.assertEqual("Câu hỏi riêng" in output, include)
                    self.assertEqual("Câu trả lời riêng" in output, include)
                    self.assertTrue(all("\n" not in line for line in trace))

    def test_metadata_terminal_distinguishes_empty_retrieval_from_service_error(self):
        from loguru import logger

        for unavailable in (False, True):
            with self.subTest(unavailable=unavailable):
                messages = []
                sink = logger.add(lambda message: messages.append(message.record["message"]))
                try:
                    with (
                        patch.object(settings, "retrieval_enabled", True),
                        patch.object(chat_service, "get_client"),
                        patch.object(chat_service.MultiAgentOrchestrator, "route_agent",
                                     return_value=("RAG", chat_service.DEFAULT_SCOPE)),
                        patch.object(chat_service.MultiAgentOrchestrator, "fetch_pages", return_value=[]),
                        patch("app.services.retrieval_service.hybrid_retrieve", return_value=[],
                              side_effect=RuntimeError("private-provider-body") if unavailable else None),
                    ):
                        response = self.client.post("/api/chat", json={
                            "space_id": 4, "document_ids": [1], "question": "Find a detail",
                            "history": [], "use_document_page_api": True,
                        })
                finally:
                    logger.remove(sink)
                self.assertEqual(response.status_code, 503 if unavailable else 200)
                output = "\n".join(messages)
                self.assertNotIn("chat.synthesis", output)
                self.assertNotIn("private-provider-body", output)
                self.assertEqual("NO_RETRIEVAL_RESULT" in output, not unavailable)
                self.assertIn('outcome="error"' if unavailable else 'outcome="insufficient_evidence"', output)

    def test_chat_routes_only_return_json(self):
        paths = app.openapi()["paths"]
        self.assertEqual({path for path in paths if path.startswith("/api/chat")},
                         {"/api/chat", "/api/chat/summarize"})
        self.assertEqual(set(paths["/api/chat"]["post"]["responses"]["200"]["content"]),
                         {"application/json"})

    def test_every_pdf_page_is_sent_as_an_image_and_markdown_retained(self):
        writer = pypdf.PdfWriter()
        # Text, vector diagram with a footer, scan, and blank page.
        for body in (
            b"BT /F1 16 Tf 20 400 Td (Full text page) Tj ET",
            b"20 250 100 100 re S BT /F1 10 Tf 20 20 Td (Copyright) Tj ET",
        ):
            page = writer.add_blank_page(width=400, height=500)
            font = pypdf.generic.DictionaryObject({
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            })
            page[NameObject("/Resources")] = pypdf.generic.DictionaryObject({
                NameObject("/Font"): pypdf.generic.DictionaryObject({NameObject("/F1"): font}),
            })
            stream = DecodedStreamObject()
            stream.set_data(body)
            page[NameObject("/Contents")] = stream
        scan = io.BytesIO()
        with Image.new("RGB", (300, 300), "steelblue") as scan_image:
            scan_image.save(scan, "PDF")
        writer.add_page(pypdf.PdfReader(scan).pages[0])
        writer.add_blank_page(width=2400, height=3000)
        stream = io.BytesIO()
        writer.write(stream)
        markdown = "# Bảng\n| A | B |\n|---|---|\n| 1 | 2 |\n[MÔ TẢ SƠ ĐỒ / HÌNH ẢNH]\nBiểu đồ"
        sdk = Mock()
        sdk.with_options.return_value = sdk
        extracted = ["Full text page", markdown, "Scan content", "[Trang trắng]"]
        sdk.responses.create.side_effect = [SimpleNamespace(status="completed", output_text=text) for text in extracted]
        with (
            patch.object(parser_service, "get_client", return_value=sdk),
            patch.object(pypdf.PageObject, "extract_text", side_effect=AssertionError("Upload must use images")),
        ):
            response = self.client.post("/api/parse", files={"file": ("lesson.pdf", stream.getvalue(), "application/pdf")})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["pages"], [
            {"pageNumber": n, "text": text} for n, text in enumerate(extracted, 1)
        ])
        chunks = extract_semantic_chunks_from_pages(response.json()["pages"], 1, 2, "lesson.pdf")
        diagrams = [chunk for chunk in chunks if chunk.chunkType == "DIAGRAM"]
        self.assertEqual([(chunk.pageNumber, chunk.content) for chunk in diagrams],
                         [(2, "[MÔ TẢ SƠ ĐỒ / HÌNH ẢNH]\nBiểu đồ")])
        sdk.with_options.assert_called_once_with(timeout=25, max_retries=0)
        for call in sdk.responses.create.call_args_list:
            image, = call.kwargs["input"][0]["content"]
            self.assertEqual(image["type"], "input_image")
            prefix, png = image["image_url"].split(",", 1)
            self.assertEqual(prefix, "data:image/png;base64")
            with Image.open(io.BytesIO(base64.b64decode(png))) as rendered:
                self.assertEqual(rendered.format, "PNG")
                self.assertLessEqual(max(rendered.size), 2400)

    def test_failed_middle_page_retries_once_and_returns_no_partial_pages(self):
        writer = pypdf.PdfWriter()
        for _ in range(3):
            writer.add_blank_page(width=180, height=180)
        stream = io.BytesIO()
        writer.write(stream)
        sdk = Mock()
        sdk.with_options.return_value = sdk
        sdk.responses.create.side_effect = [
            SimpleNamespace(status="completed", output_text="First"),
            SimpleNamespace(status="completed", output_text=" "),
            openai_service.APIConnectionError(request=Mock()),
        ]
        with patch.object(parser_service, "get_client", return_value=sdk):
            response = self.client.post("/api/parse", files={"file": ("lesson.pdf", stream.getvalue(), "application/pdf")})
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("pages", response.json())
        self.assertEqual(sdk.responses.create.call_count, 3)
        retry_calls = sdk.responses.create.call_args_list[1:]
        self.assertEqual(retry_calls[0].kwargs["input"], retry_calls[1].kwargs["input"])

    def test_pdf_parse_http_deadline_does_not_wait_for_a_stuck_worker(self):
        release = Event()

        def stuck_parse(content):
            release.wait(timeout=5)
            return [{"pageNumber": 1, "text": "Late response"}]

        with (
            patch("app.api.v1.endpoints.parse.PARSE_TIMEOUT_SECONDS", 0.05),
            patch("app.api.v1.endpoints.parse.parse_pdf_images", side_effect=stuck_parse),
        ):
            try:
                response = self.client.post("/api/parse", files={"file": ("lesson.pdf", b"pdf", "application/pdf")})
            finally:
                release.set()
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("pages", response.json())

    def test_embedding_failures_never_upsert_partial_index(self):
        from app.api.v1.endpoints import index
        with patch.object(index, "get_client", return_value=Mock()), \
                patch.object(index, "embed", side_effect=RuntimeError("quota")), \
                patch.object(index.vector_store, "upsert_chunks") as upsert:
            response = self.client.post("/api/index", json={"documentId": 7, "spaceId": 1,
                "documentName": "Lesson", "pages": [{"pageNumber": 1, "text": "# Title\nUseful learning content."}]})
        self.assertEqual(response.status_code, 503)
        upsert.assert_not_called()

    def test_embedding_rejects_wrong_dimension_or_missing_items(self):
        sdk = Mock()
        for items in ([], [SimpleNamespace(index=0, embedding=[0.0] * 12)]):
            sdk.embeddings.create.return_value = SimpleNamespace(data=items)
            with self.assertRaises(RuntimeError):
                openai_service.embed(sdk, ["hello"])

    def test_reindex_is_idempotent_and_does_not_touch_old_collection(self):
        old = "mora_chunks"
        if not memory.collection_exists(old):
            memory.create_collection(old, vectors_config=VectorParams(size=3072, distance=Distance.COSINE))
        def chunk(name):
            return SemanticChunk(chunkId=name, documentId=17, spaceId=18, pageNumber=2,
                sectionPath="", chunkType="TEXT", content="test content", enrichedContent="test content", tokenCount=2)
        vector = [0.1] * 1536
        vector_store.upsert_chunks(18, 17, [chunk("a"), chunk("b")], [vector, vector])
        vector_store.upsert_chunks(18, 17, [chunk("a"), chunk("b")], [vector, vector])
        self.assertEqual(memory.count(vector_store.collection_name).count, 2)
        vector_store.upsert_chunks(18, 17, [chunk("a")], [vector])
        self.assertEqual(memory.count(vector_store.collection_name).count, 1)
        self.assertEqual(memory.get_collection(old).config.params.vectors.size, 3072)
        with self.assertRaises(ValueError):
            vector_store.upsert_chunks(18, 17, [chunk("a")], [[0.1] * 20])
        vector_store.bm25_store.clear()
        vector_store.search_sparse(18, "test")
        self.assertEqual(len(vector_store.bm25_store[18]["chunks"]), 1)

    def test_mismatched_collection_is_not_deleted(self):
        sdk = Mock()
        sdk.get_collections.return_value = SimpleNamespace(collections=[SimpleNamespace(name=vector_store.collection_name)])
        sdk.get_collection.return_value = SimpleNamespace(config=SimpleNamespace(params=SimpleNamespace(vectors=SimpleNamespace(size=3072))))
        with patch.object(vector_store, "client", sdk), self.assertRaises(ValueError):
            vector_store._ensure_collection()
        sdk.delete_collection.assert_not_called()

    def test_retrieval_cannot_start_before_migration_is_enabled(self):
        from app.services.retrieval_service import hybrid_retrieve
        with patch.object(settings, "retrieval_enabled", False), self.assertRaises(RuntimeError):
            hybrid_retrieve("question", 1, Mock())

    def test_missing_or_invalid_plan_uses_saved_pages_when_index_disabled_or_empty(self):
        source = {"pageNumber": 2, "text": "Saved lesson", "documentId": 7, "documentName": "Lesson"}
        citation = {"pageNumber": 2, "quote": source["text"], "documentId": 7}
        cases = [(False, None), (True, {"tasks": []}), (True, {"tasks": [{"action": "invalid"}]})]
        for enabled, plan in cases:
            with (
                self.subTest(enabled=enabled, plan=plan),
                patch.object(settings, "retrieval_enabled", enabled),
                patch.object(chat_service, "get_client", return_value=Mock()),
                patch("app.services.retrieval_service.hybrid_retrieve", return_value=[]) as retrieve,
                patch.object(chat_service, "generate") as generate,
                patch.object(chat_service.MultiAgentOrchestrator, "fetch_pages", return_value=[source]),
            ):
                generate.side_effect = [
                    json.dumps({"intent": "RAG", "evidence_plan": plan}),
                    json.dumps({"answer": "Saved lesson", "citations": [citation], "hasSufficientInfo": True}),
                    json.dumps({"is_faithful": True, "hallucinations": [], "score": 1}),
                ]
                response = self.client.post("/api/chat", json={
                    "question": "Saved lesson", "spaceId": 1, "documentIds": [7], "history": [],
                    "use_document_page_api": True,
                })
                self.assertEqual(response.status_code, 200)
                self.assertTrue(response.json()["answerFound"])
                self.assertEqual([row["documentId"] for row in response.json()["citations"]], [7])
                self.assertEqual(retrieve.call_count, int(enabled))
                if enabled:
                    self.assertEqual(retrieve.call_args.kwargs["document_ids"], [7])

    def test_missing_plan_does_not_mask_index_errors_with_saved_pages(self):
        with (
            patch.object(settings, "retrieval_enabled", True),
            patch.object(chat_service, "get_client", return_value=Mock()),
            patch.object(chat_service, "generate", return_value='{"intent": "RAG"}') as generate,
            patch("app.services.retrieval_service.hybrid_retrieve", side_effect=TimeoutError),
        ):
            response = self.client.post("/api/chat", json={
                "question": "Saved lesson", "spaceId": 1, "documentIds": [7], "history": [],
                "use_document_page_api": True,
            })
        self.assertEqual(response.status_code, 503)
        generate.assert_called_once()

    def test_missing_plan_rejects_quotes_from_the_wrong_page(self):
        with (
            patch.object(chat_service, "get_client", return_value=Mock()),
            patch.object(chat_service, "generate") as generate,
            patch.object(chat_service.MultiAgentOrchestrator, "fetch_pages", return_value=[
                {"pageNumber": 2, "text": "Saved lesson", "documentId": 7},
            ]),
        ):
            bad_answer = json.dumps({
                "answer": "Saved lesson", "hasSufficientInfo": True,
                "citations": [{"documentId": 7, "pageNumber": 3, "quote": "Saved lesson"}],
            })
            generate.side_effect = [json.dumps({"intent": "RAG"}), bad_answer, bad_answer]
            response = self.client.post("/api/chat", json={
                "question": "Saved lesson", "documentIds": [7], "history": [],
                "use_document_page_api": True,
            })
        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.json()["answerFound"])
        self.assertEqual(response.json()["citations"], [])
        self.assertEqual([call.kwargs["operation"] for call in generate.call_args_list],
                         ["chat_router", "rag_generation", "rag_generation"])

    def test_missing_plan_can_ask_about_an_ambiguous_subject(self):
        notice = "Bạn muốn hỏi về khái niệm nào?"
        with (
            patch.object(chat_service, "get_client", return_value=Mock()),
            patch.object(chat_service, "generate", return_value=json.dumps({
                "intent": "RAG", "subject_clarification": notice,
            })) as generate,
            patch.object(chat_service.MultiAgentOrchestrator, "retrieval_agent") as retrieve,
        ):
            response = self.client.post("/api/chat", json={
                "question": "Nó là gì?", "documentIds": [7], "history": [], "use_document_page_api": True,
            })
        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.json()["answerFound"])
        self.assertEqual(response.json()["answer"], notice)
        retrieve.assert_not_called()
        generate.assert_called_once()

    def test_chat_uses_saved_pages_while_vector_migration_is_disabled(self):
        context = [{"pageNumber": 2, "text": "Saved lesson", "documentId": 7}]
        with patch.object(settings, "retrieval_enabled", False), \
                patch.object(legacy_chat_service, "get_client", return_value=Mock()), \
                patch("app.services.retrieval_service.hybrid_retrieve") as retrieve:
            result = legacy_chat_service.MultiAgentOrchestrator().retrieval_agent(
                "question", space_id=1, raw_context=context, document_ids=[7])
        self.assertEqual(result, context)
        retrieve.assert_not_called()

    def test_empty_allowed_document_list_never_searches_stale_vectors(self):
        with patch.object(settings, "retrieval_enabled", True), \
                patch.object(chat_service, "get_client", return_value=Mock()), \
                patch.object(chat_service, "generate") as generate, \
                patch("app.services.retrieval_service.hybrid_retrieve") as retrieve:
            generate.side_effect = [json.dumps({"intent": "RAG", "reason": "learning"}), "General answer"]
            response = self.client.post("/api/chat", json={"question": "Question", "history": [],
                                       "space_id": 1, "document_ids": [], "context": [], "use_document_page_api": True})
        self.assertEqual(response.status_code, 200)
        retrieve.assert_not_called()
        self.assertEqual(response.json()["citations"], [])

    def test_slow_pdf_parsing_does_not_block_other_requests(self):
        started, release = Event(), Event()
        def slow_parse(content):
            started.set()
            release.wait(timeout=5)
            return [{"pageNumber": 1, "text": "Parsed"}]
        with patch("app.api.v1.endpoints.parse.parse_pdf_images", side_effect=slow_parse), \
                TestClient(app) as client, ThreadPoolExecutor(max_workers=2) as pool:
            parse = pool.submit(client.post, "/api/parse", files={"file": ("lesson.pdf", b"pdf", "application/pdf")})
            try:
                self.assertTrue(started.wait(timeout=3))
                hello = pool.submit(client.get, "/api/hello")
                self.assertEqual(hello.result(timeout=2).status_code, 200)
            finally:
                release.set()
            self.assertEqual(parse.result(timeout=3).status_code, 200)


if __name__ == "__main__":
    unittest.main()
