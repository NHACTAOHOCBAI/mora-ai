import json
import unittest
import unicodedata
from unittest.mock import Mock, patch

from app.schemas.chat import ChatRequest
from app.services import chat_service as chat
from app.services.evidence_plan import EvidenceResult
from app.services.document_context import DIAGRAM_LABEL, check_citations, verified_citations


def source(page, text, kind="TEXT"):
    return dict(documentId=7, documentName="slide.pdf", pageNumber=page, text=text, chunkType=kind)


class CitationTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(chat, "_revise_grounded_answer",
                                       side_effect=lambda agent, question, history, answer, *args: answer))
        self.sentence = "Gửi lại pkt1 khi hết thời gian."
        self.sources = [
            source(4, "Dùng bộ định thời (timer)."),
            source(5, f"{DIAGRAM_LABEL}\nTình huống mất gói.\n{self.sentence}", "DIAGRAM"),
            source(5, "Một tình huống khác."),
        ]

    def test_diagram_quotes_with_or_without_label(self):
        for prefix in ("", DIAGRAM_LABEL + "\n"):
            quote = unicodedata.normalize("NFD", prefix + self.sentence.replace(" ", "  \n"))
            valid, errors = check_citations([dict(sourceId="S2", quote=quote)], self.sources)
            self.assertEqual(errors, [])
            self.assertEqual(valid[0]["quote"], DIAGRAM_LABEL + " " + self.sentence)
            self.assertEqual(valid[0]["pageNumber"], 5)
            self.assertEqual(valid[0]["documentId"], 7)

    def test_reject_wrong_metadata_invented_text_and_wrong_chunk(self):
        for fields, reason in [
            (dict(sourceId="S99"), "unknown_source"),
            (dict(sourceId="S2", pageNumber=4), "source_metadata_mismatch"),
            (dict(sourceId="S2", documentId=9), "source_metadata_mismatch"),
            (dict(sourceId="S2", documentName="other"), "source_metadata_mismatch"),
            (dict(sourceId="S3"), "quote_not_found"),
            (dict(sourceId="S2", quote="Gửi lại pkt0"), "quote_not_found"),
            (dict(sourceId="S1", quote=DIAGRAM_LABEL + " Dùng bộ định thời"), "quote_not_found"),
            (dict(sourceId="S2", quote=DIAGRAM_LABEL), "empty_quote"),
            (dict(documentId=7, pageNumber=4, quote=" "), "empty_quote"),
            (dict(documentId=7, pageNumber=12), "page_not_found"),
            (dict(documentId=8, pageNumber=5), "document_not_found"),
        ]:
            with self.subTest(fields=fields):
                valid, errors = check_citations([{"quote": self.sentence, **fields}], self.sources)
                self.assertEqual(valid, [])
                self.assertEqual(errors[0]["reason"], reason)

    def test_initial_case_restores_source_text_without_relaxing_other_checks(self):
        fragment = "các gói pkt3, pkt4, pkt5 được nhận trước pkt2 và được đệm."
        diagram = source(19, f"{DIAGRAM_LABEL} Bên nhận, {fragment} Sau đó nhận pkt2.", "DIAGRAM")
        prose = source(15, "Đoạn văn ghi: Khi nhận ACK, bên gửi chuyển gói.")
        sources = [diagram, prose]
        title_case = fragment[0].upper() + fragment[1:]
        valid, errors = check_citations([
            dict(sourceId="S1", quote=title_case),
            dict(sourceId="S1", quote=f"{DIAGRAM_LABEL} {title_case}"),
            dict(sourceId="S2", quote="khi nhận ACK, bên gửi chuyển gói."),
        ], sources)
        self.assertEqual(errors, [])
        self.assertEqual([item["quote"] for item in valid],
                         [f"{DIAGRAM_LABEL} {fragment}"] * 2 + ["Khi nhận ACK, bên gửi chuyển gói."])
        for citation in [
            dict(sourceId="S1", quote=title_case.replace("pkt3", "pkt30")),
            dict(sourceId="S1", quote=title_case.replace("gói", "Gói")),
            dict(sourceId="S1", quote="Các gói pkt3, pkt4, pkt5. Sau đó nhận pkt2."),
            dict(sourceId="S2", quote=title_case),
        ]:
            with self.subTest(citation=citation):
                valid, errors = check_citations([citation], sources)
                self.assertEqual(valid, [])
                self.assertEqual(errors[0]["reason"], "quote_not_found")

    def test_added_list_marker_restores_source_but_does_not_join_excerpts(self):
        release = "Khi pkt2 được nhận, bên nhận chuyển pkt2–pkt5 lên ứng dụng."
        diagram = source(19, f"{DIAGRAM_LABEL} Bên nhận đệm các gói. {release}", "DIAGRAM")
        io = source(15, "- Có bộ đệm cục bộ.\n- Có trình điều khiển.\n- CPU di chuyển dữ liệu.")
        number = source(5, "Giá trị 5 cm, mã pkt10.")
        sources = [diagram, io, number]
        valid, errors = check_citations([
            dict(sourceId="S1", quote=f"- {release}"),
            dict(sourceId="S1", quote=f"{DIAGRAM_LABEL} - {release}"),
            dict(sourceId="S2", quote="- Có bộ đệm cục bộ."),
        ], sources)
        self.assertEqual(errors, [])
        self.assertEqual([item["quote"] for item in valid],
                         [f"{DIAGRAM_LABEL} {release}"] * 2 + ["- Có bộ đệm cục bộ."])
        for citation in [
            dict(sourceId="S2", quote="- Có bộ đệm cục bộ. CPU di chuyển dữ liệu."),
            dict(sourceId="S1", quote=f"- {release.replace('pkt2', 'pkt1')}"),
            dict(sourceId="S2", quote=f"- {release}"),
            dict(sourceId="S3", quote="- 5 cm"),
            dict(sourceId="S3", quote="- mã pkt1"),
        ]:
            with self.subTest(citation=citation):
                valid, errors = check_citations([citation], sources)
                self.assertEqual(valid, [])
                self.assertEqual(errors[0]["reason"], "quote_not_found")

    def test_split_complete_bullets_only_in_original_source_order(self):
        first = "Trình điều khiển thiết bị có bộ đệm cục bộ."
        last = "CPU di chuyển dữ liệu giữa bộ nhớ chính và bộ đệm."
        bullets = f"- {first}\n- Thiết bị chạy đồng thời.\n- {last}"
        sources = [source(15, bullets), source(16, f"- {last}"), source(19, f"{DIAGRAM_LABEL}\n{bullets}", "DIAGRAM")]
        joined = f"{first} - {last}"
        for sid, label in (("S1", ""), ("S3", DIAGRAM_LABEL + " ")):
            with self.subTest(sid=sid):
                valid, errors = check_citations([dict(sourceId=sid, quote=label + joined)], sources)
                self.assertEqual(errors, [])
                self.assertEqual([item["quote"] for item in valid], [label + first, label + last])
                self.assertTrue(all(item["sourceId"] == sid for item in valid))
        for citation in (
            dict(sourceId="S1", quote=f"{last} - {first}"),
            dict(sourceId="S1", quote=joined.replace("CPU", "GPU")),
            dict(sourceId="S1", quote=f"có bộ đệm cục bộ. - {last}"),
            dict(sourceId="S2", quote=joined),
            dict(documentId=7, pageNumber=15, quote=joined),
            dict(sourceId="S1", documentId=8, quote=joined),
        ):
            with self.subTest(citation=citation):
                valid, errors = check_citations([citation], sources)
                self.assertEqual(valid, [])
                self.assertIn(errors[0]["reason"], {"quote_not_found", "source_metadata_mismatch"})

    def test_adjacent_bullets_with_omitted_markers(self):
        first = "Mở van cấp nước."
        middle = "Kiểm tra áp suất 2 bar."
        last = "Đóng van xả."
        body = f"Chuẩn bị\n  - {first}\n  - {middle}\n  - {last}"
        quote = f"{first} {middle} {last}"
        for kind, label in (("TEXT", ""), ("DIAGRAM", DIAGRAM_LABEL + " ")):
            with self.subTest(kind=kind):
                valid, errors = check_citations([dict(sourceId="S1", quote=label + quote)],
                                               [source(5, label + "\n" + body, kind)])
                self.assertEqual(errors, [])
                self.assertEqual([c["quote"] for c in valid], [label + line for line in (first, middle, last)])
        for text, fragment in [
            (body, f"{first} {last}"),
            (body, f"{last} {middle}"),
            (body, quote.replace("2 bar", "3 bar")),
            (body.replace("  - Kiểm", "    - Kiểm"), quote),
            (body.replace("  - Kiểm", "\n  - Kiểm"), quote),
        ]:
            with self.subTest(fragment=fragment):
                valid, errors = check_citations([dict(sourceId="S1", quote=fragment)], [source(5, text)])
                self.assertEqual(valid, [])
                self.assertEqual(errors[0]["reason"], "quote_not_found")

    def test_legacy_and_exact_numbers(self):
        table = source(8, "| Vải | 0,53 |", "TABLE")
        cite = dict(documentId=7, pageNumber=8, quote="0,53")
        self.assertEqual(verified_citations([cite], [table]), [dict(cite, documentName="slide.pdf")])
        for wrong in ("0,54", "0,5", "53"):
            self.assertEqual(verified_citations([dict(cite, quote=wrong)], [table]), [])

    def test_repair_quote_and_separate_evaluator_sources(self):
        calls = []
        question = "Trong hình, gói nào được gửi lại?"

        def generate(client, model, prompt, instructions, schema, operation):
            calls.append(operation)
            if operation == "chat_router":
                return json.dumps({"intent": "RAG", "resolved_query": question})
            if operation == "rag_generation":
                self.assertIn("[S2] DIAGRAM", prompt)
                retry = calls.count(operation) == 2
                if retry:
                    self.assertIn("quote_not_found", prompt)
                    self.assertIn("previousAnswer", prompt)
                    self.assertIn("pkt0", prompt)
                return json.dumps(dict(answer="pkt1", hasSufficientInfo=True, citations=[
                    dict(sourceId="S2", quote=self.sentence if retry else "Gửi lại pkt0")
                ]))
            payload = json.loads(prompt)
            self.assertEqual(payload["question"], question)
            self.assertEqual([s["sourceId"] for s in payload["citedSources"]], ["S2"])
            self.assertEqual([s["sourceId"] for s in payload["otherContext"]], ["S1", "S3"])
            self.assertEqual(payload["citations"][0]["pageNumber"], 5)
            return json.dumps(dict(is_complete=True, missing_points=[], numerical_consistency="not_applicable", numerical_errors=[], is_faithful=True, score=1, hallucinations=[]))

        with (
            patch.object(chat, "get_client", return_value=Mock()),
            patch.object(chat, "generate", side_effect=generate),
            patch.object(chat.MultiAgentOrchestrator, "retrieval_agent", return_value=self.sources),
        ):
            result = chat.generate_chat_response(ChatRequest(
                question=question, history=[], document_ids=[7], document_names={7: "slide.pdf"},
            ))
        self.assertTrue(result.answerFound)
        self.assertEqual(result.citations[0].pageNumber, 5)
        self.assertNotIn("sourceId", result.citations[0].model_dump())
        self.assertEqual(calls, ["chat_router", "rag_generation", "rag_generation", "rag_evaluation"])

    def test_buffer_retry_keeps_valid_quote_and_adds_separate_grounded_quote(self):
        io_quote = "CPU di chuyển dữ liệu giữa bộ nhớ chính và bộ đệm cục bộ."
        buffer_quote = "Bên nhận đệm pkt3, pkt4 và pkt5."
        release_quote = "Khi nhận pkt2, bên nhận chuyển pkt2–pkt5 lên ứng dụng."
        network = dict(
            source(19, f"{DIAGRAM_LABEL}\n{buffer_quote}\nBên gửi chờ ACK.\n{release_quote}", "DIAGRAM"),
            documentId=8,
        )
        sources = [source(15, io_quote), network]
        question = "CPU chuyển dữ liệu đi đâu và bên nhận Selective Repeat giữ các gói đệm đến khi nào?"
        previous = [dict(sourceId="S1", quote=io_quote), dict(sourceId="S2", quote=release_quote)]
        draft = dict(answer=f"{io_quote} {buffer_quote} {release_quote}", hasSufficientInfo=True)
        repaired = [*previous, dict(sourceId="S2", quote=buffer_quote)]
        accepted = dict(is_complete=True, missing_points=[], is_faithful=True, score=1,
                        hallucinations=[], numerical_consistency="not_applicable", numerical_errors=[])
        rejected = dict(accepted, is_complete=False, is_faithful=False,
                        missing_points=["S2: Cần dẫn đoạn cho biết các gói nào được đệm."])
        bad_quote = dict(sourceId="S2", quote=f"{buffer_quote} {release_quote}")
        valid, errors = check_citations([previous[0], bad_quote], sources)
        self.assertEqual([item["documentId"] for item in valid], [7])
        self.assertEqual(errors[0]["reason"], "quote_not_found")
        with (
            patch.object(chat, "get_client", return_value=Mock()),
            patch.object(chat.MultiAgentOrchestrator, "route_agent", return_value=("RAG", chat.DEFAULT_SCOPE)),
            patch.object(chat, "execute_plan", return_value=EvidenceResult(
                sources=sources, required_documents={7, 8})),
            patch.object(chat, "generate", side_effect=list(map(json.dumps, [
                dict(draft, citations=previous), rejected, dict(draft, citations=repaired), accepted,
            ]))) as generate,
        ):
            result = chat.generate_chat_response(ChatRequest(question=question, history=[], document_ids=[7, 8]))
        self.assertTrue(result.answerFound)
        self.assertEqual([item.pageNumber for item in result.citations], [15, 19])
        final_qc = json.loads(generate.call_args_list[3].args[2])
        self.assertEqual([item["sourceId"] for item in final_qc["citations"]], ["S1", "S2", "S2"])
        self.assertIn(buffer_quote, result.citations[1].quote)
        self.assertIn(release_quote, result.citations[1].quote)
        synthesis, retry = generate.call_args_list[0], generate.call_args_list[2]
        self.assertIn("hai mục citations, kể cả khi cùng sourceId", synthesis.args[3])
        self.assertIn('"previousCitations": ' + json.dumps(previous, ensure_ascii=False), retry.args[2])
        self.assertIn("Giữ nguyên từng đoạn", retry.args[3])
        self.assertIn("bổ sung mục citations riêng", retry.args[3])

    def test_retry_feedback_does_not_truncate_a_verified_quote(self):
        quote = "Đoạn nguồn xác nhận chi tiết. " * 10
        quote = quote.strip()
        self.assertGreater(len(quote), 240)
        feedback = chat._retry_feedback("", (), citations=[
            dict(sourceId="S1", quote=f"{DIAGRAM_LABEL} {quote}"),
            dict(sourceId="S2", quote=quote * 2),
        ])
        self.assertEqual(feedback["previousCitations"], [dict(sourceId="S1", quote=quote)])

    def test_figure_and_mechanism_retry_use_evaluator_feedback(self):
        for question, sources, previous, repair, feedback in [
            ("Trong hình bên phải, phản hồi gì?",
             [source(1, "Gửi ACK cho gói cuối cùng."),
              source(2, DIAGRAM_LABEL + " Hình phải ghi ACK0.", "DIAGRAM")],
             "Gửi ACK cho gói cuối cùng.", "Hình phải ghi ACK0.", "Cần dẫn hình bên phải."),
            ("Khi hết thời gian chờ thì làm gì?",
             [source(4, "Truyền lại gói."), source(4, "Dùng timer để truyền lại gói.")],
             "Truyền lại gói.", "Dùng timer để truyền lại gói.", "Thiếu cơ chế định thời."),
        ]:
            with (
                self.subTest(question=question),
                patch.object(chat, "get_client", return_value=Mock()),
                patch.object(chat.MultiAgentOrchestrator, "retrieval_agent", return_value=sources),
                patch.object(chat, "generate", side_effect=list(map(json.dumps, [
                    {"intent": "RAG", "resolved_query": question},
                    {"answer": previous, "hasSufficientInfo": True,
                     "citations": [{"sourceId": "S1", "quote": previous}]},
                    {"is_complete": True, "missing_points": [], "numerical_consistency": "not_applicable", "numerical_errors": [], "is_faithful": False, "score": 0.6, "hallucinations": [feedback]},
                    {"answer": repair, "hasSufficientInfo": True,
                     "citations": [{"sourceId": "S2", "quote": repair}]},
                    {"is_complete": True, "missing_points": [], "numerical_consistency": "not_applicable", "numerical_errors": [], "is_faithful": True, "score": 0.9, "hallucinations": []},
                ]))) as generate,
            ):
                result = chat.generate_chat_response(ChatRequest(
                    question=question, history=[], document_ids=[7], document_names={7: "slide.pdf"},
                ))
                self.assertIn(feedback, generate.call_args_list[3].args[2])
                self.assertEqual(result.answer, repair)
                self.assertEqual(result.citations[0].pageNumber, sources[1]["pageNumber"])
                self.assertEqual(generate.call_count, 5)
