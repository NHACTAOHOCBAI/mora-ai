import json
import unittest
import unicodedata
from unittest.mock import Mock, patch

from app.schemas.chat import ChatRequest
from app.services import chat_service as chat
from app.services.document_context import DIAGRAM_LABEL, check_citations, verified_citations


def source(page, text, kind="TEXT"):
    return dict(documentId=7, documentName="slide.pdf", pageNumber=page, text=text, chunkType=kind)


class CitationTests(unittest.TestCase):
    def setUp(self):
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
