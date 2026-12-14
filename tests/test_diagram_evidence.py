import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from app.schemas.chat import ChatRequest
from app.services import chat_service as chat
from app.services.diagram_evidence import diagram_sources, direct_ids
from app.services.diagram_layout import paired_events, layout_notes
from app.services.evidence_plan import EvidenceResult


class DiagramEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.question = "Trong hình Flow2 bên phải, bên nhận làm gì khi bước B3 lỗi?"
        self.sources = [
            dict(documentId=7, pageNumber=3, chunkId="fig", chunkType="DIAGRAM", text="Hai nhánh"),
            dict(documentId=7, pageNumber=1, chunkId="theory", chunkType="TEXT", text="Có thể thử lại."),
        ]
        self.chunks = [self.chunk("fig", "Hai nhánh", chunkType="DIAGRAM"),
                       self.chunk("right", "B3 lỗi\nThử lại."),
                       self.chunk("left", "B3 lỗi\nDừng.")]

    def chunk(self, cid, text, **changes):
        fields = dict(documentId=7, spaceId=5, pageNumber=3, documentName="doc.pdf", chunkId=cid,
                      chunkType="TEXT", content=text, sectionPath="Flow2 > bên nhận")
        return SimpleNamespace(**{**fields, **changes})

    def test_distinct_sources_keep_original_text_and_scope(self):
        extras = [self.chunk(str(i), "B3 lỗi", **change) for i, change in enumerate([
            {"documentId": 8}, {"spaceId": 4}, {"pageNumber": 4}, {"sectionPath": "Flow3 > bên nhận"},
            {"sectionPath": "Flow2 > bên gửi"}, {"chunkType": "TABLE"},
        ])]
        existing = dict(self.sources[1], chunkId="left", pageNumber=3, text="B3 lỗi\nDừng.")
        result = diagram_sources(self.question, self.sources + [existing], self.chunks + extras, 5, 2000)
        self.assertEqual(direct_ids(result), ["S3", "S4"])
        self.assertEqual(result[3]["text"], self.chunks[1].content)
        self.assertNotIn("diagramEvidence", existing)

    def test_positions_follow_coordinates_not_chunk_order(self):
        lines = [("Thử lại.", 700, 280, 12), ("B3 lỗi", 250, 310, 12),
                 ("Dừng.", 250, 290, 12), ("B3 lỗi", 700, 300, 12)]
        notes = layout_notes(paired_events(lines, 960, 540))
        self.chunks[0].diagramLayout = notes
        for side, expected in [("trái", "left"), ("phải", "right")]:
            for sources in [self.sources, [dict(self.sources[1], pageNumber=3,
                                                chunkId="left", text=self.chunks[2].content)]]:
                result = diagram_sources(self.question.replace("phải", side), sources, self.chunks[::-1], 5, 2000)
                chosen, = [s for s in result if s.get("diagramEvidence")]
                self.assertEqual(chosen["chunkId"], expected)
                self.assertEqual(chosen["diagramPosition"], side)
                self.assertNotIn("Vị trí PDF", chosen["text"])

    def test_vertical_alignment_and_ambiguous_neighbours(self):
        lines = [("C1 lỗi", 250, 510, 10), ("Dừng", 250, 490, 10),
                 ("C1 lỗi", 250, 230, 10), ("Tiếp tục", 250, 210, 10)]
        self.assertEqual(paired_events(lines, 900, 600),
                         [("trên", "C1 lỗi", "Dừng"), ("dưới", "C1 lỗi", "Tiếp tục")])
        self.assertFalse(paired_events(lines + [("Khác", 255, 212, 10)], 900, 600))
        self.assertFalse(paired_events(lines[:-1], 900, 600))

    def test_parsed_layout_must_match_both_event_sequences(self):
        for response, expected in [("Thử lại.", 1), ("Chưa rõ", 2)]:
            text = "Hai nhánh\n" + layout_notes([("trái", "B3 lỗi", "Dừng."), ("phải", "B3 lỗi", response)])
            self.chunks[0].content = self.sources[0]["text"] = text
            result = diagram_sources(self.question, self.sources, self.chunks, 5, 2000)
            self.assertEqual(len(direct_ids(result)), expected)

    def test_unresolved_branch_is_not_an_answer(self):
        responses = [
            dict(hasSufficientInfo=False, answer="", citations=[], insufficientEvidence=dict(
                reason="ambiguous_evidence", missingInformation="bước B3", suggestion="clarify"))
        ]
        with (
            patch.object(chat, "get_client"),
            patch.object(chat.MultiAgentOrchestrator, "route_agent", return_value=("RAG", chat.DEFAULT_SCOPE)),
            patch.object(chat, "execute_plan", return_value=EvidenceResult(sources=self.sources)),
            patch.dict("sys.modules", {"app.services.vector_service": SimpleNamespace(
                vector_store=SimpleNamespace(bm25_store={5: {"chunks": self.chunks}}))}),
            patch.object(chat, "generate", side_effect=list(map(json.dumps, responses))),
        ):
            result = chat.generate_chat_response(ChatRequest(
                question=self.question, space_id=5, history=[], document_ids=[7]))
            self.assertFalse(result.answerFound)
            self.assertFalse(result.citations)

    def test_no_expansion_for_uncertain_match_or_exceeded_budget(self):
        for query, chunks, budget in [
            ("Nguyên lý Flow2 khi B3 lỗi?", self.chunks, 2000),
            ("Hình Flow3 ở bước B3?", self.chunks, 2000),
            (self.question, self.chunks[1:], 2000),
            (self.question, self.chunks, 300),
            (self.question, [self.chunk("fig", "stale", chunkType="DIAGRAM"), *self.chunks[1:]], 2000),
        ]:
            self.assertEqual(diagram_sources(query, self.sources, chunks, 5, budget), self.sources)

    def test_theory_only_triggers_bounded_retry(self):
        theory = dict(hasSufficientInfo=True, answer="Thử lại.",
                      citations=[dict(sourceId="S2", quote="Có thể thử lại.")])
        repair = dict(theory, citations=[dict(sourceId="S4", quote="B3 lỗi\nThử lại.")])
        passed = dict(is_complete=True, missing_points=[], numerical_consistency="not_applicable",
                      numerical_errors=[], is_faithful=True, score=1, hallucinations=[])
        for responses, success in [([theory, repair, passed], True), ([theory, theory], False)]:
            with (
                patch.object(chat, "get_client"),
                patch.object(chat.MultiAgentOrchestrator, "route_agent", return_value=("RAG", chat.DEFAULT_SCOPE)),
                patch.object(chat, "execute_plan", return_value=EvidenceResult(sources=self.sources)),
                patch.dict("sys.modules", {"app.services.vector_service": SimpleNamespace(
                    vector_store=SimpleNamespace(bm25_store={5: {"chunks": self.chunks}}))}),
                patch.object(chat, "generate", side_effect=list(map(json.dumps, responses))) as generate,
            ):
                result = chat.generate_chat_response(ChatRequest(
                    question=self.question, space_id=5, history=[], document_ids=[7]))
                self.assertEqual(result.answerFound, success)
                self.assertEqual([c.pageNumber for c in result.citations], [3] if success else [])
                self.assertIn("missing_diagram_evidence", generate.call_args_list[1].args[2])
                self.assertEqual(generate.call_count, len(responses))
