import json
import unittest
import unicodedata
from unittest.mock import Mock, patch

from app.core.eval_trace import _capture, eval_span
from app.services import retrieval_service as retrieval
from app.schemas.chunk import SemanticChunk
from app.services.document_context import check_citations
from app.services.table_evidence import attach_table_context, match_table, select_evidence
from app.services.table_validation import prepare_tables, validate_lookup


def table(cid, title="Định mức", page=2, row="Khoen móc"):
    content = f"| Tên | SL |\n|---|---:|\n| {row} | 2 |"
    return dict(chunkType="TABLE", chunkId=cid, content=content, sectionPath=title,
                documentId=1, pageNumber=page, enrichedContent=f"[{title}]\n{content}")


class TableEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.hit = table("doc_1_p2_tbl_8", "Kích thước")
        self.hit["content"] = "| Tên | L | XL | Dung sai |\n|---|---|---|---|\n| Dài áo | 24 | 26 | ±1 |"
        self.data = SemanticChunk(**self.hit, spaceId=14, tokenCount=30)
        self.header = self.data.model_copy(update={
            "chunkId": "doc_1_p2_tbl_7", "content": "| Công ty: X | Mã hàng: A12<br>Loại: áo |",
        })
        self.unit = self.data.model_copy(update={
            "chunkId": "doc_1_p2_chk_9", "chunkType": "TEXT", "content": "Đơn vị đo: cm",
        })

    def test_same_page_context_survives_numeric_validation(self):
        hit, = attach_table_context([self.hit], [self.unit, self.data, self.header], 14)
        self.assertEqual(hit["content"], "Mã hàng: A12\nĐơn vị đo: cm\n" + self.hit["content"])
        self.assertEqual(self.data.content, self.hit["content"])
        self.assertEqual(set(hit["tableContext"]["chunkIds"]), {self.unit.chunkId, self.header.chunkId})
        sources = [dict(hit, text=hit["content"])]
        quotes = ["Mã hàng: A12", "Đơn vị đo: cm", "Mã hàng: A12 Đơn vị đo: cm",
                  "Đơn vị đo: cm | Tên |", "Mã hàng: A13"]
        verified, rejected = check_citations([dict(sourceId="S1", quote=q) for q in quotes], sources)
        self.assertEqual([c["quote"] for c in verified], quotes[:2])
        self.assertEqual(len(rejected), 3)
        question = "Dài áo cỡ XL và dung sai?"
        tables = prepare_tables(question, sources, 12000)
        for answer, reason in [("26 cm ±1 cm", "verified_value"), ("24 cm", "table_value_mismatch"),
                               ("26 cm ±1 mm", "table_unit_mismatch"),
                               ("26 mm", "table_unit_mismatch"), ("26 cm ±2 cm", "table_tolerance_mismatch")]:
            result = validate_lookup(question, answer, sources, tables, [{"sourceId": "S1"}])
            self.assertEqual(result[1], reason)

    def test_table_metadata_cannot_cross_scope_or_non_adjacent_sources(self):
        for update in ({"spaceId": 15}, {"documentId": 2}, {"pageNumber": 3}, {"chunkType": "DIAGRAM"},
                       {"chunkId": "doc_1_p2_chk_2"}, {"sectionPath": "Other"}):
            page = [self.data, self.unit.model_copy(update=update)]
            self.assertEqual(attach_table_context([self.hit], page, 14), [self.hit])

    def test_conflicting_metadata_multiple_tables_and_stale_cache(self):
        for extra in [self.data.model_copy(update={"chunkId": "doc_1_p2_tbl_10"}),
                      self.unit.model_copy(update={"chunkId": "doc_1_p2_chk_10", "content": "Mã hàng: B34"}),
                      self.unit.model_copy(update={"chunkId": "doc_1_p2_chk_10", "content": "Đơn vị đo: m"})]:
            page = [self.data, self.header, self.unit, extra]
            self.assertEqual(attach_table_context([self.hit], page, 14), [self.hit])
        changed = dict(self.hit, content=self.hit["content"].replace("26", "30"))
        self.assertEqual(attach_table_context([changed], [self.data, self.unit], 14), [changed])

    def test_long_table_original_preserved(self):
        t = table("a")
        t["content"] = ("| Tên | L | XL | Dung sai |\n|---|---|---|---|\n"
                        + "| Cổ | 30 | 31 | ±1 |\n" * 150
                        + "| Dài áo yếm trước | 24 | 26 | ±1 |")
        original = t.copy()
        match = match_table(unicodedata.normalize("NFD", "DÀI áo yếm trước XL?"), t)
        self.assertIn("24 | 26 | ±1", match.passage)
        self.assertIn("L | XL | Dung sai", match.passage)
        self.assertNotIn("Cổ", match.passage)
        self.assertEqual(t, original)

    def test_codes_and_row_limit(self):
        t = table("a", row="Chỉ cotton 60/3")
        t["content"] += "\n| Vải xanh | 0,53 |" * 6
        self.assertIn("60/3", match_table("chỉ may 60/3?", t).passage)
        self.assertEqual(match_table("vải xanh", t).passage.count("0,53"), 3)

    def test_no_signal_keeps_rank(self):
        self.assertIsNone(match_table("sản phẩm", table("a", row="Sản phẩm")))
        self.assertIsNone(match_table("khoen móc", dict(table("a"), content="| Khoen móc |")))
        self.assertIsNone(match_table("khoen móc", dict(table("a"), chunkType="TEXT")))
        self.assertIsNone(match_table("không liên quan", table("a")))
        ranked = [table("a"), table("b")]
        self.assertEqual(select_evidence("chi phí", ranked, {}, 1), (ranked[:1], set()))

    def test_distinct_tables_and_budget(self):
        ranked = [dict(chunkId="img"), table("a", "Kế hoạch"), table("b", "Thực tế")]
        query = "Đối chiếu khoen móc kế hoạch và thực tế"
        matches = {t["chunkId"]: match_table(query, t) for t in ranked[1:]}
        selected, protected = select_evidence(query, ranked, matches, 2)
        self.assertEqual(protected, {"a", "b"})
        self.assertEqual(len(selected), 2)
        self.assertEqual(len(select_evidence(query, ranked, matches, 1)[0]), 1)

    def retrieve(self, ranker):
        image = dict(chunkId="img", chunkType="DIAGRAM", documentId=1, pageNumber=2, content="figure")
        other = dict(table("other"), documentId=2)
        wanted = table("wanted")
        dense = [image, table("alt", "Cân đối"), other]
        sparse = [image, wanted]
        capture = {"steps": []}
        token = _capture.set((capture, None))
        self.addCleanup(_capture.reset, token)
        with (patch.object(retrieval.settings, "retrieval_enabled", True),
              patch.object(retrieval, "embed", return_value=[[0.1]]),
              patch.object(retrieval, "vector_store") as store,
              patch.object(retrieval, "get_ranker", return_value=ranker),
              eval_span("evidence_task", {"round": 1, "taskIndex": 2})):
            store.search_dense.return_value = dense
            store.search_sparse.return_value = sparse
            hits = retrieval.hybrid_retrieve("Định mức khoen móc", 14, Mock(), top_k=1, document_ids=[1])
            for call in (store.search_dense, store.search_sparse):
                self.assertEqual(call.call_args.kwargs["space_id"], 14)
                self.assertEqual(call.call_args.kwargs["document_ids"], [1])
        self.assertEqual([x["chunkId"] for x in hits], ["wanted"])
        self.assertTrue(hits[0]["tableMatch"])
        self.assertNotIn("tableMatch", wanted)
        self.assertEqual(hits[0]["content"], wanted["content"])
        self.assertNotIn("Khoen móc", json.dumps(capture, ensure_ascii=False))
        return {step["name"]: step for step in capture["steps"]}

    def test_consensus_reserves_one_text_slot_only(self):
        ranked = [dict(chunkId=str(i), chunkType="TEXT") for i in range(4)]
        leader = ranked[-1]
        def select(sparse, protected=None, last="TEXT"):
            selected = [ranked[0], dict(ranked[1], chunkType=last)]
            result = retrieval.retain_consensus_text(selected, protected or set(), [leader],
                ranked, [leader], sparse, 2)
            self.assertEqual(selected[0], ranked[0])
            self.assertEqual(len(selected), 2)
            self.assertEqual(selected[-1]["chunkId"], "3" if result else "1")
            return result
        self.assertEqual(select([ranked[1], leader]), "3")
        self.assertIsNone(select(ranked))
        self.assertIsNone(select([leader], {"1"}))
        self.assertIsNone(select([leader], last="DIAGRAM"))

    def test_trace_and_protection_after_reranking(self):
        ranker = Mock()
        ranker.rerank.side_effect = lambda req: [dict(meta=p["meta"], score=1/(i+1))
                                                 for i, p in enumerate(req.passages)]
        steps = self.retrieve(ranker)
        for name in ("dense_search", "sparse_search", "rrf_merge", "rerank", "context_selection"):
            self.assertEqual(steps[name]["taskIndex"], 2)
            self.assertEqual(steps[name]["chunks"][0]["rank"], 1)
        self.assertEqual(len(steps["rrf_merge"]["chunks"]), 3)
        self.assertEqual(steps["rerank"]["chunks"][0]["score"], 1)
        self.assertEqual(steps["context_selection"]["chunks"][-1]["decision"], "table_match")

    def test_ranker_exception_preserves_evidence(self):
        ranker = Mock()
        ranker.rerank.side_effect = RuntimeError()
        self.retrieve(ranker)
