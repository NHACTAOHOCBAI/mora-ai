import json
import unittest
import unicodedata
from unittest.mock import Mock, patch

from app.core.eval_trace import _capture, eval_span
from app.services import retrieval_service as retrieval
from app.services.table_evidence import match_table, select_evidence


def table(cid, title="Định mức", page=2, row="Khoen móc"):
    content = f"| Tên | SL |\n|---|---:|\n| {row} | 2 |"
    return dict(chunkType="TABLE", chunkId=cid, content=content, sectionPath=title,
                documentId=1, pageNumber=page, enrichedContent=f"[{title}]\n{content}")


class TableEvidenceTests(unittest.TestCase):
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
        self.assertEqual(hits[0]["content"], wanted["content"])
        self.assertNotIn("Khoen móc", json.dumps(capture, ensure_ascii=False))
        return {step["name"]: step for step in capture["steps"]}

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
