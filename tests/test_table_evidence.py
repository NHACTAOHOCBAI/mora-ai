import unittest
from unittest.mock import Mock, patch
from app.services.table_evidence import parse_table
from app.services import retrieval_service as retrieval


class TableParsingTests(unittest.TestCase):
    def test_combines_retrieval_and_rerank_positions(self):
        a, b, c, d = ({"chunkId": name} for name in "abcd")
        self.assertEqual(retrieval._combine_ranks([a, b, c, d], [c, a, d, b]), [a, c, b, d])

    def test_table_uses_only_adjacent_unit_on_same_page_and_section(self):
        table = dict(chunkId="doc_1_p2_tbl_5", documentId=1, pageNumber=2,
                     sectionPath=f"Flow > {retrieval.DIAGRAM_LABEL}", chunkType="TABLE", content="original table")
        previous = dict(document_id=1, page_number=2, section_path="Flow",
                        chunk_type="TEXT", content="Đơn vị đo: L/min")
        with patch.object(retrieval.vector_store, "read_chunk_payloads") as load:
            for overrides, attached in [({}, True), ({"page_number": 1}, False),
                                        ({"section_path": "Pressure"}, False),
                                        ({"content": "Áp suất: 12 bar"}, False)]:
                with self.subTest(overrides=overrides):
                    load.return_value = {"doc_1_p2_chk_4": {**previous, **overrides}}
                    result, = retrieval._attach_table_units(27, [table])
                    self.assertEqual("tableContext" in result, attached)
                    if attached:
                        self.assertEqual(result["tableContext"]["unit"], "L/min")
                        self.assertEqual(result["content"], "Đơn vị đo: L/min\noriginal table")
                    else:
                        self.assertEqual(result, table)
            load.assert_called_with(27, ["doc_1_p2_chk_4"])

    def test_preserves_original_rows(self):
        rows = ["| Region | Flow |", "| --- | --- |", "| North | 12 |", "| South | 8 |"]
        self.assertEqual(parse_table("\n".join(rows)), rows)

    def test_rejects_inconsistent_columns(self):
        self.assertIsNone(parse_table("| Region | Flow |\n| --- | --- |\n| North |"))

    def test_retrieval_uses_rank_and_authorized_documents(self):
        def hit(cid, doc, kind):
            return dict(chunkId=cid, documentId=doc, chunkType=kind,
                        content=cid, pageNumber=1)

        text = hit("text", 1, "TEXT")
        figure = hit("figure", 1, "DIAGRAM")
        table = hit("table", 1, "TABLE")
        forbidden = hit("other", 2, "TEXT")
        ranker = Mock()
        ranker.rerank.return_value = [dict(meta=item, score=1 - i / 10)
                                     for i, item in enumerate([figure, text, table])]
        with (patch.object(retrieval.settings, "retrieval_enabled", True),
              patch.object(retrieval, "embed", return_value=[[0.1]]),
              patch.object(retrieval.vector_store, "search_dense", return_value=[forbidden, table, text]),
              patch.object(retrieval.vector_store, "search_sparse", return_value=[figure, table]),
              patch.object(retrieval, "get_ranker", return_value=ranker)):
            reserve = []
            result = retrieval.hybrid_retrieve(
                "Compare regional flow", 1, Mock(), top_k=2, document_ids=[1], reserve=reserve,
            )
        self.assertEqual([item["chunkId"] for item in result], ["figure", "table"])
        self.assertEqual([item["chunkId"] for item in reserve], ["text"])

    def test_reserve_keeps_agreement_beyond_initial_cutoff(self):
        hits = [dict(chunkId=cid, documentId=1, pageNumber=n, content=cid, chunkType="TEXT")
                for n, cid in enumerate(("a", "b", "c", "d", "e"), 1)]
        with (patch.object(retrieval.settings, "retrieval_enabled", True),
              patch.object(retrieval, "embed", return_value=[[0.1]]),
              patch.object(retrieval.vector_store, "search_dense", return_value=hits),
              patch.object(retrieval.vector_store, "search_sparse", return_value=hits[:4]),
              patch.object(retrieval, "get_ranker", return_value=None)):
            reserve = []
            result = retrieval.hybrid_retrieve(
                "Operating limits", 1, Mock(), top_k=2, document_ids=[1], reserve=reserve,
            )
        self.assertEqual([item["chunkId"] for item in result], ["a", "b"])
        self.assertEqual([item["chunkId"] for item in reserve], ["c", "d"])

    def test_unit_already_in_table_frees_a_context_slot(self):
        base = dict(documentId=1, pageNumber=2, sectionPath="Flow")
        header = dict(base, chunkId="doc_1_p2_chk_4", chunkType="TEXT", content="Units: L/min")
        table = dict(base, chunkId="doc_1_p2_tbl_5", chunkType="TABLE", content="| Flow |")
        explanation = dict(base, chunkId="doc_1_p2_chk_6", chunkType="TEXT", content="Measured at full load.")
        hits = [header, table, explanation]
        payload = dict(document_id=1, page_number=2, section_path="Flow",
                       chunk_type="TEXT", content=header["content"])
        with (patch.object(retrieval.settings, "retrieval_enabled", True),
              patch.object(retrieval, "embed", return_value=[[0.1]]),
              patch.object(retrieval.vector_store, "search_dense", return_value=hits),
              patch.object(retrieval.vector_store, "search_sparse", return_value=hits),
              patch.object(retrieval.vector_store, "read_chunk_payloads",
                           return_value={header["chunkId"]: payload}),
              patch.object(retrieval, "get_ranker", return_value=None)):
            reserve = []
            table_source, replacement = retrieval.hybrid_retrieve("Flow", 1, Mock(), top_k=2, reserve=reserve)
        self.assertEqual(table_source["chunkId"], table["chunkId"])
        self.assertEqual(table_source["content"], "Units: L/min\n| Flow |")
        self.assertEqual(replacement, explanation)
        self.assertEqual(reserve, [])
