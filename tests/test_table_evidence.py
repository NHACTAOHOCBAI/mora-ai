import unittest
from unittest.mock import Mock, patch
from app.services.table_evidence import parse_table
from app.services import retrieval_service as retrieval


class TableParsingTests(unittest.TestCase):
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
            result = retrieval.hybrid_retrieve("Compare regional flow", 1, Mock(), top_k=2, document_ids=[1])
        self.assertEqual([item["chunkId"] for item in result], ["figure", "text"])
