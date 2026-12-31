import unittest
from unittest.mock import Mock, patch
from app.services.table_evidence import parse_table
from app.services import retrieval_service as retrieval


class TableParsingTests(unittest.TestCase):
    def test_nested_markdown_table_requires_unique_caption_and_rows(self):
        lead = dict(documentId=3, chunkId="a", content="Table 13 is discussed below.")
        tail = dict(lead, chunkId="b", content="See appendix.")
        block = dict(lead, chunkId="c", chunkType="DIAGRAM",
                     content="Chart\n**Table 13.** Costs\n\n|Item|Cost|\n|---|---:|\n|Rice|20|")
        promote = retrieval._promote_captioned_tables
        hits = [lead, tail, block]
        self.assertEqual(promote("Table 13", hits, 2), [lead, block, tail])
        self.assertEqual(promote("Table 1", hits, 2), hits)
        for extra in (dict(block, chunkId="d"), dict(block, documentId=4, chunkId="e")):
            self.assertEqual(promote("Table 13", hits + [extra], 2), hits + [extra])
        for text in ("Bảng 8\nMô tả", "Bảng 8\nA|B\n---|---", "Bảng 8\nA|B\n---|---\na|b|c"):
            items = [lead, tail, dict(block, content=text)]
            self.assertEqual(promote("Bảng 8", items, 2), items)
        items = [lead, tail, dict(block, content="Bảng 8\nA|B\n---|---\na|b")]
        self.assertEqual(promote("Bảng 8", items, 2)[1], items[2])

    def test_caption_link_respects_section_page_and_whole_identifier(self):
        table = dict(chunkId="doc_7_p2_tbl_14", documentId=7, pageNumber=2,
                     sectionPath="Energy", chunkType="TABLE")
        title = dict(table, chunkId="doc_7_p2_chk_15", chunkType="TEXT", content="**Table 12.3** Losses")
        lead = dict(title, chunkId="doc_7_p2_chk_11", content="Introduction")
        hits = [lead, title, table]
        promote = retrieval._promote_captioned_tables
        self.assertEqual(promote("See table 12.3", hits, 2), [title, table, lead])
        self.assertEqual(promote("Table 12", hits, 2), hits)
        self.assertEqual(promote("Table 12.3", hits, 1), hits)
        self.assertEqual(promote("Table 12.3", [title, lead, table], 2), [title, table, lead])
        for patch_data in (dict(pageNumber=3), dict(documentId=8), dict(sectionPath="Other"),
                           dict(chunkId="doc_7_p2_chk_16"), dict(content="As shown in Table 12.3")):
            items = [lead, dict(title, **patch_data), table]
            self.assertEqual(promote("Table 12.3", items, 2), items)
        vi = dict(title, content="## Bảng 8a. Sản lượng")
        self.assertEqual(promote("Xem bảng 8a", [vi, lead, table], 2), [vi, table, lead])
        self.assertEqual(promote("Bảng 8", [vi, lead, table], 2), [vi, lead, table])
        heading = dict(title, content="Monthly bulletin")
        split = dict(title, chunkId="doc_7_p2_chk_16")
        self.assertEqual(promote("Table 12.3", [lead, split, table, heading], 2),
                         [split, table, lead, heading])
        for boundary in (dict(heading, content="Table 2"), dict(heading, sectionPath="Electricity"),
                         dict(heading, chunkType="DIAGRAM")):
            hits = [lead, split, table, boundary]
            self.assertEqual(promote("Table 12.3", hits, 2), hits)

    def test_repeated_text_keeps_provenance_and_distinct_values(self):
        first = dict(documentId=1, pageNumber=1, chunkType="TEXT", content="Asset: A 12")
        repeat = dict(first, pageNumber=2, content="Asset:A  12\n")
        unique = [dict(first, documentId=2), dict(first, content="Asset: A12"),
                  dict(first, content="Asset: A 13"), dict(first, chunkType="TABLE"),
                  dict(first, chunkType="DIAGRAM")]
        ranked = [first, repeat, *unique]
        self.assertEqual(retrieval._defer_repeated_text(ranked, 5), [first, *unique, repeat])
        self.assertIs(ranked[1], repeat)

    def test_repeated_text_keeps_the_copy_beside_selected_evidence(self):
        first = dict(documentId=1, pageNumber=1, chunkType="TEXT", content="Series: 45", chunkId="a")
        repeat = dict(first, pageNumber=3, chunkId="b", sectionPath="Output")
        for kind in ("TABLE", "DIAGRAM"):
            evidence = dict(documentId=1, pageNumber=3, chunkType=kind, chunkId="c")
            ranked = [first, evidence, repeat]
            result = retrieval._defer_repeated_text(ranked, 2)
            self.assertEqual(result, [repeat, evidence, first])
            self.assertIs(result[0], repeat)
            self.assertEqual(retrieval._defer_repeated_text(ranked, 1), ranked)
            evidence["documentId"] = 2
            self.assertEqual(retrieval._defer_repeated_text(ranked, 2), ranked)

    def test_embedding_timeout_uses_only_authorized_sparse_candidates(self):
        hit = dict(chunkId="pump", documentId=1, pageNumber=3, content="flow", chunkType="TEXT", score=1.0)
        timeout = retrieval.APITimeoutError(request=Mock())
        with (patch.object(retrieval, "embed", side_effect=timeout) as embed,
              patch.object(retrieval.vector_store, "search_dense") as dense,
              patch.object(retrieval.vector_store, "search_sparse") as sparse,
              patch.object(retrieval, "get_ranker", return_value=None)):
            sparse.return_value = [hit]
            result = retrieval.hybrid_retrieve("flow", 7, None, document_ids=[1])
            self.assertEqual([item["chunkId"] for item in result], ["pump"])
            self.assertEqual(sparse.call_args.kwargs["document_ids"], [1])
            dense.assert_not_called()
            for hits in ([], [dict(hit, documentId=2)]):
                sparse.return_value = hits
                with self.assertRaises(retrieval.APITimeoutError):
                    retrieval.hybrid_retrieve("flow", 7, None, document_ids=[1])
            sparse.reset_mock()
            embed.side_effect = RuntimeError("invalid configuration")
            with self.assertRaisesRegex(RuntimeError, "invalid configuration"):
                retrieval.hybrid_retrieve("flow", 7, None, document_ids=[1])
            sparse.assert_not_called()

    def test_lexical_search_and_reranker_keep_standalone_wording_but_dense_uses_task(self):
        hits = [dict(chunkId=k, documentId=1, pageNumber=i, content=k, chunkType="TEXT",
                     score=1.0) for i, k in enumerate(("pressure", "flow"), 1)]
        with (patch.object(retrieval, "embed", return_value=[[1]]) as embed,
              patch.object(retrieval.vector_store, "search_sparse", return_value=hits) as sparse,
              patch.object(retrieval.vector_store, "search_dense", return_value=hits),
              patch.object(retrieval, "get_ranker") as ranker):
            ranker.return_value.rerank.return_value = [dict(meta=h, score=1.0) for h in hits]
            for original in ("Which pump has the lower pressure?", ""):
                retrieval.hybrid_retrieve("pump pressure", 1, None, original_question=original)
                self.assertEqual(embed.call_args.args[1], ["pump pressure"])
                self.assertEqual(sparse.call_args.kwargs["query"], original or "pump pressure")
                request = ranker.return_value.rerank.call_args.args[0]
                self.assertEqual(request.query, original or "pump pressure")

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
