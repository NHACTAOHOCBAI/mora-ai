import json
import unittest
from unittest.mock import Mock, patch

from pydantic import ValidationError

from app.schemas.chat import ChatRequest
from app.services import chat_service as chat
from app.services.evidence_plan import EvidenceResult
from app.services.table_validation import include_table_group_context, prepare_tables, validate_lookup


TABLE = """| Bộ phận | XL | 2XL | L | Dung sai | ĐVT |
|---|---|---|---|---|---|
| Bề rộng | 32 | 41 | 27,5 | ±0,5 | cm |
| Bề dài | 52 | 61 | 47 | ±1 | cm |"""
QUESTION = "Bề rộng cỡ L và dung sai?"
SOURCE = dict(text=TABLE, documentId=2, documentName="sizes", pageNumber=3, chunkType="TABLE")
CITATION = {"sourceId": "S1", "quote": TABLE.splitlines()[2]}
PASS = dict(is_complete=True, is_faithful=True, score=1, missing_points=[], numerical_errors=[],
            numerical_consistency="correct", hallucinations=[])


class TableValidationTests(unittest.TestCase):
    def test_explicit_row_priority_preserves_original_sources_and_ties(self):
        note = dict(chunkType="TEXT", text="Pump specifications")
        table = dict(chunkType="TABLE", pageNumber=3, text="| Part | Flow |\n|---|---|\n| Main pump | 15 |")
        other = dict(table, pageNumber=5, text=table["text"].replace("15", "18"))
        sources = [note, table, other]
        ordered = chat.prioritize_named_rows("How much flow for the main pump?", sources)
        self.assertEqual(ordered, [table, other, note])
        self.assertIs(ordered[0], table)
        self.assertIs(sources[0], note)
        for query in ("Pump cost?", "Main pumpstation?", "Which part has flow 15?"):
            self.assertEqual(chat.prioritize_named_rows(query, sources), sources)

    def setUp(self):
        self.enterContext(patch.object(chat, "_revise_grounded_answer",
                                       side_effect=lambda agent, question, history, answer, *args: answer))

    def test_merged_group_label_follows_subrow_without_rewriting_quotes(self):
        table = ("| STT | Phiên bản | ĐVT | Mức |\n|---|---|---|---|\n"
                 "| 1 | Cảm biến | Cảm biến | Cảm biến |\n"
                 "| | #Ngoài trời | W | 12 |\n"
                 "| 2 | Bộ điều khiển | W | 8 |")
        source = dict(SOURCE, text=table)
        grouped = prepare_tables("Mức của cảm biến ngoài trời là bao nhiêu?", [source], 48000)
        row, = grouped["S1"]["rows"]
        self.assertEqual(row["groupLabel"], "Cảm biến")
        self.assertEqual(row["values"]["Mức"], "12")
        ungrouped = prepare_tables("Mức của bộ điều khiển là bao nhiêu?", [source], 48000)
        row, = ungrouped["S1"]["rows"]
        self.assertNotIn("groupLabel", row)
        question = "Mức của cảm biến ngoài trời là bao nhiêu?"
        expanded = include_table_group_context(question, [source], 48000)
        self.assertIn("Nhóm Cảm biến, Phiên bản #Ngoài trời: ĐVT: W; Mức: 12", expanded[0]["text"])
        self.assertEqual(include_table_group_context(question, expanded, 48000), expanded)
        self.assertEqual(include_table_group_context(question, [source], len(table) + 128), [source])
        self.assertEqual(include_table_group_context("Mức của bộ điều khiển?", [source], 48000), [source])
        self.assertEqual(prepare_tables("Mức của cảm biến ngoài trời là bao nhiêu?", expanded, 48000), grouped)
        verified, rejected = chat.check_citations([
            dict(CITATION, quote=table.splitlines()[3]),
            dict(CITATION, quote="Nhóm Cảm biến, Phiên bản #Ngoài trời: ĐVT: W; Mức: 12"),
        ], expanded)
        self.assertEqual(verified[0]["quote"], table.splitlines()[3])
        self.assertEqual(rejected[0]["reason"], "quote_not_found")

    def test_count_with_explicit_row_and_column_reaches_evaluator(self):
        table = ("| Tên chi tiết | Số lượng | Ghi chú |\n|---|---|---|\n"
                 "| Nắp túi trước | 2 | |\n| Túi trước | 1 | |\n"
                 "| Áo yếm trước | 2 | |\n| Áo yếm sau | 2 | |")
        question = "Trong bảng cắt vải chính, có bao nhiêu dòng ghi Số lượng bằng hàng Nắp túi trước?"
        answer = "Có 3 dòng."
        self.assertEqual(self.check(answer, question, table)[:2], ("skipped", "derived_or_comparison"))
        source = dict(SOURCE, text=table)
        generated = dict(answer=answer, hasSufficientInfo=True,
                         citations=[dict(CITATION, quote=table.splitlines()[2])])
        with (
            patch.object(chat, "get_client", return_value=Mock()),
            patch.object(chat.MultiAgentOrchestrator, "route_agent", return_value=("RAG", chat.DEFAULT_SCOPE)),
            patch.object(chat, "execute_plan", return_value=EvidenceResult(sources=[source])),
            patch.object(chat, "generate", side_effect=[json.dumps(generated), json.dumps(PASS)]) as generate,
        ):
            result = chat.generate_chat_response(ChatRequest(question=question, history=[], document_ids=[2]))
        self.assertTrue(result.answerFound)
        self.assertEqual([call.kwargs["operation"] for call in generate.call_args_list],
                         ["rag_generation", "rag_evaluation"])

    def check(self, answer, question=QUESTION, table=TABLE, task=""):
        context = [dict(SOURCE, text=table, evidenceTask=task)]
        tables = prepare_tables(question, context, 48000)
        return validate_lookup(question, answer, context, tables, [CITATION])

    def test_columns_and_decimals(self):
        self.assertEqual(self.check("Cỡ L là 27.50 cm ±0,5 cm.")[0], "accepted")
        self.assertEqual(self.check("Cỡ L là 32 cm.")[1], "table_value_mismatch")
        self.assertEqual(self.check("Cỡ XL là 32 cm.")[1], "table_column_mismatch")
        self.assertEqual(self.check("27,5 cm ±1")[1], "table_tolerance_mismatch")
        self.assertEqual(self.check("27,5 mm")[1], "table_unit_mismatch")
        self.assertEqual(self.check("32", "Còn XL?", task="Bề rộng cỡ XL")[0], "accepted")
        self.assertEqual(self.check("41", "Bề rộng 2XL?")[0], "accepted")
        self.assertEqual(self.check("32", table=TABLE + "\n| Ghi chú | | | | | |")[1], "table_value_mismatch")
        self.assertEqual(self.check("31", table=TABLE.replace("27,5", "31"))[0], "accepted")

    def test_skip_when_uncertain(self):
        for query in ("So sánh bề rộng L và XL", "Tính tổng bề rộng L", "Bề rộng L đổi sang mm?",
                      "Bề rộng L và XL", "Bề rộng bao nhiêu?"):
            self.assertEqual(self.check("50", query)[0], "skipped")
        for table in (TABLE.replace(" XL ", " L "), TABLE.replace(" | 41", ""),
                      TABLE.replace("27,5", "1,000"), TABLE + "\n" + TABLE.splitlines()[2]):
            self.assertEqual(self.check("50", table=table)[0], "skipped")
        self.assertEqual(self.check("0,53 × 10 = 5,3 m")[0], "skipped")
        self.assertEqual(self.check("32 và 27,5")[0], "skipped")
        self.assertEqual(self.check("275 mm", "Bề rộng L theo mm?")[0], "skipped")
        duplicate = [SOURCE, dict(SOURCE, pageNumber=4)]
        tables = prepare_tables(QUESTION, duplicate, 48000)
        self.assertEqual(validate_lookup(QUESTION, "30", duplicate, tables, [CITATION])[0], "skipped")
        self.assertEqual(prepare_tables(QUESTION, [SOURCE], 100), {})
        self.assertEqual(prepare_tables(QUESTION, [dict(SOURCE, chunkType="TEXT")], 48000), {})

    def test_schema_requires_all_checks(self):
        with self.assertRaises(ValidationError):
            chat.EvaluationSchema.model_validate(dict(score=1, is_faithful=True, hallucinations=[]))

    def test_generation_and_qc_share_one_retry(self):
        def generation(answer):
            return dict(answer=answer, hasSufficientInfo=True, citations=[CITATION])
        wrong, correct = generation("L là 32 cm"), generation("L là 27,5 cm ±0,5")
        missing = dict(PASS, is_complete=False, missing_points=["Thiếu dung sai"])
        numeric = dict(PASS, numerical_consistency="incorrect", numerical_errors=["Sai số liệu"])
        for responses, reason, found in [
            ([wrong, correct, PASS], "table_value_mismatch", True),
            ([wrong, wrong], "table_value_mismatch", False),
            ([correct, missing, correct, PASS], "incomplete_answer", True),
            ([correct, numeric, wrong], "numerical_inconsistency", False),
        ]:
            with (
                self.subTest(reason=reason, found=found),
                patch.object(chat, "get_client", return_value=Mock()),
                patch.object(chat.MultiAgentOrchestrator, "route_agent", return_value=("RAG", chat.DEFAULT_SCOPE)),
                patch.object(chat, "execute_plan", return_value=EvidenceResult(sources=[SOURCE])),
                patch.object(chat, "generate", side_effect=[json.dumps(r) for r in responses]) as generate,
            ):
                result = chat.generate_chat_response(ChatRequest(question=QUESTION, history=[], document_ids=[2]))
                self.assertEqual(result.answerFound, found)
                requests = [c.args[2] for c in generate.call_args_list if c.kwargs["operation"] == "rag_generation"]
                self.assertEqual(len(requests), 2)
                self.assertIn(reason, requests[1])
                self.assertIn('"L": "27,5"', requests[0])
                self.assertEqual(generate.call_count, len(responses))
                for call in generate.call_args_list:
                    if call.kwargs["operation"] == "rag_evaluation":
                        self.assertIn("S1", json.loads(call.args[2])["citedTableRows"])
