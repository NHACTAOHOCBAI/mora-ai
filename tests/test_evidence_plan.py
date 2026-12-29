import json
import unittest
from unittest.mock import Mock, patch

from app.schemas.chat import ChatRequest
from app.services import chat_service, evidence_plan
from app.services.document_context import DEFAULT_SCOPE


def page(number, text, document_id=1):
    return {"pageNumber": number, "text": text, "documentId": document_id,
            "documentName": f"Slide {document_id}.pdf"}


class EvidencePlanTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(chat_service, "_revise_grounded_answer",
                                       side_effect=lambda agent, question, history, answer, *args: answer))

    def test_request_deadline_reserves_time_for_response_and_keeps_prior_evidence(self):
        plan = evidence_plan.EvidencePlan(tasks=[
            evidence_plan.EvidenceTask(action="search", query="Shipping cost"),
            evidence_plan.EvidenceTask(action="search", query="Shipping time"),
        ])
        search = Mock(return_value=[page(1, "Shipping costs 10 USD.")])
        with patch.object(evidence_plan.time, "monotonic", side_effect=[105.0, 111.0]):
            result = evidence_plan.execute_plan(
                Mock(), "model", "Compare shipping cost and time", plan, DEFAULT_SCOPE, {1: "Guide.pdf"},
                True, search, fetch_pages=Mock(), started_at=100.0, request_deadline=150.0,
            )
        self.assertEqual(search.call_count, 1)
        self.assertEqual([source["pageNumber"] for source in result.sources], [1])
        self.assertTrue(result.coverage_limited)
        self.assertTrue(result.limitations)

    def test_subject_probe_needs_evidence_and_preserves_real_ambiguity(self):
        question = "Thời hạn bảo hành là bao lâu?"
        plan = evidence_plan.EvidencePlan(tasks=[], clarification_kind="subject",
                                          clarification="Sản phẩm nào?")
        for hits, reply, notice in (
            ([], None, "Sản phẩm nào?"),
            ([page(2, "Sản phẩm A: bảo hành 12 tháng.")], '{"tasks":[]}', None),
            ([page(2, "A: 12 tháng. B: 24 tháng.")],
             '{"tasks":[],"clarification_kind":"subject","clarification":"A hay B?"}', "A hay B?"),
            ([page(2, "Sản phẩm A")], 'invalid', "Sản phẩm nào?"),
        ):
            search = Mock(return_value=hits)
            with self.subTest(reply=reply), patch.object(evidence_plan, "generate", return_value=reply):
                result = evidence_plan.execute_plan(Mock(), "model", question, plan, DEFAULT_SCOPE,
                    {1: "file"}, True, search, fetch_pages=Mock(return_value=[]))
                search.assert_called_once_with(question, [1])
                self.assertEqual(result.notice, notice)

    def test_calculation_preserves_scoped_task_and_checks_subject(self):
        plan = evidence_plan.EvidencePlan(tasks=[dict(action="search", query="định mức sơn")],
            clarification_kind="subject", clarification="Loại nào?")
        search = Mock(return_value=[page(3, "Sơn trắng")])
        with patch.object(evidence_plan, "generate", return_value='{"tasks":[]}') as followup:
            result = evidence_plan.execute_plan(Mock(), "model", "Tính định mức sơn trắng cho 3 phòng",
                plan, DEFAULT_SCOPE, {1: "file"}, True, search, fetch_pages=Mock())
        self.assertIsNone(result.notice)
        search.assert_called_once_with("định mức sơn", [1])
        self.assertEqual(json.loads(followup.call_args.args[2])["pendingClarification"], "Loại nào?")

    def test_table_lookup_does_not_claim_full_coverage_of_missing_section(self):
        table = dict(page(9, "Material"), chunkType="TABLE", chunkId="row", tableMatch=True)
        task = dict(action="search", query="Tên vật tư trong bảng cân đối")
        result = self.execute([task], [], search=Mock(return_value=[table]))
        self.assertFalse(result.coverage_limited)
        with patch.object(evidence_plan, "generate", return_value='{"tasks":[]}'):
            limited = self.execute([dict(task, section="Phụ lục")], [], search=Mock(return_value=[table]))
        self.assertTrue(limited.coverage_limited)
        self.assertTrue(limited.limitations)

    def test_table_name_guidance_without_numeric_mapping(self):
        with patch.object(chat_service, "get_client"), patch.object(
            chat_service, "generate", return_value='{"answer":"A","citations":[],"hasSufficientInfo":true}'
        ) as generate:
            chat_service.MultiAgentOrchestrator().synthesis_agent(
                "Đối chiếu tên", [dict(page(8, "A"), chunkType="TABLE"),
                                dict(page(9, "B"), chunkType="TABLE")], "", [], limitations=[], tables={})
        instruction = generate.call_args.args[3]
        self.assertIn("Nếu chỉ hỏi tên", instruction)
        self.assertIn("tiêu đề cột và ghi chú của dòng", instruction)

    def test_overlapping_tasks_share_chunks_without_merging_distinct_tables(self):
        first = dict(page(8, "Cotton"), chunkId="a")
        second = dict(page(9, "Polyester"), chunkId="b")
        search = Mock(side_effect=[[first], [first, second]])
        result = self.execute([
            {"action": "search", "query": "định mức"},
            {"action": "search", "query": "cân đối"},
        ], [], search=search)
        self.assertEqual(["a", "b"], [src["chunkId"] for src in result.sources])
        self.assertIn("cân đối", result.sources[0]["evidenceTask"])
        self.assertFalse(result.limitations)

    def test_search_fallback_ranks_saved_pages_without_an_ai_read(self):
        pages = [
            page(number, "Thiết bị và bộ nhớ. " * 200) for number in range(1, 9)
        ] + [
            page(9, "Khi xử lý ngắt, hệ điều hành lưu trạng thái CPU bằng cách lưu thanh ghi và bộ đếm chương trình."),
            page(10, "Cấu trúc lưu trữ." * 100),
            page(9, "Lưu trạng thái CPU khi xử lý ngắt.", 2),
        ]
        with (
            patch.object(evidence_plan, "generate") as generate,
            patch.object(evidence_plan, "record_eval_retrieved_sources") as record_sources,
        ):
            result = self.execute([
                {"action": "search", "query": "Hệ điều hành lưu trạng thái CPU khi xử lý ngắt"},
            ], pages)
        self.assertEqual(9, result.sources[0]["pageNumber"])
        self.assertTrue(all(source["documentId"] == 1 for source in result.sources))
        self.assertLessEqual(len(result.sources), 5)
        self.assertEqual(9, record_sources.call_args.args[0][0]["pageNumber"])
        generate.assert_not_called()

    def test_router_scope_question_does_not_block_a_clear_factual_search(self):
        for kind in (None, "scope"):
            for explicit, catalog in ((True, {1: "Slide 1.pdf"}), (False, {1: "Slide 1.pdf", 2: "Slide 2.pdf"})):
                with self.subTest(kind=kind, explicit=explicit):
                    question = "Hệ điều hành làm gì để lưu trạng thái CPU khi xử lý ngắt?"
                    source = page(9, "Lưu thanh ghi và bộ đếm chương trình.")
                    plan = evidence_plan.EvidencePlan(
                        tasks=[], clarification="Bạn muốn mình đọc tệp nào?", clarification_kind=kind,
                    )
                    search = Mock(return_value=[source])
                    result = evidence_plan.execute_plan(
                        Mock(), "model", question, plan, DEFAULT_SCOPE, catalog, explicit, search, fetch_pages=Mock(),
                    )
                    search.assert_called_once_with(question, list(catalog))
                    self.assertIsNone(result.notice)
                    self.assertEqual(9, result.sources[0]["pageNumber"])

    def test_document_overview_still_asks_which_file_when_ambiguous(self):
        plan = evidence_plan.EvidencePlan(
            tasks=[], clarification="Bạn muốn mình đọc tệp nào?", clarification_kind="scope",
        )
        search = Mock()
        result = evidence_plan.execute_plan(
            Mock(), "model", "Tóm tắt slide này", plan, DEFAULT_SCOPE.model_copy(update={"mode": "overview"}),
            {1: "Slide 1.pdf", 2: "Slide 2.pdf"}, False, search, fetch_pages=Mock(),
        )
        self.assertEqual(evidence_plan.CHOOSE_DOCUMENT, result.notice)
        search.assert_not_called()
    def execute(self, tasks, pages, *, scope=DEFAULT_SCOPE, search=None, follow_up=False):
        plan = evidence_plan.EvidencePlan.model_validate({"tasks": tasks, "needs_follow_up": follow_up})
        return evidence_plan.execute_plan(
            Mock(), "model", "question", plan, scope, {1: "Slide 1.pdf"}, False, search or Mock(return_value=[]),
            fetch_pages=lambda ids, first, last: [item for item in pages if item["documentId"] in ids],
        )

    def test_one_definition_uses_one_search(self):
        source = page(1, "Deadlock definition")
        search = Mock(return_value=[source])
        result = self.execute([{"action": "search", "query": "Deadlock"}], [source], search=search)
        search.assert_called_once_with("Deadlock", [1])
        self.assertEqual("Deadlock", result.sources[0]["evidenceTask"])

    def test_follow_up_reads_discovered_items_and_preserves_task_identity(self):
        search = Mock(side_effect=[
            [page(1, "Types A and B")], [page(2, "Definition of A")], [page(8, "Definition of B")],
        ])
        with patch.object(evidence_plan, "generate", return_value=json.dumps({"tasks": [
            {"action": "search", "query": "Definition A"},
            {"action": "search", "query": "Definition B"},
        ]})) as follow_up:
            result = self.execute([{"action": "search", "query": "Discover the types"}], [], search=search,
                                  follow_up=True)
        self.assertEqual([1, 2, 8], [item["pageNumber"] for item in result.sources])
        self.assertEqual(["Discover the types", "Definition A", "Definition B"],
                         [item["evidenceTask"] for item in result.sources])
        self.assertIn("Types A and B", follow_up.call_args.args[2])
        self.assertEqual(3, search.call_count)

    def test_ordered_read_keeps_methods_from_the_last_group(self):
        pages = [page(n, f"Method {n}\n" + "content " * 1100) for n in (9, 5, 1)]
        seen = []

        def extract(*args, operation):
            self.assertEqual("rag_plan_read", operation)
            group = json.loads(args[2])["pages"]
            number = group[0]["pageNumber"]
            seen.append(number)
            return json.dumps({"complete": True, "excerpts": [
                {"pageNumber": number, "quote": f"Method {number}"},
            ]})

        with patch.object(evidence_plan, "generate", side_effect=extract):
            result = self.execute([{"action": "read", "query": "Find every method"}], pages)
        self.assertEqual([1, 5, 9], seen)
        self.assertEqual(["Method 1", "Method 5", "Method 9"], [item["text"] for item in result.sources])
        self.assertFalse(result.coverage_limited)

    def test_section_read_stops_at_next_peer_and_keeps_subheadings(self):
        result = self.execute([{"action": "read", "query": "Summarize scheduling", "section": "Scheduling"}], [
            page(1, "# Intro\nExclude this\n# 2. Scheduling\nInclude this"),
            page(2, "## Details\nInclude details\n# 3. Memory\nExclude memory"),
        ])
        self.assertEqual(["# 2. Scheduling\nInclude this", "## Details\nInclude details\n"],
                         [item["text"] for item in result.sources])

    def test_section_can_resolve_to_one_document_in_a_multi_document_space(self):
        plan = evidence_plan.EvidencePlan.model_validate({"tasks": [
            {"action": "read", "query": "Summarize scheduling", "section": "Scheduling"},
        ]})
        search = Mock()
        result = evidence_plan.execute_plan(
            Mock(), "model", "Tóm tắt mục trên", plan, DEFAULT_SCOPE.model_copy(update={"mode": "overview"}),
            {1: "Slide 1.pdf", 2: "Slide 2.pdf"}, False, search, fetch_pages=Mock(return_value=[
                page(1, "# Scheduling\nTarget"), page(1, "# Memory\nOther document", 2),
            ]),
        )
        self.assertIsNone(result.notice)
        self.assertEqual(["# Scheduling\nTarget"], [item["text"] for item in result.sources])
        search.assert_not_called()

    def test_missing_or_ambiguous_scope_is_not_read(self):
        pages = [page(1, "# Scheduling\nA\n# Scheduling\nB"), page(2, "Private", 2)]
        search = Mock()
        result = self.execute([{"action": "read", "query": "Summarize", "section": "Scheduling"}], pages,
                              search=search)
        self.assertEqual(evidence_plan.CHOOSE_SECTION, result.notice)
        result = self.execute([{"action": "search", "query": "Private", "documents": ["Slide 2.pdf"]}], pages,
                              search=search)
        self.assertFalse(result.sources)
        self.assertTrue(result.notice)
        search.assert_not_called()

    def test_inferred_repeated_heading_keeps_targeted_search_evidence(self):
        pages = [page(1, "# Chi phí\nPhí vận chuyển"), page(2, "# Chi phí\nPhí bảo hiểm")]
        follow_up = {"tasks": [{"action": "read", "query": "Phí bảo hiểm", "section": "Chi phí"}]}
        plan = evidence_plan.EvidencePlan.model_validate({
            "tasks": [{"action": "search", "query": "Phí vận chuyển"}], "needs_follow_up": True,
        })
        for question, expected_notice in [
            ("So sánh phí vận chuyển và bảo hiểm", None),
            ("Đọc mục Chi phí", evidence_plan.CHOOSE_SECTION),
        ]:
            with self.subTest(question=question), patch.object(
                evidence_plan, "generate", return_value=json.dumps(follow_up)
            ):
                search = Mock(side_effect=[[pages[0]], [pages[1]]])
                result = evidence_plan.execute_plan(
                    Mock(), "model", question, plan, DEFAULT_SCOPE, {1: "Slide 1.pdf"}, True,
                    search, fetch_pages=lambda ids, first, last: pages,
                )
                self.assertEqual(result.notice, expected_notice)
                self.assertEqual(search.call_count, 1 if expected_notice else 2)
                if not expected_notice:
                    self.assertEqual([item["pageNumber"] for item in result.sources], [1, 2])

    def test_oversized_scope_is_reported_without_claiming_coverage(self):
        with patch.object(evidence_plan, "generate") as generate:
            result = self.execute([{"action": "read", "query": "List all methods"}],
                                  [page(1, "x" * (12 * 12_000 + 1))])
        self.assertFalse(result.sources)
        self.assertTrue(result.coverage_limited)
        self.assertEqual(evidence_plan.NARROW_SCOPE, result.notice)
        generate.assert_not_called()

    def test_page_scope_never_expands_to_a_section_or_the_index(self):
        scope = DEFAULT_SCOPE.model_copy(update={"mode": "page", "first_page": 2, "last_page": 2})
        search = Mock()
        result = self.execute([{"action": "search", "query": "Scheduling", "section": "Scheduling"}], [
            page(1, "# Scheduling\nOutside"), page(2, "Requested"), page(3, "Outside"),
        ], scope=scope, search=search)
        search.assert_not_called()
        self.assertEqual(["Requested"], [item["text"] for item in result.sources])

    def test_missing_target_keeps_grounded_sources_and_reports_the_gap(self):
        search = Mock(side_effect=[[page(1, "Definition of A")], []])
        with patch.object(evidence_plan, "generate", return_value='{"tasks":[]}'):
            result = self.execute([
                {"action": "search", "query": "Definition A"},
                {"action": "search", "query": "Definition B"},
            ], [], search=search)
        self.assertEqual(["Definition of A"], [item["text"] for item in result.sources])
        self.assertEqual(1, len(result.limitations))
        self.assertIn("Definition B", result.limitations[0])

    def test_chat_compares_separate_sources_and_discards_unverified_citations(self):
        first, second = page(12, "SJF prioritizes short jobs."), page(19, "Round Robin rotates.")
        route = {"intent": "RAG", "source_required": True, "document_scope": DEFAULT_SCOPE.model_dump(),
                 "evidence_plan": {"tasks": [
                     {"action": "search", "query": "SJF scheduling"},
                     {"action": "search", "query": "Round Robin scheduling"},
                 ]}}

        def model(*args, operation):
            if operation == "chat_router":
                return json.dumps(route)
            if operation == "rag_generation":
                self.assertIn("SJF scheduling", args[2])
                self.assertIn("Round Robin scheduling", args[2])
                return json.dumps({"answer": "They use different scheduling rules.", "hasSufficientInfo": True,
                                   "citations": [{**first, "quote": first["text"]},
                                                 {**second, "quote": second["text"]},
                                                 {"documentId": 1, "pageNumber": 99, "quote": "Invented source"}]})
            self.assertEqual("rag_evaluation", operation)
            return '{"is_complete":true,"missing_points":[],"numerical_consistency":"not_applicable","numerical_errors":[],"is_faithful":true,"score":1,"hallucinations":[]}'

        with (
            patch.object(chat_service, "get_client", return_value=Mock()),
            patch.object(chat_service, "generate", side_effect=model),
            patch.object(chat_service.MultiAgentOrchestrator, "retrieval_agent", side_effect=[[first], [second]]) as search,
        ):
            result = chat_service.generate_chat_response(ChatRequest(
                question="Compare SJF and Round Robin", history=[], document_ids=[1],
                document_names={1: "Slide 1.pdf"},
            ))
        self.assertTrue(result.answerFound)
        self.assertEqual([12, 19], [citation.pageNumber for citation in result.citations])
        self.assertEqual(["SJF scheduling", "Round Robin scheduling"], [call.args[0] for call in search.call_args_list])
