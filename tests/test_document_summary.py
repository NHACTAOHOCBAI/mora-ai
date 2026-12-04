import json
import unittest
from unittest.mock import Mock, patch

from fastapi import HTTPException

from app.api.v1.endpoints import document_summary
from app.services import document_context


class DocumentSummaryTests(unittest.TestCase):
    def test_retries_synthesis_once_on_transient_error(self):
        pages = [document_summary.SummaryPage(pageNumber=1, text="Scheduling")]
        response = json.dumps({
            "overview": "Scheduling overview",
            "keyPoints": [{"text": "Scheduling", "sources": [{"pageNumber": 1, "quote": "Scheduling"}]}],
        })
        with (
            patch.object(document_summary, "get_client", return_value=Mock()) as get_client,
            patch.object(document_summary, "generate", side_effect=[
                document_summary.RetryableGenerationError("timeout"), response,
            ]) as generate,
        ):
            self.assertEqual("Scheduling overview", document_summary.summarize_document(pages)["overview"])
            self.assertEqual(2, generate.call_count)
            get_client.return_value.with_options.assert_called_once_with(timeout=50.0, max_retries=0)

    def test_short_document_validates_page_and_quote(self):
        pages = [document_summary.SummaryPage(pageNumber=7, text="A scheduling algorithm")]
        response = {
            "overview": "An introduction to scheduling.",
            "keyPoints": [{
                "text": "The file introduces a scheduling algorithm.",
                "sources": [{"pageNumber": 7, "quote": "A scheduling algorithm"}],
            }],
        }
        with patch.object(document_summary, "get_client", return_value=Mock()), patch.object(
            document_summary, "generate", return_value=json.dumps(response),
        ) as generate:
            result = document_summary.summarize_document(pages)
            self.assertEqual([7], result["keyPoints"][0]["pageNumbers"])
            for invalid_source in (
                {"pageNumber": 8, "quote": "A scheduling algorithm"},
                {"pageNumber": 7, "quote": "Invented source"},
            ):
                response["keyPoints"][0]["sources"] = [invalid_source]
                generate.return_value = json.dumps(response)
                with self.assertRaises(ValueError):
                    document_summary.summarize_document(pages)

    def test_long_document_includes_the_last_group_and_requires_evidence_in_every_group(self):
        pages = [
            document_summary.SummaryPage(pageNumber=n, text=f"Topic {n}\n" + "content " * 1050)
            for n in (3, 2, 1)
        ]

        def group_response(client, model, prompt, instructions, schema, *, operation):
            self.assertEqual("document_summary", operation)
            page = json.loads(prompt)["pages"][0]["pageNumber"]
            return json.dumps({"excerpts": [{"pageNumber": page, "quote": f"Topic {page}"}]})

        response = json.dumps({
            "overview": "Three topics.",
            "keyPoints": [{"text": "Final topic", "sources": [{"pageNumber": 3, "quote": "Topic 3"}]}],
        })
        with (
            patch.object(document_summary, "get_client", return_value=Mock()),
            patch.object(document_context, "generate", side_effect=group_response) as excerpts,
            patch.object(document_summary, "generate", return_value=response) as synthesis,
        ):
            result = document_summary.summarize_document(pages)
            self.assertEqual([3], result["keyPoints"][0]["pageNumbers"])
            self.assertEqual(3, excerpts.call_count)
            self.assertEqual([1, 2, 3], [p["pageNumber"] for p in json.loads(synthesis.call_args.args[2])])
            synthesis.reset_mock()
            excerpts.side_effect = None
            excerpts.return_value = '{"excerpts":[]}'
            self.assertIsNone(document_summary.summarize_document(pages))
            synthesis.assert_not_called()

    def test_blank_and_oversized_documents_skip_generation(self):
        with patch.object(document_summary, "get_client", return_value=Mock()), patch.object(
            document_context, "generate",
        ) as generate:
            self.assertIsNone(document_summary.summarize_document([
                document_summary.SummaryPage(pageNumber=1, text="[Trang trắng]"),
            ]))
            self.assertIsNone(document_summary.summarize_document([
                document_summary.SummaryPage(pageNumber=1, text="x" * (12 * 12_000 + 1)),
            ]))
            generate.assert_not_called()

    def test_internal_endpoint_checks_key_and_reports_generation_failure(self):
        request = document_summary.SummaryRequest(pages=[])
        with (
            patch.object(document_summary.settings, "ai_service_internal_key", "internal"),
            patch.object(document_summary, "summarize_document", side_effect=RuntimeError),
        ):
            with self.assertRaises(HTTPException) as unauthorized:
                document_summary.document_summary_endpoint(request, "wrong")
            self.assertEqual(401, unauthorized.exception.status_code)
            with self.assertRaises(HTTPException) as failed:
                document_summary.document_summary_endpoint(request, "internal")
            self.assertEqual(503, failed.exception.status_code)
