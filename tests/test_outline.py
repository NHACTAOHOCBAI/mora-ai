import json
import unittest
from unittest.mock import Mock, patch

from fastapi import HTTPException

from app.api.v1.endpoints import outline


class OutlineTests(unittest.TestCase):
    def test_long_document_merges_repeated_sections_across_groups(self):
        pages = [outline.OutlinePage(pageNumber=n, text=f"Page {n}") for n in reversed(range(1, 54))]
        with (
            patch.object(outline, "get_client", return_value=Mock()),
            patch.object(outline, "generate") as generate,
        ):
            def model(client, model_name, prompt, instructions, schema, *, operation):
                group = json.loads(prompt)
                if "title" in group[0]:
                    self.assertEqual([item["pageNumber"] for item in group], [1, 24, 25, 48, 49, 53])
                    return json.dumps({"items": [
                        group[0], group[1], {**group[2], "title": "START TOPIC"},
                        {"title": "Next topic", "pageNumber": 49, "level": 1},
                        {"title": "End topic", "pageNumber": 53, "level": 2},
                    ]})
                first, last = group[0]["pageNumber"], group[-1]["pageNumber"]
                return json.dumps({"items": [
                    {"title": "Start topic", "pageNumber": first, "level": 1},
                    {"title": "04.", "pageNumber": first, "level": 2},
                    {"title": "End topic", "pageNumber": last, "level": 2},
                ]})

            generate.side_effect = model
            items = outline.generate_outline(pages)
        self.assertEqual([item.pageNumber for item in items], [1, 24, 49, 53])
        self.assertEqual([item.level for item in items], [1, 2, 1, 2])

    def test_rejects_invalid_page_and_hierarchy(self):
        for item in (
            outline.OutlineItem(title="Chapter", pageNumber=5, level=1),
            outline.OutlineItem(title="Chapter", pageNumber=1, level=3),
        ):
            with self.subTest(item=item), self.assertRaises(ValueError):
                outline._outline_items([item], {1, 2})

    def test_sends_cleaned_candidates_but_keeps_text_for_continuations(self):
        pages = [
            outline.OutlinePage(pageNumber=1, text="# Chapter\n## 04.\n- Copyrights 2023\nContent"),
            outline.OutlinePage(pageNumber=2, text="# CHAPTER\nContinuation"),
        ]
        with (
            patch.object(outline, "get_client", return_value=Mock()),
            patch.object(outline, "generate", return_value=json.dumps({"items": [
                {"title": "Chapter", "pageNumber": 1, "level": 1},
            ]})) as generate,
        ):
            outline.generate_outline(pages)
        sent = json.loads(generate.call_args.args[2])
        self.assertEqual(sent[0]["headings"], ["Chapter"])
        self.assertEqual(sent[1]["headings"], [])
        self.assertIn("Continuation", sent[1]["text"])
        self.assertNotIn("Copyright", sent[0]["text"])

    def test_internal_endpoint_rejects_wrong_key_and_provider_failure_is_an_error(self):
        request = outline.OutlineRequest(pages=[])
        with (
            patch.object(outline.settings, "ai_service_internal_key", "service-key"),
            patch.object(outline, "generate_outline", side_effect=TimeoutError) as generate,
        ):
            with self.assertRaises(HTTPException) as denied:
                outline.outline_endpoint(request, "wrong")
            self.assertEqual(denied.exception.status_code, 401)
            generate.assert_not_called()
            with self.assertRaises(HTTPException) as failed:
                outline.outline_endpoint(request, "service-key")
            self.assertEqual(failed.exception.status_code, 503)
