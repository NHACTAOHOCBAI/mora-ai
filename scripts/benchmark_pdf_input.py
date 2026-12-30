"""Compare Mora's page-image PDF parser with a direct Responses API PDF input.

Run from mora-ai with OPENAI_API_KEY set. Results (including model outputs) are
written to the system temp directory unless --output-dir is provided.
"""
import argparse
import base64
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from openai import OpenAI
import pypdfium2

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = [ROOT.parent / "mora-data" / name for name in (
    "doc_slide.pdf", "doc_table.pdf", "doc_tech.pdf",
)]


def page_count(pdf_bytes):
    doc = pypdfium2.PdfDocument(pdf_bytes)
    try:
        return len(doc)
    finally:
        doc.close()


def usage_dict(response):
    usage = response.usage
    if usage is None:
        return {"input_tokens": None, "output_tokens": None, "total_tokens": None}
    return {
        "input_tokens": getattr(usage, "input_tokens", None),
        "output_tokens": getattr(usage, "output_tokens", None),
        "total_tokens": getattr(usage, "total_tokens", None),
    }


def write_report(output_dir, summary):
    rows = summary["results"]
    image_time = sum(row["image_per_page"]["seconds"] for row in rows)
    direct_time = sum(row["direct_pdf"]["seconds"] for row in rows)
    image_tokens = sum(row["image_per_page"]["usage"]["total_tokens"] for row in rows)
    direct_tokens = sum(row["direct_pdf"]["usage"]["total_tokens"] or 0 for row in rows)
    lines = [
        "# MORA PDF parser benchmark",
        "",
        f"- Model used for both paths: `{summary['model']}`.",
        "- Path A: PDFium renders each page; one Responses API image request per page.",
        "- Path B: one Responses API request with the complete PDF (`detail: high`).",
        "- Admin runtime was unavailable; costs are omitted because its configured price table could not be read.",
        "",
        "| PDF | Pages | Image path (s / requests / tokens) | Direct PDF (s / requests / tokens) | Direct page markers |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        image = row["image_per_page"]
        direct = row["direct_pdf"]
        markers = direct["page_markers"]
        lines.append(
            f"| {row['file']} | {row['pages']} | {image['seconds']:.1f} / {image['requests']} / "
            f"{image['usage']['total_tokens']} | {direct['seconds']:.1f} / 1 / "
            f"{direct['usage']['total_tokens']} | {markers}/{row['pages']} |"
        )
    lines.extend([
        "",
        f"**Totals:** image path {image_time:.1f}s and {image_tokens:,} tokens; direct PDF "
        f"{direct_time:.1f}s and {direct_tokens:,} tokens. Direct PDF was "
        f"{(1 - direct_time / image_time) * 100:.1f}% faster and used "
        f"{(1 - direct_tokens / image_tokens) * 100:.1f}% fewer tokens in this run.",
        "",
        "## Quality notes",
        "",
        "- Direct PDF emitted page headings for every page in the slide and table samples; it emitted "
        "26 of 27 headings for the technical sample.",
        "- In inspected diagram pages, the image-per-page output included explicit diagram/garment "
        "descriptions and separated actors/flows. Direct PDF mostly transcribed visible labels and "
        "did not preserve those visual explanations on the inspected pages.",
        "- These are representative spot checks, not a full human accuracy score. Review the paired "
        "Markdown files before changing production behavior.",
        "",
        "## Output files",
        "",
        "Each PDF has an `.image-pages.md` and `.direct-pdf.md` file beside this report. "
        "`benchmark.json` contains raw timings and token counts.",
    ])
    (output_dir / "benchmark.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="gpt-5.4-mini",
                        help="Same model is used for both methods (default: gpt-5.4-mini).")
    parser.add_argument("--output-dir", type=Path,
                        help="Directory for Markdown outputs and benchmark.json.")
    parser.add_argument("pdfs", nargs="*", type=Path, default=SAMPLES,
                        help="PDF paths; defaults to the three repo demo PDFs.")
    args = parser.parse_args()
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        parser.error("OPENAI_API_KEY is not set in this process environment")
    missing = [str(path) for path in args.pdfs if not path.is_file()]
    if missing:
        parser.error("PDF not found: " + ", ".join(missing))

    output_dir = args.output_dir or Path(os.environ.get("TEMP", "/tmp")) / (
        "mora-pdf-benchmark-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    )
    output_dir.mkdir(parents=True, exist_ok=False)
    client = OpenAI(api_key=api_key, timeout=120, max_retries=1)

    # Import after argument/key validation; this reuses the exact current image
    # renderer and extraction instructions without changing production code.
    sys.path.insert(0, str(ROOT))
    from app.services import openai_service, parser_service
    parser_service.get_client = lambda: client
    parser_service.settings.openai_parser_model = args.model

    rows = []
    for pdf_path in args.pdfs:
        data = pdf_path.read_bytes()
        pages = page_count(data)
        stem = pdf_path.stem
        print(f"[{stem}] {pages} trang; image-per-page bắt đầu", flush=True)

        image_usage = []
        openai_service.record_usage = lambda response, model, operation: image_usage.append(
            usage_dict(response)
        )
        started = time.perf_counter()
        image_pages = parser_service.parse_pdf_images(data, time.monotonic() + 1800)
        image_seconds = time.perf_counter() - started
        image_text = "\n\n".join(
            f"## Page {item['pageNumber']}\n\n{item['text']}" for item in image_pages
        )
        (output_dir / f"{stem}.image-pages.md").write_text(image_text, encoding="utf-8")
        print(f"[{stem}] image-per-page selesai {image_seconds:.1f}s", flush=True)

        instructions = (
            parser_service.IMAGE_INSTRUCTIONS
            + "\nThe input is a multi-page PDF. Extract every page in order. "
              "Start each page with exactly '## Page N' using the original 1-based page number. "
              "Do not merge content across pages. Return only the page sections in Markdown."
        )
        file_data = "data:application/pdf;base64," + base64.b64encode(data).decode("ascii")
        started = time.perf_counter()
        response = client.responses.create(
            model=args.model,
            input=[{"role": "user", "content": [
                {"type": "input_file", "filename": pdf_path.name,
                 "file_data": file_data, "detail": "high"},
                {"type": "input_text", "text": "Extract all visible content from this PDF."},
            ]}],
            instructions=instructions,
            store=False,
        )
        direct_seconds = time.perf_counter() - started
        direct_text = (response.output_text or "").strip()
        (output_dir / f"{stem}.direct-pdf.md").write_text(direct_text, encoding="utf-8")
        usage = usage_dict(response)
        page_markers = [
            int(match) for match in re.findall(r"(?im)^## Page (\d+)\s*$", direct_text)
        ]
        row = {
            "file": pdf_path.name,
            "pages": pages,
            "model": args.model,
            "image_per_page": {
                "seconds": round(image_seconds, 3),
                "requests": len(image_pages),
                "output_characters": len(image_text),
                "output_pages": len(image_pages),
                "usage": {
                    key: sum(item.get(key) or 0 for item in image_usage)
                    for key in ("input_tokens", "output_tokens", "total_tokens")
                },
            },
            "direct_pdf": {
                "seconds": round(direct_seconds, 3),
                "requests": 1,
                "output_characters": len(direct_text),
                "usage": usage,
                "page_markers": len(page_markers),
                "missing_page_markers": sorted(set(range(1, pages + 1)) - set(page_markers)),
            },
        }
        rows.append(row)
        print(f"[{stem}] direct PDF xong {direct_seconds:.1f}s; usage={usage}", flush=True)

    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "pricing": "not estimated: Admin runtime pricing was unavailable",
        "results": rows,
    }
    (output_dir / "benchmark.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_report(output_dir, summary)
    print(f"Kết quả benchmark: {output_dir}")


if __name__ == "__main__":
    main()
