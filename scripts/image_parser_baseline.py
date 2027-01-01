"""Image baseline from 0052, only for the standalone comparison script."""
import base64
from contextlib import closing
import io
import math
from threading import Lock
import time
import pypdfium2
from loguru import logger
from app.core.config import settings
from app.services.openai_service import RetryableGenerationError, get_client, generate


MAX_IMAGE_EDGE = 2400
_PDFIUM_LOCK = Lock()

from app.services.parser_service import IMAGE_INSTRUCTIONS


def _render_png(document, page_index):
    # PDFium calls must not overlap even when two uploads are parsed concurrently.
    with _PDFIUM_LOCK, closing(document[page_index]) as page:
        width, height = page.get_size()
        edge = max(width, height)
        if not math.isfinite(edge) or min(width, height) <= 0:
            raise ValueError("Invalid PDF page dimensions")
        scale = min(200 / 72, MAX_IMAGE_EDGE / edge)
        bitmap = page.render(scale=scale)
        try:
            with bitmap.to_pil() as image, io.BytesIO() as output:
                image.save(output, format="PNG")
                return output.getvalue()
        finally:
            bitmap.close()


def _read_page_image(client, model, png, deadline):
    content = [{"role": "user", "content": [
        {"type": "input_image", "image_url": "data:image/png;base64," + base64.b64encode(png).decode("ascii"),
         "detail": "high"},
    ]}]
    for attempt in range(2):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("PDF parsing deadline exceeded")
        try:
            attempt_client = client.with_options(
                timeout=min(settings.pdf_page_timeout_seconds, remaining), max_retries=0,
            )
            markdown = generate(attempt_client, model, content, IMAGE_INSTRUCTIONS, operation="pdf_parsing").strip()
            if not markdown:
                raise RetryableGenerationError("Empty page extraction")
        except (RetryableGenerationError, TimeoutError):
            if attempt == 1:
                raise
        else:
            if time.monotonic() >= deadline:
                raise TimeoutError("PDF parsing deadline exceeded")
            return markdown


def parse_pdf_images(pdf_bytes, deadline):
    if time.monotonic() >= deadline:
        raise TimeoutError("PDF parsing deadline exceeded")
    with _PDFIUM_LOCK:
        document = pypdfium2.PdfDocument(pdf_bytes)
    try:
        with _PDFIUM_LOCK:
            page_count = len(document)
        if not page_count:
            raise ValueError("PDF không có trang để xử lý")
        client = get_client()
        model = settings.openai_parser_model
        pages = []
        for page_index in range(page_count):
            page_num = page_index + 1
            try:
                if time.monotonic() >= deadline:
                    raise TimeoutError("PDF parsing deadline exceeded")
                png = _render_png(document, page_index)
                text = _read_page_image(client, model, png, deadline)
                pages.append({"pageNumber": page_num, "text": text})
                del png
            except Exception as error:
                logger.warning(
                    "PDF image parsing failed on page {} of {} (reason={}, remaining_seconds={:.2f})",
                    page_num, page_count,
                    "pdf_deadline_exceeded" if isinstance(error, TimeoutError)
                    else getattr(error, "error_type", type(error).__name__),
                    max(0, deadline - time.monotonic()),
                )
                raise
        return pages
    finally:
        with _PDFIUM_LOCK:
            document.close()
