from time import monotonic

import anyio
from fastapi import APIRouter, UploadFile, File, HTTPException
from loguru import logger
from app.core.config import settings
from app.services.parser_service import parse_pdf_direct
from app.core.usage_tracking import collect_usage
from app.core.runtime_config import RuntimeConfigurationError

router = APIRouter()


def _parse_with_usage(content: bytes, deadline: float):
    with collect_usage() as usage:
        parsed_pages = parse_pdf_direct(content, deadline)
        logger.info("PDF usage pages={} input={} output={} cost_vnd={:.2f}",
                    len(parsed_pages), sum(item["inputTokens"] for item in usage),
                    sum(item["outputTokens"] for item in usage),
                    sum(item["estimatedCostVnd"] for item in usage))
        return {"status": "success", "pages": parsed_pages, "usage": usage}


@router.post("/parse")
async def parse_pdf_endpoint(
    file: UploadFile = File(...)
):
    logger.info(f"Received PDF parsing request: filename='{file.filename}'")
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Chỉ hỗ trợ tệp PDF.")
    
    deadline = monotonic() + settings.pdf_parse_timeout_seconds
    try:
        with anyio.fail_after(max(0, deadline - monotonic())):
            content = await file.read()
            return await anyio.to_thread.run_sync(_parse_with_usage, content, deadline, abandon_on_cancel=True)
    except RuntimeConfigurationError:
        raise HTTPException(status_code=503, detail="Dịch vụ AI chưa được cấu hình.") from None
    except Exception as exc:
        logger.warning("PDF parsing failed for {}: {}", file.filename,
                       "pdf_deadline_exceeded" if isinstance(exc, TimeoutError)
                       else getattr(exc, "error_type", type(exc).__name__))
        raise HTTPException(status_code=503, detail="Không thể xử lý tài liệu PDF. Vui lòng thử lại sau.")
