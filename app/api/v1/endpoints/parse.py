import anyio
from fastapi import APIRouter, UploadFile, File, HTTPException
from loguru import logger
from app.services.parser_service import PARSE_TIMEOUT_SECONDS, parse_pdf_images
from app.core.usage_tracking import collect_usage
from app.core.runtime_config import RuntimeConfigurationError

router = APIRouter()


def _parse_with_usage(content: bytes):
    with collect_usage() as usage:
        parsed_pages = parse_pdf_images(content)
        return {"status": "success", "pages": parsed_pages, "usage": usage}


@router.post("/parse")
async def parse_pdf_endpoint(
    file: UploadFile = File(...)
):
    logger.info(f"Received PDF parsing request: filename='{file.filename}'")
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Chỉ hỗ trợ tệp PDF.")
    
    try:
        with anyio.fail_after(PARSE_TIMEOUT_SECONDS):
            content = await file.read()
            return await anyio.to_thread.run_sync(_parse_with_usage, content, abandon_on_cancel=True)
    except RuntimeConfigurationError:
        raise HTTPException(status_code=503, detail="Dịch vụ AI chưa được cấu hình.") from None
    except Exception as exc:
        logger.warning("PDF parsing failed: {}", type(exc).__name__)
        raise HTTPException(status_code=503, detail="Không thể xử lý tài liệu PDF. Vui lòng thử lại sau.")
