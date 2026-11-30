"""Best-effort reporting of chat milestones to the Space backend."""

import json
from urllib.error import URLError
from urllib.request import Request, urlopen
from uuid import UUID

from loguru import logger

from app.core.config import settings


def report_progress(request_id: UUID | None, stage: str) -> None:
    key = (settings.ai_service_internal_key or "").strip()
    if request_id is None or not key:
        return
    try:
        request = Request(
            f"{settings.backend_url.rstrip('/')}/api/internal/chat-progress",
            data=json.dumps({"requestId": str(request_id), "stage": stage}).encode("utf-8"),
            headers={"Content-Type": "application/json", "X-AI-Service-Key": key},
            method="POST",
        )
        with urlopen(request, timeout=0.4):
            pass
    except (URLError, OSError, ValueError):
        logger.debug("Could not deliver AI chat milestone {}", stage)
