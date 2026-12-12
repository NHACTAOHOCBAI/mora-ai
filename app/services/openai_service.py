"""Server-owned OpenAI access. Never accept credentials from requests."""
import hashlib

from openai import APIConnectionError, OpenAI, OpenAIError
from loguru import logger
from app.core.config import settings
from app.core.runtime_config import refresh_runtime_config, RuntimeConfigurationError
from app.core.eval_trace import eval_span
from app.core.usage_tracking import record_usage

AI_ERROR = "Dịch vụ AI đang gặp sự cố. Vui lòng thử lại sau."
AI_CONFIGURATION_ERROR = "Dịch vụ AI chưa được cấu hình. Vui lòng liên hệ quản trị viên."

def get_client():
    refresh_runtime_config()
    if not settings.openai_api_key or not settings.openai_api_key.strip():
        logger.error("Admin AI configuration did not include a provider key")
        raise RuntimeConfigurationError("Provider key missing from Admin configuration")
    key = settings.openai_api_key.strip()
    fingerprint = hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]
    logger.info("OpenAI credential loaded (length={}, sha256={})", len(key), fingerprint)
    return OpenAI(api_key=key, timeout=settings.openai_timeout,
                  max_retries=settings.openai_max_retries)

class RetryableGenerationError(RuntimeError):
    """Transient provider failure or an empty text response."""


def generate(client, model, prompt, instructions, schema=None, operation="chat"):
    kwargs = dict(model=model, input=prompt, instructions=instructions, store=False)
    with eval_span(operation, {"llm.model_name": model, "structured": schema is not None}, kind="LLM"):
        try:
            if schema:
                response = client.responses.parse(**kwargs, text_format=schema)
                if response.status != "completed" or response.output_parsed is None:
                    logger.error("OpenAI structured response chưa hoàn tất hoặc bị từ chối.")
                    raise RuntimeError(AI_ERROR)
                record_usage(response, model, operation)
                return response.output_parsed.model_dump_json()
            response = client.responses.create(**kwargs)
            if response.status != "completed":
                logger.error("OpenAI response chưa hoàn tất hoặc không có nội dung.")
                raise RuntimeError(AI_ERROR)
            if not (response.output_text or "").strip():
                raise RetryableGenerationError(AI_ERROR)
            record_usage(response, model, operation)
            return response.output_text
        except OpenAIError as error:
            logger.error("OpenAI request failed: type={}, HTTP={}, code={}, param={}, message={}",
                         type(error).__name__, getattr(error, "status_code", None),
                         getattr(error, "code", None), getattr(error, "param", None),
                         getattr(error, "message", "")[:500])
            status = getattr(error, "status_code", None)
            retryable = isinstance(error, APIConnectionError) or status in (408, 409, 429) or (
                isinstance(status, int) and status >= 500
            )
            safe_error = (RetryableGenerationError if retryable else RuntimeError)(AI_ERROR)
            safe_error.status_code = status
            safe_error.error_type = type(error).__name__
            raise safe_error from None

def embed(client, texts, operation="embedding"):
    with eval_span(operation, {"embedding.model_name": settings.openai_embedding_model}, kind="EMBEDDING"):
        response = client.embeddings.create(model=settings.openai_embedding_model,
                                            input=texts, dimensions=1536)
        items = sorted(response.data, key=lambda item: item.index)
        if len(items) != len(texts) or any(len(item.embedding) != 1536 for item in items):
            raise RuntimeError(AI_ERROR)
        record_usage(response, settings.openai_embedding_model, operation)
        return [item.embedding for item in items]
