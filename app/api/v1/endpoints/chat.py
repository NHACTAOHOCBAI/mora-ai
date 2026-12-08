import hmac
from time import perf_counter
from uuid import uuid4

from fastapi import APIRouter, Header, HTTPException
from openai import OpenAI, OpenAIError
from app.schemas.chat import ChatRequest, ChatResponse, ChatSummarizeRequest, ChatSummarizeResponse
from app.services.chat_service import generate_chat_response, generate_chat_summary
from app.services.openai_service import AI_ERROR, AI_CONFIGURATION_ERROR, get_client
from app.core.config import settings
from app.core.runtime_config import RuntimeConfigurationError
from app.core.usage_tracking import collect_usage
from app.core.chat_trace import capture_chat_trace, trace_branch, trace_step
from app.core.chat_logging import ChatLog, active_chat_log

router = APIRouter()

def _validation_message(error: OpenAIError) -> str:
    status = getattr(error, "status_code", None)
    if status == 401:
        return "API key không hợp lệ, đã hết hạn hoặc đã bị thu hồi."
    if status == 403:
        return "API key không có quyền dùng model này."
    if status == 404:
        return "Model không tồn tại hoặc không khả dụng với API key này."
    if status == 429:
        return "Tài khoản đã chạm hạn mức hoặc quota của OpenAI."
    return "Không thể xác minh với OpenAI lúc này."

@router.post("/config/validate")
def validate_runtime_configuration():
    """Verify stored credentials and model access without exposing provider secrets."""
    checks = []
    try:
        client = get_client()
    except RuntimeConfigurationError:
        return {"valid": False, "checks": [{"name": "Kết nối Mora", "valid": False, "message": AI_CONFIGURATION_ERROR}]}

    configs = [
        ("Chat", client, [settings.openai_model, settings.openai_parser_model, settings.openai_embedding_model]),
        ("Benchmark", OpenAI(api_key=settings.benchmark_judge_api_key.strip(), timeout=settings.openai_timeout,
                               max_retries=0), [settings.benchmark_judge_model, settings.benchmark_judge_embedding_model]),
    ]
    for name, provider, models in configs:
        try:
            for model in dict.fromkeys(model for model in models if model):
                provider.models.retrieve(model)
            checks.append({"name": name, "valid": True, "message": "API key và các model đã được OpenAI chấp nhận."})
        except OpenAIError as error:
            checks.append({"name": name, "valid": False, "message": _validation_message(error)})
        except Exception:
            checks.append({"name": name, "valid": False, "message": "Không thể xác minh với OpenAI lúc này."})
    return {"valid": all(check["valid"] for check in checks), "checks": checks}

@router.post("/chat", response_model=ChatResponse)
def chat_endpoint(request: ChatRequest, x_ai_service_key: str | None = Header(default=None)):
    chat_log = ChatLog(
        str(request.request_id or uuid4()), perf_counter(),
        space_id=request.space_id or request.spaceId,
        attempt_id=str(request.progress_id) if request.progress_id else None,
        pipeline="metadata" if request.use_document_page_api else "legacy",
        include_content=settings.chat_trace_include_questions,
    )
    token = active_chat_log.set(chat_log)
    try:
        chat_log.emit("started", outcome="started", **chat_log.previews(question=request.question))
        key = (settings.ai_service_internal_key or "").strip()
        trace_enabled = bool(request.trace_enabled and key and isinstance(x_ai_service_key, str)
                             and hmac.compare_digest(key.encode(), x_ai_service_key.encode()))
        with capture_chat_trace(request.request_id, trace_enabled), collect_usage() as usage:
            trace_branch("dispatch", "pipeline")
            try:
                with trace_step("pipeline", question=request.question[:1000]) as trace:
                    response = generate_chat_response(request)
                    trace.output(answerFound=response.answerFound, answer=response.answer[:1000],
                                 citationCount=len(response.citations))
            except Exception:
                trace_branch("pipeline", "result", reason="python_request_failed")
                raise
            response.usage = usage
            return response
    except Exception as error:
        chat_log.emit(
            "completed", "ERROR", outcome="error", stage=chat_log.stage,
            error_type=type(error).__name__, attempts=chat_log.attempts,
            elapsed_ms=chat_log.elapsed_ms(),
        )
        detail = AI_CONFIGURATION_ERROR if isinstance(error, RuntimeConfigurationError) else AI_ERROR
        raise HTTPException(status_code=503, detail=detail) from None
    finally:
        active_chat_log.reset(token)

@router.post("/chat/summarize", response_model=ChatSummarizeResponse)
def chat_summarize_endpoint(request: ChatSummarizeRequest):
    try:
        with collect_usage() as usage:
            response = generate_chat_summary(request)
            response.usage = usage
            return response
    except RuntimeConfigurationError:
        raise HTTPException(status_code=503, detail=AI_CONFIGURATION_ERROR) from None
    except Exception:
        raise HTTPException(status_code=503, detail=AI_ERROR) from None
