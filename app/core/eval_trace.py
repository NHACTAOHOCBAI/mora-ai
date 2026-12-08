"""Local, opt-in telemetry for a dedicated evaluation Space."""

import json
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

from loguru import logger

from app.core.config import settings

_capture = ContextVar("eval_capture", default=None)


@lru_cache(maxsize=1)
def _tracer(endpoint):
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    provider = TracerProvider(resource=Resource.create({
        "service.name": "mora-ai", "openinference.project.name": "mora-smoke",
    }))
    provider.add_span_processor(BatchSpanProcessor(
        OTLPSpanExporter(endpoint=endpoint, timeout=3), schedule_delay_millis=500,
    ))
    return provider.get_tracer("mora.eval")


@contextmanager
def capture_eval(request, authenticated):
    space_id = request.space_id or request.spaceId
    if not (authenticated and request.request_id and settings.eval_space_id is not None
            and space_id == settings.eval_space_id and settings.eval_capture_dir):
        yield
        return

    tracer = None
    try:
        if settings.eval_otlp_endpoint:
            tracer = _tracer(settings.eval_otlp_endpoint)
    except Exception as error:
        logger.warning("Could not initialize eval telemetry ({})", type(error).__name__)

    capture = {
        "requestId": str(request.request_id), "spaceId": space_id,
        "outcome": "error", "sources": [], "synthesisAttempts": 0, "steps": [],
    }
    token = _capture.set((capture, tracer))
    try:
        with eval_span("chat", {}) as span:
            if span is not None:
                capture["traceId"] = f"{span.get_span_context().trace_id:032x}"
            yield
    finally:
        _capture.reset(token)
        temporary = None
        try:
            directory = Path(settings.eval_capture_dir)
            directory.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory,
                                    suffix=".tmp", delete=False) as stream:
                temporary = Path(stream.name)
                json.dump(capture, stream, ensure_ascii=False)
            temporary.replace(directory / f"{request.request_id}.json")
        except OSError as error:
            logger.warning("Could not write eval capture ({})", type(error).__name__)
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    logger.debug("Could not remove temporary eval capture")


def record_eval_sources(sources):
    active = _capture.get()
    if active is not None:
        capture, _ = active
        capture["synthesisAttempts"] += 1
        capture["sources"] = [
            {key: source.get(key) for key in ("documentId", "pageNumber", "text", "evidenceTask")}
            for source in sources
        ]


def record_eval_result(outcome):
    active = _capture.get()
    if active is not None:
        capture, _ = active
        capture.update(outcome=outcome, model=settings.openai_model,
                       embeddingModel=settings.openai_embedding_model,
                       retrievalEnabled=settings.retrieval_enabled)


@contextmanager
def eval_span(step, data):
    active = _capture.get()
    if active is None:
        yield None
        return
    capture, tracer = active
    started = perf_counter()
    try:
        if tracer is None:
            yield None
            return

        from opentelemetry.trace import StatusCode

        attributes = {"mora.request_id": capture["requestId"], "mora.space_id": capture["spaceId"]}
        for key in ("attempt", "round", "taskIndex", "firstPage", "lastPage"):
            if type(data.get(key)) is int:
                attributes[f"mora.{key}"] = data[key]
        if step == "synthesis":
            attributes["mora.source_pages"] = [
                f"{source['documentId']}:{source['pageNumber']}" for source in capture["sources"]
            ]
        with tracer.start_as_current_span(
            step, attributes=attributes, record_exception=False, set_status_on_exception=False,
        ) as span:
            try:
                yield span
            except Exception:
                span.set_status(StatusCode.ERROR)
                raise
            finally:
                if step == "chat":
                    span.set_attribute("mora.outcome", capture["outcome"])
    finally:
        capture["steps"].append({"name": step, "durationMs": round((perf_counter() - started) * 1000, 2)})
