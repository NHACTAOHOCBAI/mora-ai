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
_step = ContextVar("eval_step", default=None)
_AI_ROOT = Path(__file__).resolve().parents[2]


def capture_directory(configured):
    """Resolve relative capture paths from the shared workspace, like the runner."""
    path = (_AI_ROOT.parent / configured).resolve()
    # Older launch instructions used the terminal's working directory.
    if path == _AI_ROOT / "eval" / "captures":
        return _AI_ROOT.parent / "eval" / "captures"
    return path


def annotate_eval(**attributes):
    details = _step.get()
    if details is not None:
        details.update(attributes)


def annotate_chunks(items, score_key=None, decisions=None):
    if _step.get() is None:
        return
    chunks = []
    for rank, item in enumerate(items, 1):
        chunk = {key: item.get(key) for key in ("chunkId", "documentId", "pageNumber", "chunkType")}
        chunk["rank"] = rank
        if score_key and score_key in item:
            chunk["score"] = float(item[score_key])
        if decisions:
            chunk["decision"] = decisions.get(item.get("chunkId"))
        chunks.append(chunk)
    annotate_eval(chunks=chunks)


def annotate_eval_pages(sources, key="output_pages"):
    if _step.get() is not None:
        annotate_eval(**{key: _source_pages(sources), f"{key}_count": len(sources)})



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
        "retrievedPages": [],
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
            directory = capture_directory(settings.eval_capture_dir)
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
            {"sourceId": f"S{i}", **{key: source[key] for key in ("documentId", "pageNumber", "text", "evidenceTask", "sectionPath",
                                          "chunkId", "chunkType", "tableContext", "diagramEvidence",
                                          "diagramPosition") if key in source}}
            for i, source in enumerate(sources, 1)
        ]


def _source_pages(sources):
    return list(dict.fromkeys(
        f"{source['documentId']}:{source['pageNumber']}"
        for source in sources
        if type(source.get("documentId")) is int and type(source.get("pageNumber")) is int
    ))


def record_eval_retrieved_sources(sources):
    active = _capture.get()
    if active is not None:
        capture, _ = active
        capture["retrievedPages"] = list(dict.fromkeys(
            capture["retrievedPages"] + _source_pages(sources)
        ))


def record_eval_result(outcome):
    active = _capture.get()
    if active is not None:
        capture, _ = active
        capture.update(outcome=outcome, model=settings.openai_model,
                       embeddingModel=settings.openai_embedding_model,
                       retrievalEnabled=settings.retrieval_enabled)


@contextmanager
def eval_span(step, data, *, kind="CHAIN"):
    active = _capture.get()
    if active is None:
        yield None
        return

    capture, tracer = active
    started = perf_counter()
    details = dict(data)
    parent = _step.get() or {}
    for key in ("round", "taskIndex"):
        if key in parent:
            details.setdefault(key, parent[key])
    if step == "synthesis":
        details["sourcePages"] = _source_pages(capture["sources"])
    token = _step.set(details)
    try:
        if tracer is None:
            yield from _run_step(step, details, capture, None)
        else:
            with tracer.start_as_current_span(
                step, record_exception=False, set_status_on_exception=False,
            ) as span:
                yield from _run_step(step, details, capture, span, kind)
    finally:
        _step.reset(token)
        capture["steps"].append({
            "name": step, **details, "durationMs": round((perf_counter() - started) * 1000, 2),
        })


def _run_step(step, details, capture, span, kind="CHAIN"):
    try:
        yield span
    except Exception as error:
        details.update(
            status="error",
            error_type=getattr(error, "error_type", type(error).__name__),
        )
        status_code = getattr(error, "status_code", None)
        if isinstance(status_code, int):
            details["http_status"] = status_code
        raise
    finally:
        details.setdefault("status", "ok")
        if step == "chat":
            details.update(outcome=capture["outcome"], synthesis_attempts=capture["synthesisAttempts"])
            if capture.get("model"):
                details["model"] = capture["model"]
        elif step == "retrieval":
            details["retrievedPages"] = capture["retrievedPages"]
        if span is not None:
            from opentelemetry.trace import StatusCode

            span.set_attribute("openinference.span.kind", kind)
            span.set_attribute("mora.request_id", capture["requestId"])
            span.set_attribute("mora.space_id", capture["spaceId"])
            field_names = {"sourcePages": "source_pages", "retrievedPages": "retrieved_pages"}
            for key, value in details.items():
                # Local validation details may include excerpts. Never export them to OTLP.
                if value is not None and key not in {"citationDetails", "tableDetails", "missing_points", "numerical_errors", "missingInformation"}:
                    name = key if key.startswith(("llm.", "embedding.")) else f"mora.{field_names.get(key, key)}"
                    span.set_attribute(name, json.dumps(value) if key == "chunks" else value)
            span.set_status(StatusCode.ERROR if details["status"] == "error" else StatusCode.OK)
