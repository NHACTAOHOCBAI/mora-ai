"""Opt-in diagnostic events for regular Space chat."""

from contextlib import contextmanager
from contextvars import ContextVar
import json
import time
from urllib.request import Request, urlopen

from loguru import logger

from app.core.config import settings
from app.core.eval_trace import eval_span

_run = ContextVar("space_chat_trace", default=None)
_parent = ContextVar("space_chat_trace_parent", default=None)
_coordinates = ContextVar("space_chat_trace_coordinates", default={})


class TraceRun:
    def __init__(self, request_id, key):
        self.request_id = request_id
        self.key = key
        self.events = []
        self.missing = []
        self.delivery_failures = 0
        self.truncated = False
        self.serial = 0
        self.pending = {}
        self.latest = {}

    def identity(self, step):
        self.serial += 1
        return f"{step}:{self.serial}"

    def send(self, events, timeout=0.2):
        if not events:
            return True
        try:
            request = Request(
                f"{settings.backend_url.rstrip('/')}/api/internal/chat-trace",
                data=json.dumps({"requestId": str(self.request_id), "events": events}, ensure_ascii=False).encode(),
                headers={"Content-Type": "application/json", "X-AI-Service-Key": self.key}, method="POST",
            )
            with urlopen(request, timeout=timeout):
                return True
        except Exception:
            logger.debug("Could not deliver Space AI trace event")
            return False

    def event(self, step, instance, parent, state, data, *, target=None, target_instance=None, duration=None):
        if len(self.events) >= 389:
            self.truncated = True
            return
        event = {
            "sequence": len(self.events) + 10, "stepId": step, "instanceId": instance,
            "parentId": parent, "state": state, "target": target, "at": int(time.time() * 1000),
            "durationMs": duration, "data": dict(data), "targetInstanceId": target_instance,
            **_coordinates.get(),
        }
        self.events.append(event)
        if self.delivery_failures >= 3 or not self.send([event]):
            self.missing.append(event)
            self.delivery_failures += 1
        else:
            self.delivery_failures = 0


@contextmanager
def capture_chat_trace(request_id, enabled):
    key = (settings.ai_service_internal_key or "").strip()
    if not (request_id and enabled and key):
        yield
        return
    run = TraceRun(request_id, key)
    token = _run.set(run)
    try:
        yield
    finally:
        # Idempotent reconciliation, including when the chat pipeline raises.
        footer = {
            "sequence": 399, "stepId": "trace_footer", "instanceId": "trace_footer", "state": "done",
            "at": int(time.time() * 1000),
            "data": {"expectedLast": len(run.events) + 9, "truncated": run.truncated},
        }
        # The last sequence is reserved for the footer, even when the buffer fills.
        run.send([event for event in run.missing if event["sequence"] < 399] + [footer], timeout=1)
        _run.reset(token)


@contextmanager
def trace_coordinates(**coordinates):
    token = _coordinates.set({**_coordinates.get(), **coordinates})
    try:
        yield
    finally:
        _coordinates.reset(token)


class Span:
    def __init__(self, step, data, *, reference=False):
        self.run = _run.get()
        self.step = step
        self.parent = _parent.get()
        self.id = None
        if self.run:
            if reference:
                self.id = step if step == "dispatch" else self.run.latest.get(step) or self.run.identity(step)
            else:
                self.id = self.run.pending.pop(step, None) or self.run.identity(step)
                self.run.latest[step] = self.id
        self.data = data
        self.final_state = "done"
        self.started = time.monotonic()

    def emit(self, state, data=None, *, target=None, target_instance=None):
        if self.run:
            duration = None if state in ("running", "branch") else int((time.monotonic() - self.started) * 1000)
            self.run.event(self.step, self.id, self.parent, state, data or {},
                           target=target, target_instance=target_instance, duration=duration)

    def output(self, **data):
        self.data.update(data)

    def branch(self, target, **data):
        if not self.run:
            return
        if target in ("usage", "save", "result"):
            target_instance = target
        else:
            target_instance = self.run.pending.get(target) or self.run.identity(target)
            self.run.pending[target] = target_instance
        self.emit("branch", data, target=target, target_instance=target_instance)

    def note(self, state, **data):
        self.emit(state, data)


@contextmanager
def trace_step(step, **data):
    coordinates = {key: data[key] for key in ("round", "taskIndex", "attempt") if key in data}
    with trace_coordinates(**coordinates), eval_span(step, data):
        span = Span(step, data)
        span.emit("running", data)
        token = _parent.set(span.id)
        try:
            yield span
        except Exception as error:
            span.emit("failed", {**span.data, "errorType": getattr(error, "error_type", type(error).__name__),
                                 "httpStatus": getattr(error, "status_code", None)})
            raise
        else:
            span.emit(span.final_state, span.data)
        finally:
            _parent.reset(token)


def trace_branch(step, target, **data):
    Span(step, {}, reference=True).branch(target, **data)


def trace_note(step, state, **data):
    Span(step, {}).note(state, **data)


def trace_call(step, operation, summarize, **data):
    with trace_step(step, **data) as span:
        value = operation()
        if span.run:
            span.output(**summarize(value))
        return value


def trace_sources(items):
    return [
        {"documentId": item.get("documentId"), "documentName": item.get("documentName"),
         "pageNumber": item.get("pageNumber"),
         "text": (item.get("text") or item.get("quote") or item.get("content") or "")[:300]}
        for item in (items or [])[:5]
    ]
