import json
from contextvars import ContextVar
from dataclasses import dataclass
from time import perf_counter

from loguru import logger


@dataclass
class ChatLog:
    request_id: str
    started: float
    space_id: int | None = None
    attempt_id: str | None = None
    pipeline: str = "legacy"
    include_content: bool = False
    stage: str = "setup"
    attempts: int = 0

    def previews(self, **fields: str) -> dict[str, str]:
        if not self.include_content:
            return {}
        return {key: value if len(value) <= 500 else value[:499] + "\u2026" for key, value in fields.items()}

    def emit(self, event: str, level: str = "INFO", **fields):
        values = {
            "space_id": self.space_id, "attempt_id": self.attempt_id, "pipeline": self.pipeline,
            "stage": self.stage, "elapsed_ms": self.elapsed_ms(), **fields,
        }
        details = " ".join(f"{key}={json.dumps(value, ensure_ascii=False)}" for key, value in values.items())
        for separator in ("\u0085", "\u2028", "\u2029"):
            details = details.replace(separator, f"\\u{ord(separator):04x}")
        logger.log(level, "chat.{} request_id={} {}", event, self.request_id, details)

    def elapsed_ms(self):
        return round((perf_counter() - self.started) * 1000)


active_chat_log: ContextVar[ChatLog | None] = ContextVar("active_chat_log", default=None)
