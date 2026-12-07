from contextvars import ContextVar
from dataclasses import dataclass
from time import perf_counter

from loguru import logger


@dataclass
class ChatLog:
    request_id: str
    started: float
    stage: str = "setup"
    attempts: int = 0

    def emit(self, event: str, level: str = "INFO", **fields):
        details = " ".join(f"{key}={value}" for key, value in fields.items())
        logger.log(level, "chat.{} request_id={} {}", event, self.request_id, details)

    def elapsed_ms(self):
        return round((perf_counter() - self.started) * 1000)


active_chat_log: ContextVar[ChatLog | None] = ContextVar("active_chat_log", default=None)
