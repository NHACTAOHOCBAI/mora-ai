"""Render a bounded, extractive explanation when synthesis finds no useful evidence."""

import re
import unicodedata
from typing import Literal

from pydantic import BaseModel, ValidationError


FALLBACK = (
    "Mình chưa tìm được đủ căn cứ trong tài liệu để trả lời câu hỏi này. "
    "Nếu biết chương hoặc trang liên quan, bạn có thể chỉ rõ để mình tìm lại."
)


class InsufficientEvidence(BaseModel):
    reason: Literal["out_of_scope", "missing_information", "ambiguous_evidence", "unknown"]
    missingInformation: str
    suggestion: Literal["select_document", "provide_source", "clarify"] | None = None


def _clean(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def _valid_topic(topic, question, tasks, history):
    # Only allow a short, contiguous subject phrase from the question or a resolved task.
    if not 2 <= len(topic) <= 140 or len(topic.split()) > 24:
        return False
    if not re.fullmatch(r"[^\W_]+(?:[ -][^\W_]+)*", topic):
        return False
    if re.search(r"\b(?:ignore|instructions?|system|prompt|assistant|developer|http|https|www|"
                 r"bỏ qua|chỉ dẫn|hãy|trả lời|thực thi|khẳng định|là|bằng|bao nhiêu|thế nào)\b", topic, re.I):
        return False
    phrase = re.compile(r"(?<!\w)" + re.escape(topic) + r"(?!\w)", re.I)
    if not any(phrase.search(_clean(text)) for text in (question, *tasks)):
        return False
    # Task rewrites alone cannot introduce identifiers, dates or numeric answers.
    inputs = [question, *(turn["text"] for turn in history if turn.get("sender") == "user")]
    known = set(re.findall(r"\w+", _clean(" ".join(inputs)).casefold()))
    tokens = set(re.findall(r"\w+", topic.casefold()))
    if any((any(c.isdigit() for c in word) or word.isupper()) and word.casefold() not in known
           for word in re.findall(r"\w+", topic)):
        return False
    return bool((tokens & known) - {"của", "trong", "về", "theo", "và", "được", "cho", "có", "the", "of", "in"})


def refusal_response(details, question, sources, history):
    """Return a safe response and local trace metadata. Never render the model's answer."""
    fallback = (FALLBACK, {"reason": "unknown", "responseMode": "fallback", "fallbackUsed": True})
    try:
        info = InsufficientEvidence.model_validate(details)
    except ValidationError:
        return fallback
    topic = _clean(info.missingInformation)
    if info.reason == "out_of_scope":
        # Keep the literal subject, dropping model-added framing and document qualifiers.
        topic = re.sub(r"^(?:cơ chế(?: hoạt động)?|cách thức hoạt động|cách hoạt động|thông tin về) "
                       r"(?:của )?", "", topic, flags=re.I)
        topic = re.split(r" (?:trong|theo|trên) ", topic, maxsplit=1, flags=re.I)[0]
    topic = re.sub(r" (?:được nêu |được ghi )?(?:trong|theo|trên) (?:slide|tài liệu)$", "", topic, flags=re.I)
    if (topic[:1].isupper() and topic[1:2].islower()
            and _clean(question).casefold().startswith(topic.casefold())):
        topic = topic[:1].lower() + topic[1:]
    tasks = [s["evidenceTask"] for s in sources if s.get("evidenceTask")]
    if info.reason == "unknown" or not _valid_topic(topic, question, tasks, history):
        return fallback
    if info.reason == "out_of_scope":
        answer = f"Trong tài liệu đang chọn, mình chưa tìm thấy thông tin về {topic}."
        if info.suggestion == "select_document":
            answer += " Bạn có thể chọn thêm tài liệu liên quan để mình tra cứu."
    elif info.reason == "ambiguous_evidence":
        answer = f"Thông tin trong các đoạn đã tra cứu chưa đủ rõ để xác định {topic}."
        if info.suggestion == "clarify":
            answer += " Bạn có thể chỉ rõ mục hoặc trang cần đối chiếu."
    else:
        scope = "slide" if re.search(r"\bslides?\b", question, re.I) else "tài liệu"
        answer = f"Trong phần {scope} đã tra cứu, mình chưa tìm thấy thông tin về {topic}."
        if info.suggestion == "provide_source":
            answer += " Bạn có thể bổ sung tài liệu có thông tin này để mình kiểm tra."
    return answer, {"reason": info.reason, "responseMode": "specific", "fallbackUsed": False,
                    "missingInformation": topic}
