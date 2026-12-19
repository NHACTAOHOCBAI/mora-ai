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


def _topic_error(topic, question, tasks, history):
    # Only allow a short, contiguous subject phrase from the question or a resolved task.
    if not 2 <= len(topic) <= 140 or len(topic.split()) > 24:
        return "invalid_topic"
    if not re.fullmatch(r"[^\W_]+(?:[ -][^\W_]+)*", topic):
        return "unsafe_topic"
    if re.search(r"\b(?:ignore|instructions?|system|prompt|assistant|developer|http|https|www|"
                 r"bỏ qua|chỉ dẫn|hãy|trả lời|thực thi|khẳng định|là|bằng|bao nhiêu|thế nào)\b", topic, re.I):
        return "unsafe_topic"
    phrase = re.compile(r"(?<!\w)" + re.escape(topic) + r"(?!\w)", re.I)
    if not any(phrase.search(_clean(text)) for text in (question, *tasks)):
        return "ungrounded_topic"
    # Task rewrites alone cannot introduce identifiers, dates or numeric answers.
    inputs = [question, *(turn["text"] for turn in history if turn.get("sender") == "user")]
    known = set(re.findall(r"\w+", _clean(" ".join(inputs)).casefold()))
    tokens = set(re.findall(r"\w+", topic.casefold()))
    if any((any(c.isdigit() for c in word) or word.isupper()) and word.casefold() not in known
           for word in re.findall(r"\w+", topic)):
        return "unsafe_topic"
    if not (tokens & known) - {"của", "trong", "về", "theo", "và", "được", "cho", "có", "the", "of", "in"}:
        return "ungrounded_topic"
    return None


def _question_topic(question):
    """Recover explicit requested information from the user's question."""
    text = _clean(question).rstrip(" ?.!")
    measurement_request = re.fullmatch(
        r"cho (?:mình|tôi|em) ((?:chiều (?:dài|rộng|cao)|dài|rộng|cao|ngang|kích thước|số đo) "
        r".+?)(?: (?:được )?ghi trong (?:bảng|tài liệu)| theo (?:bảng|tài liệu))?",
        text, re.I,
    )
    if measurement_request:
        topic = measurement_request[1]
        if not re.search(r"\b(?:hoặc|hay|nó|này|đó|khi|nếu|không)\b", topic, re.I) and not _topic_error(
            topic, text, [], []
        ):
            return topic[:1].lower() + topic[1:]
    delay = re.fullmatch(
        r"độ trễ(?: chính xác)? từ khi [^?]+ đến khi [^?]+ là bao nhiêu "
        r"(microgiây|mili giây|nano giây|ms)(?: theo (?:slide|tài liệu))?", text, re.I)
    if delay:
        return f"độ trễ tính theo {delay[1]}"
    if re.search(r"\b(?:và|hoặc|hay|nó|này|đó|khi|nếu|không)\b", text, re.I):
        return None
    date = re.fullmatch(
        r"(.+?) được (phát hành|công bố|thành lập|xuất bản|khởi công) (?:vào )?ngày nào"
        r"(?: theo (?:slide|tài liệu))?", text, re.I)
    if date:
        subject, action = date.groups()
        if any(_topic_error(part, text, [], []) for part in (subject, action)):
            return None
        topic = f"ngày {action} của {subject}"
    else:
        measurement = re.fullmatch(
            r"((?:độ trễ|(?:thời lượng|thời gian) (?:chờ|timeout)|(?:dài|chiều dài|ngang) [^?]+?)"
            r"(?: [^?]+?)?) (?:là )?bao nhiêu(?: (microgiây|mili giây|nano giây|ms|cm))?"
            r"(?: (?:theo|trong) (?:slide|tài liệu|bảng))?", text, re.I)
        phrase = re.sub(r" là$", "", measurement[1], flags=re.I) if measurement else ""
        if measurement and not _topic_error(phrase, text, [], []):
            return phrase[:1].lower() + phrase[1:] + (
                f" tính theo {measurement[2]}" if measurement[2] else "")
        timer = re.search(r"\bbộ định thời ([\w.]+) hết hạn sau bao nhiêu (microgiây|mili giây|nano giây|ms)\b",
                          text, re.I)
        if timer and re.fullmatch(r"[\w]+(?:\.[\w]+)*", timer[1]):
            return f"thời lượng bộ định thời {timer[1]} tính theo {timer[2]}"
        attribute = re.search(
            r"\b((?:giá trị |thời gian )?timeout|(?:số|mã) sê-ri|tỷ giá|số bit|số đo|"
            r"ngang eo|độ trễ|dài áo yếm trước|(?:cơ chế )?ACK tích lũy)\b", text, re.I)
        if attribute and not _topic_error(attribute[1], text, [], []):
            return attribute[1].casefold().replace("ack ", "ACK ")
        price = re.fullmatch(r"(giá (?:bán lẻ |bán |niêm yết )?.+?) (?:được ghi )?(?:là )?"
                             r"bao nhiêu(?: (?:VNĐ|đồng)(?: mỗi sản phẩm)?)?", text, re.I)
        if not price or _topic_error(price[1], text, [], []):
            return None
        topic = price[1]
    if len(topic) <= 140 and len(topic.split()) <= 24:
        return topic


def refusal_response(details, question, sources, history):
    """Return a safe response and local trace metadata. Never render the model's answer."""
    diagnostic = None
    try:
        info = InsufficientEvidence.model_validate(details)
    except ValidationError:
        diagnostic = "missing_details" if details is None else "invalid_details"
        info = InsufficientEvidence(reason="unknown", missingInformation="")
    topic = _clean(info.missingInformation).strip(" .,?!")
    topic = re.sub(r"^thông tin về ", "", topic, flags=re.I)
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
    diagnostic = diagnostic or ("unknown_reason" if info.reason == "unknown"
                                else _topic_error(topic, question, tasks, history))
    metadata = {}
    if diagnostic:
        metadata["topicError"] = diagnostic
        topic = _question_topic(question)
        if not topic:
            return FALLBACK, dict(metadata, reason="unknown", responseMode="fallback", fallbackUsed=True)
        metadata["topicSource"] = "question"
        reason = "missing_information" if info.reason == "unknown" else info.reason
        info = InsufficientEvidence(reason=reason, missingInformation=topic)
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
    return answer, {**metadata, "reason": info.reason, "responseMode": "specific", "fallbackUsed": False,
                    "missingInformation": topic}
