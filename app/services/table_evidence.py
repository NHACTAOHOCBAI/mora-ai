"""Rank Markdown table evidence without modifying the source used for citations."""

from dataclasses import dataclass
import re
import unicodedata


@dataclass(frozen=True)
class TableMatch:
    passage: str
    priority: tuple[int, int, int]
    identity: tuple


def _tokens(text):
    return re.findall(r"\w+(?:[./-]\w+)*", unicodedata.normalize("NFC", text).casefold())


def _pairs(words):
    return set(zip(words, words[1:]))


# Common labels alone are weak evidence for a particular row.
_GENERIC = {tuple(label.split()) for label in (
    "định mức", "sản phẩm", "số lượng", "đơn vị", "vật tư", "thông tin",
    "màu trắng", "bảng biểu", "thông số", "tên hàng", "kích thước",
)}
_CODE = re.compile(r"(?=.*\d)(?=.*[^\W\d_]|.*/)\w+(?:[./-]\w+)*")


def parse_table(text):
    """Return the original lines so reranking and citations retain exact text."""
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    if len(lines) < 3 or not all(line.startswith("|") and line.endswith("|") for line in lines):
        return None
    separators = lines[1][1:-1].split("|")
    if (len(separators) < 2 or any(not re.fullmatch(r":?-+:?", cell.strip()) for cell in separators)
            or any(line.count("|") != len(separators) + 1 for line in lines)):
        return None
    return lines


def match_table(query, item):
    if item.get("chunkType") != "TABLE":
        return None
    lines = parse_table(item.get("content"))
    if not lines:
        return None

    tokens = _tokens(query)
    pairs = _pairs(tokens)
    codes = {word for word in tokens if _CODE.fullmatch(word)}
    words = set(tokens)
    matches = []
    for line in lines[2:]:
        # Never construct a phrase across two unrelated columns.
        cells = [_tokens(cell) for cell in line.split("|") if cell.strip()]
        row_words = {word for cell in cells for word in cell}
        phrases = {pair for cell in cells for pair in _pairs(cell) if all(w.isalpha() for w in pair)}
        strength = len((pairs & phrases) - _GENERIC) + len(codes & row_words)
        if strength:
            matches.append((strength, len(words & row_words), line))
    if not matches:
        return None
    matches.sort(key=lambda match: match[:2], reverse=True)
    title = item.get("sectionPath") or ""
    if not title and (item.get("enrichedContent") or "").startswith("["):
        title = item["enrichedContent"].splitlines()[0]
    title_hits = len(pairs & _pairs(_tokens(title)))
    header_hits = len(words.intersection(_tokens(lines[0])))
    passage = "\n".join([title, *lines[:2], *(row[2] for row in matches[:3])]).strip()
    return TableMatch(passage, (title_hits, matches[0][0], header_hits),
                      (item.get("documentId"), item.get("pageNumber"), title, lines[0]))


def select_evidence(query, ranked, matches, limit):
    """Reserve bounded slots for distinct tables, preserving all other rank order."""
    selected = ranked[:limit]
    protected = set()
    identities = set()
    normalized = " ".join(_tokens(query))
    count = 2 if re.search(r"\b(đối chiếu|so sánh|compare|contrast)\b", normalized) else 1
    candidates = [item for item in ranked if item["chunkId"] in matches]
    candidates.sort(key=lambda item: matches[item["chunkId"]].priority, reverse=True)
    for item in candidates:
        match = matches[item["chunkId"]]
        if match.identity in identities:
            continue
        if len(protected) >= min(count, limit):
            break
        identities.add(match.identity)
        protected.add(item["chunkId"])
        if item not in selected:
            index = next(i for i in reversed(range(len(selected)))
                         if selected[i]["chunkId"] not in protected)
            selected[index] = item
    return selected, protected
