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


def attach_table_context(selected, chunks, space_id):
    """Use adjacent indexed facts only on pages with a single unambiguous data table."""
    pages = {(t["documentId"], t["pageNumber"]): [] for t in selected
             if t.get("chunkType") == "TABLE" and t.get("pageNumber")}
    if not pages:
        return selected
    for chunk in chunks:
        key = chunk.documentId, chunk.pageNumber
        if key in pages and chunk.spaceId == space_id and chunk.chunkType in {"TEXT", "TABLE"}:
            pages[key].append(chunk)
    result = []
    for item in selected:
        page = pages.get((item["documentId"], item.get("pageNumber")), [])
        if item.get("chunkType") == "TABLE" and page:
            context = _page_context(item, page)
            if context:
                item = dict(item, tableContext=context, content=context["prefix"] + item["content"])
        result.append(item)
    return result


def _page_context(item, page):
    tables = [c for c in page if c.chunkType == "TABLE" and parse_table(c.content)]
    if len(tables) != 1:
        return None
    table = tables[0]
    if table.chunkId != item["chunkId"] or table.content != item["content"]:
        return None
    # Scroll order is arbitrary. Only trust sequence numbers produced by the chunker.
    ordered = {}
    for c in page:
        match = re.fullmatch(rf"doc_{c.documentId}_p{c.pageNumber}_(?:chk|tbl)_(\d+)", c.chunkId)
        if not match or int(match[1]) in ordered:
            return None
        ordered[int(match[1])] = c
    index = int(table.chunkId.rsplit("_", 1)[1])
    facts = {}
    origins = []
    codes, units = set(), set()
    for number, chunk in ordered.items():
        for cell in re.split(r"\r?\n|\||<br\s*/?>", chunk.content, flags=re.I):
            line = cell.strip()
            if re.match(r"mã (?:hàng|sản phẩm)\s*:", line, re.I):
                codes.add(line)
                if number == index - 1 and re.fullmatch(r"mã (?:hàng|sản phẩm)\s*:\s*[\w.-]{1,48}", line, re.I):
                    facts["code"] = line
                    origins.append(chunk.chunkId)
            if re.match(r"đơn vị(?: đo)?\s*:", line, re.I):
                units.add(line)
                unit = re.fullmatch(r"đơn vị(?: đo)?\s*:\s*([a-zA-Zµ²³%]{1,8})", line, re.I)
                if unit and abs(number - index) == 1 and chunk.sectionPath == table.sectionPath:
                    facts.update(unit=unit[1], unitLine=line)
                    origins.append(chunk.chunkId)
    if not facts or len(codes) > 1 or len(units) > 1:
        return None
    prefix = "".join(facts[k] + "\n" for k in ("code", "unitLine") if k in facts)
    return {"prefix": prefix, "unit": facts.get("unit"), "chunkIds": sorted(set(origins))}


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
