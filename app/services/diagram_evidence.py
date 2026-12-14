"""Recover event sequences from the same indexed page as an explicitly named figure."""

import re
from app.services.diagram_layout import matched_position

FIGURE = re.compile(r"\b(?:hình|sơ đồ|biểu đồ|diagram|figure)\b", re.I)


def _labels(text):
    return set(re.findall(r"\b[^\W\d_]+[-_]?\d+(?:\.\d+)*\b", text.casefold()))


def diagram_sources(question, sources, chunks, space_id, budget):
    """Keep independently citable text fragments. Index order does not imply left/right."""
    if not FIGURE.search(question):
        return sources
    labels = _labels(question)
    if not labels:
        return sources
    anchors = {(s["documentId"], s["pageNumber"], s["chunkId"]): s["text"]
               for s in sources if s.get("chunkType") in ("DIAGRAM", "TEXT") and s.get("chunkId")}
    if not anchors:
        return sources
    # A text-only top-k can omit the diagram description from the very same page.
    verified = {(c.documentId, c.pageNumber) for c in chunks if c.spaceId == space_id
                and anchors.get((c.documentId, c.pageNumber, c.chunkId)) == c.content}
    pages = []
    for chunk in chunks:
        key = (chunk.documentId, chunk.pageNumber, chunk.chunkId)
        if chunk.spaceId == space_id and chunk.chunkType == "DIAGRAM" and key[:2] in verified:
            title = chunk.sectionPath.split(" > ")[0]
            matched = labels & _labels(title)
            if matched:
                pages.append((*key[:2], title, labels - matched, getattr(chunk, "diagramLayout", "") or chunk.content))
    if len(pages) != 1:
        return sources
    doc, page, title, events, notes = pages[0]
    if not events:
        return sources
    candidates = {}
    roles = set(re.findall(r"\bbên (?:gửi|nhận)\b", question.casefold()))
    for chunk in chunks:
        if (chunk.spaceId == space_id and chunk.documentId == doc and chunk.pageNumber == page
                and chunk.chunkType == "TEXT" and chunk.sectionPath.split(" > ")[0] == title
                and (len(roles) != 1 or chunk.sectionPath.split(" > ")[-1].casefold() in roles)
                and events <= _labels(chunk.content) and len(chunk.content) <= 1600):
            candidates[chunk.chunkId] = chunk
    if not candidates or len(candidates) > 6:
        return sources
    requested = set(re.findall(r"\b(?:bên|phía|hình|nhánh|sơ đồ) (trái|phải|trên|dưới)\b", question.casefold()))
    positions = {cid: matched_position(notes, c.content, events) for cid, c in candidates.items()}
    target = next(iter(requested)) if len(requested) == 1 else None
    sides = {"trái", "phải"} if target in ("trái", "phải") else {"trên", "dưới"}
    located = target and all(list(positions.values()).count(side) == 1 for side in sides)
    result = []
    for source in sources:
        if source["documentId"] == doc and source["pageNumber"] == page and source.get("chunkId") in candidates:
            chunk = candidates.pop(source["chunkId"])
            if source["text"] != chunk.content:
                return sources
            source = dict(source, diagramEvidence=True)
        result.append(source)
    for cid, chunk in sorted(candidates.items()):
        result.append(dict(documentId=doc, pageNumber=page, documentName=chunk.documentName,
                           chunkId=cid, chunkType="TEXT", text=chunk.content, diagramEvidence=True))
    if located:
        for source in result:
            if source.get("diagramEvidence"):
                position = positions.get(source["chunkId"])
                source["diagramEvidence"] = position == target
                if position:
                    source["diagramPosition"] = position
    cost = sum(len(s["text"]) + len(s.get("evidenceTask") or "") + 128 for s in result)
    return result if cost <= budget else sources


def direct_ids(sources):
    return [f"S{i}" for i, s in enumerate(sources, 1) if s.get("diagramEvidence")]
