"""Conservative checks for direct numeric lookups in cited Markdown tables."""

from decimal import Decimal
import json
import re
import unicodedata

from app.services.table_evidence import parse_table


def _norm(value):
    return " ".join(unicodedata.normalize("NFC", value).casefold().split())


def _cells(line):
    return [cell.strip() for cell in line[1:-1].split("|")]


def _grouped_rows(lines):
    group = None
    for line in lines:
        cells = _cells(line)
        if cells[0]:
            group = None
            # A numbered row whose remaining cells repeat one label is a
            # merged heading in the PDF. Blank-number rows belong to it.
            if len(cells) >= 4 and cells[0].isdigit() and cells[1] and len(set(cells[1:])) == 1:
                group = cells[1]
                continue
        yield cells, group if cells[1] else None


def _table_text(source):
    context = source.get("tableContext", {})
    return source["text"].removeprefix(context.get("prefix", "")).removesuffix(context.get("groupSummary", ""))


def include_table_group_context(question, sources, budget):
    """Expose unambiguous merged-row structure to generation and QC."""
    remaining = budget - sum(len(s["text"]) + len(s.get("evidenceTask") or "") + 128 for s in sources)
    result = []
    for source in sources:
        context = source.get("tableContext", {})
        result.append(source)
        if source.get("chunkType") != "TABLE" or context.get("groupSummary") or remaining <= 0:
            continue
        lines = parse_table(_table_text(source))
        if not lines:
            continue
        headers = _cells(lines[0])
        if not all(headers) or len(set(map(_norm, headers))) != len(headers):
            continue
        query = _norm(question + " " + (source.get("evidenceTask") or ""))
        terms = set(re.findall(r"\w+", query))
        grouped_rows = [(cells, group) for cells, group in _grouped_rows(lines[2:]) if group]
        if not grouped_rows:
            continue
        # Keep all children of a relevant group, including short labels that
        # cannot reliably identify a row without the parent heading.
        groups = {group for _, group in grouped_rows}
        relevant = {
            group for group in groups
            if _mentions(query, group) or len(terms.intersection(re.findall(r"\w+", _norm(group)))) >= 2
        }
        relevant.update(row["groupLabel"] for row in _related_rows(_table_text(source), query)
                        if row.get("groupLabel"))
        summaries = []
        for cells, group in grouped_rows:
            if group in relevant:
                values = "; ".join(f"{key}: {value}" for key, value in zip(headers[2:], cells[2:]) if value)
                if values:
                    summaries.append(f"- Nhóm {group}, {headers[1]} {cells[1]}: {values}")
        if summaries:
            summary = "\n\nÁnh xạ hàng nhóm từ bảng trên (không dùng để trích nguyên văn):\n" + "\n".join(summaries)
            if len(summary) <= remaining:
                result[-1] = {**source, "text": source["text"] + summary,
                              "tableContext": {**context, "groupSummary": summary}}
                remaining -= len(summary)
    return result


def _mentions(text, name):
    return bool(re.search(r"(?<!\w)" + re.escape(_norm(name)) + r"(?!\w)", text))


def _matching_rows(query, rows):
    # A name contained only inside a longer explicit name does not identify a second row.
    explicit = [row for row in rows if _mentions(query, row["rowLabel"])]
    if not explicit:
        words = set(re.findall(r"\w+", query))
        return [row for row in rows if set(re.findall(r"\w+", _norm(row["rowLabel"]))) <= words]
    matched = []
    for row in explicit:
        label = _norm(row["rowLabel"])
        remaining = query
        for other in explicit:
            longer = _norm(other["rowLabel"])
            if len(longer) > len(label) and _mentions(longer, label):
                remaining = re.sub(r"(?<!\w)" + re.escape(longer) + r"(?!\w)", " ", remaining)
        if _mentions(remaining, label):
            matched.append(row)
    return matched


def _related_rows(text, query):
    lines = parse_table(text)
    if not lines:
        return []
    headers = _cells(lines[0])
    if not all(headers) or len(set(map(_norm, headers))) != len(headers):
        return []
    words = set(re.findall(r"\w+", query))
    rows = []
    for cells, group_label in _grouped_rows(lines[2:]):
        # Score labels, not numbers that might happen to occur in the question.
        labels = [cell for cell in cells if any(c.isalpha() for c in cell)]
        if not labels:
            continue

        def relevance(label):
            tokens = re.findall(r"\w+", _norm(label))
            return (int(_mentions(query, label)), len(words.intersection(tokens)), len(tokens))

        label = cells[1] if group_label and cells[1] else max(labels, key=relevance)
        exact, overlap, _ = relevance(label)
        if group_label and overlap:
            exact = _mentions(query, label.lstrip("#").strip())
        if overlap < 2 and not (exact and len(label) > 1):
            continue
        data = {"rowLabel": label, "values": dict(zip(headers, cells))}
        if group_label and cells[1]:
            data["groupLabel"] = group_label
        rows.append(((exact, overlap), data))
    rows.sort(key=lambda pair: pair[0], reverse=True)
    return [row for _, row in rows]


def prioritize_named_rows(question, sources):
    """Order an unordered search result before assigning citation IDs."""
    query = _norm(question)

    def explicit_row(source):
        if source.get("chunkType") != "TABLE":
            return False
        return any(
            len(re.findall(r"\w+", row["rowLabel"])) >= 2 and _mentions(query, row["rowLabel"])
            for row in _related_rows(_table_text(source), query)
        )

    return sorted(sources, key=explicit_row, reverse=True)


def prepare_tables(question, sources, budget):
    """Auxiliary data only. Never add the derived text to the citation sources."""
    remaining = budget - sum(len(s["text"]) + len(s.get("evidenceTask") or "") + 128 for s in sources)
    tables = {}
    for i, src in enumerate(sources, 1):
        if src.get("chunkType") != "TABLE":
            continue
        query = _norm(question + " " + (src.get("evidenceTask") or ""))
        context = src.get("tableContext", {})
        text = _table_text(src)
        rows = _related_rows(text, query)
        if not rows:
            continue
        sid = f"S{i}"
        # A fourth matching label can make the answer ambiguous even if omitted from the prompt.
        covered = _matching_rows(query, rows)
        data = {"sourceId": sid, "rows": rows[:3], "uniqueLabel": len(covered) == 1}
        if context.get("unit"):
            data["unit"] = _norm(context["unit"])
        cost = len(json.dumps(data, ensure_ascii=False)) + 32
        if cost <= remaining:
            tables[sid] = data
            remaining -= cost
    return tables


_TOL = {"dung sai", "tolerance"}
_UNIT = {"đơn vị", "đvt", "unit"}
_DERIVED = re.compile(
    r"\b(tính|tổng|cộng|nhân|chênh lệch|quy đổi|đổi sang|so sánh|đối chiếu|trung bình|"
    r"compare|calculate|convert|total|average|difference|"
    r"đếm (?:số )?(?:dòng|hàng)|(?:bao nhiêu|mấy) (?:dòng|hàng))\b|[×÷=]"
)
_NUMBER = r"[+-]?\d+(?:[.,]\d+)?"
_UNITS = (r"km[²³]|cm[²³]|mm[²³]|m[²³]|mm|cm|km|kg|mg|ml|m|g|l|"
          r"µs|ms|s|min|h|khz|mhz|hz|kwh|kw|w|kpa|pa|°c|°f|cái|%")
_CLAIM = re.compile(
    rf"(?<![\w/.,])(?P<tol>±\s*)?(?P<number>{_NUMBER})(?![.,/]\d)\s*(?P<unit>{_UNITS})?(?!\w)"
)


def _decimal(value):
    # A single separator followed by three digits may be a thousands separator.
    if re.fullmatch(r"[+-]?[1-9]\d{0,2}[.,]\d{3}", value):
        return None
    return Decimal(value.replace(",", "."))


def _target(query, table):
    rows = _matching_rows(query, table["rows"])
    if len(rows) != 1 or not table["uniqueLabel"]:
        return None
    row = rows[0]
    columns = [h for h in row["values"] if _norm(h) not in _TOL | _UNIT and _mentions(query, h)]
    if len(columns) != 1:
        return None
    return row, columns[0]


def validate_lookup(question, answer, sources, tables, citations):
    """Return (outcome, reason, details). Unknown cases go to the model evaluator."""
    ids = {c["sourceId"] for c in citations}
    if len(ids) != 1 or not ids.issubset(tables):
        return "skipped", "not_single_table", {}
    sid = next(iter(ids))
    source = sources[int(sid[1:]) - 1]
    query = _norm(question + " " + (source.get("evidenceTask") or ""))
    text = _norm(answer.replace("*", "").replace("`", ""))
    if (_DERIVED.search(query) or _DERIVED.search(text)
            or re.search(r"\d\s*[x+*/-]\s*\d", text)
            or re.search(r"\d+\s*(?:sản phẩm|chiếc|pieces|units)\b", query)):
        return "skipped", "derived_or_comparison", {}
    if any(other != sid and _target(query, table) for other, table in tables.items()):
        return "skipped", "ambiguous_table", {}
    target = _target(query, tables[sid])
    if not target:
        return "skipped", "ambiguous_target", {}
    row, column = target
    values = row["values"]
    expected = re.fullmatch(rf"({_NUMBER})\s*({_UNITS})?", _norm(values[column]))
    if not expected or _decimal(expected[1]) is None:
        return "skipped", "ambiguous_cell", {}
    primary, tolerances = [], []
    for claim in _CLAIM.finditer(text):
        tolerance = claim["tol"] or re.search(r"(?:dung sai|tolerance)\s*(?:là|:)?\s*$", text[:claim.start()])
        (tolerances if tolerance else primary).append(claim)
    if len(primary) != 1 or len(tolerances) > 1 or _decimal(primary[0]["number"]) is None:
        return "skipped", "ambiguous_answer", {}
    actual = primary[0]
    detail = {"sourceId": sid, "row": row["rowLabel"], "column": column,
              "expectedValue": values[column], "actualValue": actual["number"]}
    row_unit = next((_norm(v) for h, v in values.items() if _norm(h) in _UNIT), None)
    unit = expected[2] or row_unit or tables[sid].get("unit")
    tolerance = next((v for h, v in values.items() if _norm(h) in _TOL), None)
    claims = [actual]
    if tolerance and re.fullmatch(_NUMBER, tolerance.removeprefix("±").strip()):
        claims.extend(tolerances)
    for claim in claims:
        if not unit or not claim["unit"] or unit == claim["unit"]:
            continue
        if _mentions(_norm(question), claim["unit"]):
            return "skipped", "possible_unit_conversion", {}
        if not re.fullmatch(_UNITS, unit):
            return "skipped", "ambiguous_unit", {}
        return "rejected", "table_unit_mismatch", dict(detail, expectedUnit=unit, actualUnit=claim["unit"])
    # A unit such as "m" may also be the name of a size column.
    label_text = text[:actual.start()] + " " + text[actual.end():]
    named = [h for h in values if _norm(h) not in _TOL | _UNIT and _mentions(label_text, h)]
    if len(named) > 1:
        return "skipped", "multiple_columns", {}
    if named and named[0] != column and re.fullmatch(_NUMBER, values[named[0]]):
        return "rejected", "table_column_mismatch", dict(detail, actualColumn=named[0])
    if _decimal(expected[1]) != _decimal(actual["number"]):
        return "rejected", "table_value_mismatch", detail
    if tolerance and tolerances:
        raw = tolerance.removeprefix("±").strip()
        number = tolerances[0]["number"]
        if re.fullmatch(_NUMBER, raw) and None not in (_decimal(raw), _decimal(number)):
            if _decimal(raw) != _decimal(number):
                return "rejected", "table_tolerance_mismatch", dict(
                    detail, expectedTolerance=tolerance, actualTolerance=number)
    return "accepted", "verified_value", detail
