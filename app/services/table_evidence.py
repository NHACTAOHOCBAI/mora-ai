"""Parse source Markdown tables without changing citation text."""

import re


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
