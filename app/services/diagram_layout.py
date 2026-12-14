"""Extract repeated events with distinct, spatially aligned next lines from native PDF text."""

from collections import defaultdict
from contextlib import closing
import re
import unicodedata


def normalized(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def paired_events(lines, width, height):
    """Lines use (text, center x, baseline y, glyph height), PDF origin at bottom left."""
    groups = defaultdict(list)
    for line in lines:
        if len(line[0].split()) >= 2:
            groups[normalized(line[0])].append(line)
    result = []
    for pair in groups.values():
        if len(pair) != 2:
            continue
        a, b = pair
        dx, dy = abs(a[1] - b[1]) / width, abs(a[2] - b[2]) / height
        if dx >= .2 and dy <= .1:
            positions = ("trái", "phải")
            ordered = sorted(pair, key=lambda line: line[1])
        elif dy >= .25 and dx <= .08:
            positions = ("trên", "dưới")
            ordered = sorted(pair, key=lambda line: -line[2])
        else:
            continue
        branches = []
        for side, (event, x, y, size) in zip(positions, ordered):
            below = sorted((y - cy, text) for text, cx, cy, _ in lines
                           if abs(cx - x) <= 2 * size and .65 * size < y - cy < 3.5 * size)
            if not below or (len(below) > 1 and below[1][0] - below[0][0] < .5 * size):
                break
            branches.append((side, event, below[0][1]))
        if len(branches) == 2 and normalized(branches[0][2]) != normalized(branches[1][2]):
            result.extend(branches)
    return result


def page_layout(page):
    """Skip rotated, scanned, unusually dense or unaligned pages instead of guessing."""
    if page.get_rotation():
        return []
    with closing(page.get_textpage()) as text:
        count = text.count_chars()
        if not 0 < count <= 8000:
            return []
        raw = text.get_text_range(0, count)
        if len(raw) != count:
            return []
        lines = []
        for m in re.finditer(r"[^\r\n]+", raw):
            value = m[0].strip()
            if not 2 <= len(value) <= 120:
                continue
            start = m.start() + len(m[0]) - len(m[0].lstrip())
            left, bottom, _, top = text.get_charbox(start)
            _, end_y, right, _ = text.get_charbox(start + len(value) - 1)
            if right > left and top > bottom and abs(end_y - bottom) < (top - bottom) * .6:
                lines.append((value, (left + right) / 2, bottom, top - bottom))
        return paired_events(lines, *page.get_size())


def layout_notes(branches):
    return "\n".join(f"[Vị trí PDF: {side}] {event} → {response}" for side, event, response in branches)


def matched_position(notes, content, events):
    lines = [normalized(line.strip().lstrip("-•* ")) for line in content.splitlines() if line.strip()]
    pairs = set(zip(lines, lines[1:]))
    matches = set()
    for side, event, response in re.findall(
            r"^\[Vị trí PDF: (trái|phải|trên|dưới)\] (.+?) → (.+)$", notes, re.M):
        if (normalized(event), normalized(response)) in pairs and all(
                re.search(r"(?<!\w)" + re.escape(label) + r"(?!\w)", normalized(event)) for label in events):
            matches.add(side)
    return matches.pop() if len(matches) == 1 else None
