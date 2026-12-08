"""Plan PDF contents navigation from reviewed titles and measured word boxes."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
from math import ceil
from statistics import median
import re
import unicodedata

import pymupdf as pdf


CONTENTS = re.compile(r"(?:[ivxlcdm0-9]+)?(?:目录|contents|tableofcontents)(?:[ivxlcdm0-9]+)?$", re.I)
REFERENCE = re.compile(r"(?P<lead>[\s.…·⋯•_–—-]+)(?P<label>\d{1,5}|[IVXLCDMivxlcdm]{1,8})\s*$")
NUMBERING = re.compile(
    r"^\s*[＊*]?\s*(?:"
    r"(?P<chapter>第\s*[零〇一二三四五六七八九十百\d]+\s*[篇部章节卷])|"
    r"(?P<western>(?:part|chapter|section|appendix)\s+(?:\d{1,4}|[ivxlcdm]+|[a-z]))\b|"
    r"(?P<decimal>\d{1,3}(?:\s*[.·．、]\s*\d{1,3}){1,4})(?![.·．、\d])"
    r")\s*[.、:：]?\s*", re.I,
)
BODY_PUNCT = re.compile(r"[。；！？!?;。]")


@dataclass
class Entry:
    page: int
    title: str
    label: str | None
    key: str
    prefix: str
    short_key: str
    level: int
    part: bool
    explicit_separator: bool


@dataclass
class OpticalLine:
    words: list
    center: float
    height: float


def normalized(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def plain(line):
    return re.sub(r"^\s*(?:#{1,6}\s+|[-+]\s+)", "", line).strip().replace("**", "")


def without_number(title):
    title = title.replace(r"\*", "*").lstrip("* ").strip()
    match = NUMBERING.match(title)
    if not match:
        return title, "", title, 1, False
    prefix = match.group().strip()
    if match["decimal"]:
        level = len(re.split(r"[.·．、]", match["decimal"]))
    else:
        level = 1
    part = bool(re.match(r"^part\b|^第.*[篇部卷]$", prefix, re.I))
    return title, prefix, title[match.end():].strip(), level, part


def make_entry(page, title, label=None, separated=False):
    title, prefix, short, level, part = without_number(title)
    key, short_key = normalized(title), normalized(short)
    if len(key) < 2 or not any(c.isalpha() for c in key):
        return None
    return Entry(page, title, label, key, normalized(prefix), short_key, level, part, separated)


def parse_entries(page, text):
    lines = [plain(line) for line in text.splitlines() if line.strip()]
    header = any(CONTENTS.fullmatch(normalized(line)) for line in lines[:5])
    result, incomplete = [], None
    for line in lines:
        if not line or CONTENTS.fullmatch(normalized(line)):
            continue
        line = unicodedata.normalize("NFKC", line).strip()
        hit = REFERENCE.search(line)
        if hit:
            title = line[:hit.start()].strip()
            lead = hit["lead"]
            section = NUMBERING.match(title.lstrip("* "))
            has_leader = "\t" in lead or len(lead) >= 2 or any(not ch.isspace() for ch in lead)
            if title and (has_leader or section or not BODY_PUNCT.search(title)):
                if incomplete and not section:
                    title = f"{incomplete} {title}"
                item = make_entry(page, title, hit["label"].lower(), has_leader)
                if item and len(item.title) <= 160 and not BODY_PUNCT.search(item.title):
                    result.append(item)
                incomplete = None
                continue
        if NUMBERING.match(line.lstrip("* ")) and not BODY_PUNCT.search(line) and len(line) <= 100:
            item = make_entry(page, line)
            if item and item.part:
                result.append(item)
                incomplete = None
            else:
                incomplete = line
        else:
            incomplete = None
    return header, result


def page_text(doc, entries, page):
    data = entries.get(page) or {}
    text = data.get("text") or data.get("markdown")
    if isinstance(text, str) and text.strip():
        return text
    native = doc[page - 1].get_text()
    if native.strip():
        return native
    return "\n".join(line["text"] for line in data.get("evidence", ()))


def contents_entries(doc, entries, outline, texts):
    anchors = {n for _, title, n in outline if CONTENTS.fullmatch(normalized(title))}
    active = False
    result = []
    pages = []
    for n, text in enumerate(texts, 1):
        header, parsed = parse_entries(n, text)
        refs = [item for item in parsed if item.label]
        data = entries.get(n) or {}
        # Separate plotted text objects often put a title and its folio on
        # independent extraction lines. Recover their shared optical row.
        layout_only = data.get("evidence") and not (data.get("text") or data.get("markdown"))
        if layout_only or len(refs) < 2 and (header or n in anchors or active):
            candidate = geometric_contents(doc[n - 1], data)
            optical_header, optical_entries = parse_entries(n, candidate)
            optical_refs = [item for item in optical_entries if item.label]
            header = header or optical_header
            if len(optical_refs) > len(refs):
                parsed, refs = optical_entries, optical_refs
        numbered = sum(bool(item.prefix) for item in refs)
        separated = sum(item.explicit_separator for item in refs)
        confirmed = len(refs) >= 2 and (numbered >= 2 or separated >= 2 or header or n in anchors)
        numeric = [int(item.label) for item in refs if item.label.isdecimal()]
        sorted_refs = sum(a <= b for a, b in zip(numeric, numeric[1:]))
        continued = (len(refs) >= 3 and sum(bool(item.prefix or item.explicit_separator) for item in refs) >= 2
                     and sorted_refs >= max(0, len(numeric) - 1) * .67)
        active = ((header or n in anchors) and confirmed) or (active and continued)
        if active:
            pages.append(n)
            result.extend(parsed)
    return pages, result


def body_headings(texts, excluded):
    exact = defaultdict(set)
    for n, text in enumerate(texts, 1):
        if n in excluded:
            continue
        values = [(plain(line), bool(re.match(r"^\s*#{1,6}\s+", line)))
                  for line in text.splitlines() if line.strip()]
        for i, (line, is_marked) in enumerate(values):
            if not line or len(line) > 138 or BODY_PUNCT.search(line):
                continue
            if i >= 10 and not (is_marked or NUMBERING.match(line.lstrip("* "))):
                continue
            exact[normalized(line)].add(n)
            if i + 1 < len(values):
                next_line = values[i + 1][0]
                if len(line + next_line) < 135 and not BODY_PUNCT.search(next_line):
                    exact[normalized(line + next_line)].add(n)
    return exact


def page_label_targets(doc, excluded):
    labels = defaultdict(set)
    if doc.get_page_labels():
        for page in doc:
            number = page.number + 1
            label = page.get_label().strip().casefold()
            if label and number not in excluded:
                labels[label].add(number)
    return labels


def target_index(doc, texts, contents, excluded, outline):
    bookmarks = defaultdict(set)
    for _, title, n in outline:
        if 1 <= n <= len(doc) and n not in excluded:
            bookmarks[normalized(title)].add(n)
    headings = body_headings(texts, excluded)
    labels = page_label_targets(doc, excluded)
    votes = Counter()
    per_offset_label = defaultdict(set)
    for item in contents:
        if not item.label or not item.label.isdecimal():
            continue
        matches = bookmarks.get(item.key) or headings.get(item.key, set())
        if len(matches) == 1:
            n = next(iter(matches))
            offset = n - int(item.label)
            votes[offset] += 1
            per_offset_label[offset].add(item.label)
    offset = None
    if votes:
        best, count = votes.most_common(1)[0]
        if len(per_offset_label[best]) >= 2 and count >= sum(votes.values()) * .67:
            offset = best
    matching_label_headings = sum(
        len(bookmarks.get(item.key) or headings.get(item.key, set())) == 1
        and bool((bookmarks.get(item.key) or headings.get(item.key, set())) & labels.get(item.label, set()))
        for item in contents if item.label
    )
    return bookmarks, headings, labels, offset, matching_label_headings >= 2


def resolve_target(item, index, page_count, excluded):
    bookmarks, headings, labels, offset, labels_trusted = index
    anchors = bookmarks.get(item.key) or headings.get(item.key, set())
    predictions = set()
    if item.label:
        if offset is not None and item.label.isdecimal():
            number = int(item.label) + offset
            if 1 <= number <= page_count and number not in excluded:
                predictions.add(number)
        elif labels_trusted:
            predictions.update(labels.get(item.label, ()))
    matches = anchors & predictions
    if len(matches) == 1:
        return next(iter(matches))
    if len(anchors) == 1:
        return next(iter(anchors))
    # A calibrated page label or many independently matched destinations
    # establish a page-number system even when this heading is unavailable.
    if len(predictions) == 1 and not anchors:
        return next(iter(predictions))
    return None


def measured_words(page, data):
    words = []
    evidence = data.get("evidence") or ()
    if evidence:
        for line in evidence:
            for value in line.get("words") or (line,):
                box = pdf.Rect(value["bbox"])
                if not data.get("evidence_displayed"):
                    box = box * page.rotation_matrix
                if value["text"].strip() and box.is_valid and not box.is_empty:
                    words.append((value["text"], box))
    else:
        for word in page.get_text("words"):
            words.append((word[4], pdf.Rect(word[:4]) * page.rotation_matrix))
    return words


def optical_rows(words):
    if not words:
        return []
    typical = median(box.height for _, box in words)
    rows = []
    for item in sorted(words, key=lambda item: ((item[1].y0 + item[1].y1) / 2, item[1].x0)):
        _, box = item
        middle = (box.y0 + box.y1) / 2
        # Small footnote punctuation should not pull the baseline away
        # from the taller glyphs seen on the same row.
        matches = [r for r in rows[-5:]
                   if abs(r.center - middle) <= max(2.0, typical * .39)
                   or abs(r.center - middle) <= max(2.0, typical * .63)
                   and abs(box.y1 - (r.center + r.height / 2)) <= typical * .25]
        if not matches:
            rows.append(OpticalLine([item], middle, box.height))
            continue
        row = min(matches, key=lambda r: abs(r.center - middle))
        row.words.append(item)
        if box.height >= typical * .55 and row.height < box.height * .72:
            row.center, row.height = middle, box.height
    for row in rows:
        row.words.sort(key=lambda item: item[1].x0)
    return rows


def geometric_contents(page, data):
    rows = optical_rows(measured_words(page, data))

    def render(words):
        if not words:
            return ""
        text = " ".join(value for value, _ in words)
        if len(words) < 2:
            return text
        value, last = words[-1]
        position = words[-2][1]
        if re.fullmatch(r"\d{1,5}|[IVXLCDMivxlcdm]{1,8}", value) and last.x0 - position.x1 >= 2:
            return " ".join(value for value, _ in words[:-1]) + "\t" + value
        return text

    full = [render(row.words) for row in rows]
    _, baseline = parse_entries(page.number + 1, "\n".join(full))
    count = sum(bool(item.label) for item in baseline)
    best = full
    for fraction in (.47, .49, .51, .53, .55, .57):
        split = page.rect.x0 + page.rect.width * fraction
        columns = ([], [])
        for row in rows:
            left = [word for word in row.words if word[1].x1 <= split]
            right = [word for word in row.words if word[1].x0 >= split]
            columns[0].append(render(left))
            columns[1].append(render(right))
        _, left = parse_entries(page.number + 1, "\n".join(columns[0]))
        _, right = parse_entries(page.number + 1, "\n".join(columns[1]))
        sides = [sum(bool(item.label) for item in col) for col in (left, right)]
        if min(sides) >= 3 and sum(sides) > count * 1.3:
            headers = [line for line in full if CONTENTS.fullmatch(normalized(line))]
            best, count = headers + columns[0] + columns[1], sum(sides)
    return "\n".join(best)


def width_runs(row, width):
    runs, current = [], []
    for text, box in row.words:
        if current and box.x0 - current[-1][1].x1 > max(11, width * .047):
            runs.append(current)
            current = []
        current.append((text, box))
    return runs + [current] if current else runs


def prepare_runs(rows, width):
    geometry = []
    for row in rows:
        for run in width_runs(row, width):
            pieces = [normalized(text) for text, _ in run]
            mapping = [i for i, part in enumerate(pieces) for _ in part]
            if mapping:
                geometry.append(("".join(pieces), mapping, run, row))
    return geometry


def word_span(run, character_words, first, length):
    left = character_words[first]
    right = character_words[first + length - 1]
    box = pdf.Rect(run[left][1])
    for _, word_box in run[left + 1:right + 1]:
        box.include_rect(word_box)
    return box


def number_evidence(box, row, label, width):
    if not label:
        return 0
    for start, (value, position) in enumerate(row.words):
        if not box.x1 - 2 <= position.x0 <= box.x1 + width * .35:
            continue
        joined = normalized(value)
        previous = position
        for end in range(start + 1, min(start + 4, len(row.words))):
            if not label.startswith(joined) or joined == label:
                break
            token, following = row.words[end]
            if following.x0 - previous.x1 > max(3, position.height * .65):
                break
            joined += normalized(token)
            previous = following
        if joined == label:
            between = [
                normalized(text) for text, word in row.words
                if word.x0 >= box.x1 + 2 and word.x1 <= position.x0
            ]
            if sum(c.isalpha() for token in between for c in token) <= 2:
                return 1
    return 0


def source_candidates(item, prepared, width):
    candidates = {}
    keys = [(item.key, 3)]
    if item.short_key and item.short_key != item.key:
        keys.append((item.short_key, 2))
    for sequence, words, run, row in prepared:
        for key, score in keys:
            if len(key) < 2:
                continue
            for match in re.finditer(re.escape(key), sequence):
                box = word_span(run, words, match.start(), len(key))
                folio = number_evidence(box, row, item.label, width)
                preceding = sequence[:match.start()]
                if score == 2 and item.prefix and not (preceding.endswith(item.prefix) or folio):
                    suffix = sequence[match.end():]
                    # Missing or misread section numbers can still leave the
                    # complete title on its own optically measured fragment.
                    if len(preceding) > len(item.prefix) + 1 or any(
                        c.isalpha() and c not in "ilo灬一" for c in preceding + suffix
                    ):
                        continue
                certainty = (score, folio, len(key))
                k = tuple(box)
                candidates[k] = max(certainty, candidates.get(k, (0, 0, 0)))
        if item.prefix and item.label and sequence.startswith(item.prefix):
            size = len(item.prefix)
            if len(sequence) == size or not sequence[size].isdecimal():
                box = word_span(run, words, 0, size)
                if number_evidence(box, row, item.label, width):
                    certainty = (1, 1, size)
                    k = tuple(box)
                    candidates[k] = max(certainty, candidates.get(k, (0, 0, 0)))
        if item.short_key and len(item.short_key) >= 4:
            key = item.short_key
            match = SequenceMatcher(None, key, sequence, autojunk=False).find_longest_match()
            if match.size >= max(3, ceil(len(key) * .56)):
                box = word_span(run, words, match.b, match.size)
                folio = number_evidence(box, row, item.label, width)
                if match.size < 5 and not folio:
                    continue
                # A local optical substring must be unique or backed by the
                # printed page number in the same measured line.
                certainty = (1, folio, match.size)
                k = tuple(box)
                candidates[k] = max(certainty, candidates.get(k, (0, 0, 0)))
    return [(pdf.Rect(box), score) for box, score in candidates.items()]


def overlap(box, other):
    return (box & other).get_area() > min(box.get_area(), other.get_area()) * .30


def best_box(candidates, used):
    choices = [(box, score) for box, score in candidates if not any(overlap(box, old) for old in used)]
    if not choices:
        return None
    choices.sort(key=lambda item: item[1], reverse=True)
    winner, score = choices[0]
    for alternative, other in choices[1:]:
        if overlap(winner, alternative):
            continue
        if score == other or score[0] == other[0] == 1 and score[1] == other[1]:
            return None
    return winner


def link_coordinates(box, page, angle):
    if angle:
        pivot = (page.rect.tl + page.rect.br) / 2
        rotation = pdf.Matrix(angle)
        points = [(corner - pivot) * rotation + pivot for corner in (box.tl, box.tr, box.bl, box.br)]
        box = pdf.Rect(min(p.x for p in points), min(p.y for p in points),
                       max(p.x for p in points), max(p.y for p in points))
    return (box & page.rect) * page.derotation_matrix


def build_outline(resolved):
    outline = []
    parts = any(item.part for item, _ in resolved)
    seen = set()
    for item, number in resolved:
        if (item.key, number) in seen:
            continue
        seen.add((item.key, number))
        level = item.level + int(parts and not item.part)
        level = min(level, outline[-1][0] + 1) if outline else 1
        outline.append([level, item.title, number])
    return outline if len(outline) >= 2 else []


def heading_outline(doc, entries, texts):
    """Build an outline from unique, physically measured chapter headings."""
    observed = defaultdict(list)
    for n, text in enumerate(texts, 1):
        candidates = []
        for i, line in enumerate(line for line in text.splitlines() if line.strip()):
            clean = plain(line)
            match = NUMBERING.match(clean.lstrip("* "))
            if (match and len(clean) <= 90 and not BODY_PUNCT.search(clean)
                    and not REFERENCE.search(clean)
                    and (i < 5 or re.match(r"^\s*#{1,6}\s+", line))):
                item = make_entry(n, clean)
                if item and item.short_key:
                    candidates.append(item)
        if not candidates:
            continue
        page = doc[n - 1]
        rows = optical_rows(measured_words(page, entries.get(n) or {}))
        prepared = prepare_runs(rows, page.rect.width)
        for item in candidates:
            matches = [(box, score) for box, score in source_candidates(item, prepared, page.rect.width)
                       if score[0] == 3]
            box = best_box(matches, [])
            if box is not None:
                observed[item.key].append((item, box))
    verified = [(items[0][0], items[0][1]) for items in observed.values() if len(items) == 1]
    # Repeated running headings are excluded. At least two separate
    # chapter headings establish that this scan has a chapter structure.
    chapters = {item.page for item, _ in verified if item.level == 1 and not item.part}
    if len(chapters) < 2:
        return []
    verified.sort(key=lambda item: (item[0].page, item[1].y0, item[1].x0))
    return build_outline([(item, item.page) for item, _ in verified])


def plan_navigation(doc, entries, *, find_links=True, find_outline=True):
    """Return a new outline if missing, measured links and audit counts."""
    if not find_links and not find_outline:
        return [], [], {"contents_pages": [], "entries": 0, "matched_targets": 0}
    texts = [page_text(doc, entries, n) for n in range(1, len(doc) + 1)]
    outline = doc.get_toc()
    pages, contents = contents_entries(doc, entries, outline, texts)
    if not contents:
        created = heading_outline(doc, entries, texts) if find_outline and not outline else []
        return created, [], {"contents_pages": pages, "entries": 0, "matched_targets": 0,
                             "new_outline_items": len(created), "links": 0,
                             "outline_basis": "headings" if created else None}
    excluded = set(pages)
    index = target_index(doc, texts, contents, excluded, outline)
    resolved = []
    unknown = []
    for item in contents:
        number = resolve_target(item, index, len(doc), excluded)
        if number is None:
            unknown.append({"page": item.page, "title": item.title})
        else:
            resolved.append((item, number))
    links, missing_boxes = [], []
    if find_links:
        by_page = defaultdict(list)
        for item, number in resolved:
            by_page[item.page].append((item, number))
        for n, items in by_page.items():
            page = doc[n - 1]
            data = entries.get(n) or {}
            runs = prepare_runs(optical_rows(measured_words(page, data)), page.rect.width)
            used = []
            prepared = [(item, target, source_candidates(item, runs, page.rect.width))
                        for item, target in items]
            prepared.sort(key=lambda item: max((score for _, score in item[2]), default=(0, 0, 0)),
                          reverse=True)
            for item, target, candidates in prepared:
                box = best_box(candidates, used)
                if box is None:
                    missing_boxes.append({"page": item.page, "title": item.title})
                    continue
                used.append(box)
                rectangle = link_coordinates(box, page, data.get("evidence_angle") or 0)
                if not rectangle.is_empty:
                    links.append({"source_page": n, "target_page": target, "bbox": list(rectangle)})
    links.sort(key=lambda item: (item["source_page"], item["bbox"][1], item["bbox"][0]))
    created = build_outline(resolved) if find_outline and not outline else []
    return created, links, {
        "contents_pages": pages, "entries": len(contents), "matched_targets": len(resolved),
        "printed_page_offset": index[3], "unresolved": unknown,
        "unlocated": missing_boxes, "new_outline_items": len(created), "links": len(links),
        "outline_basis": "contents" if created else None,
    }
