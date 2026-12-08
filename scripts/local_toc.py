"""Plan local PDF bookmarks and printed contents links from measured evidence."""

from collections import Counter, defaultdict
import json
from math import isfinite
from pathlib import Path
import re
import unicodedata

import pymupdf as pdf

from export_pdf import combine_links, evidence_from_layout, link_key, valid_box
from prepare_pdf import native_lines
from toc_navigation import (
    BODY_PUNCT,
    NUMBERING,
    best_box,
    build_outline,
    contents_entries,
    geometric_contents,
    link_coordinates,
    make_entry,
    measured_words,
    optical_rows,
    plain,
    parse_entries,
    prepare_runs,
    resolve_target,
    source_candidates,
    target_index,
)


FOLIO = re.compile(r"[\s.·•\-–—]*(\d{1,5})[\s.·•\-–—]*")
HAN_SPACE = re.compile(r"(?<=[\u3400-\u9fff]) +(?=[\u3400-\u9fff])")
SECTION_SPACE = re.compile(r"(?<=\d)\s*([.·])\s*(?=\d)")


def physical_page(number, count, label):
    if type(number) is not int or not 1 <= number <= count:
        raise ValueError(f"{label} must be a one-based physical PDF page in 1–{count}: {number!r}")
    return number


def manifest_navigation(doc, path, existing, *, replace_navigation=False):
    payload = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict) or not {"outline", "links"} & payload.keys():
        raise ValueError("A TOC manifest must contain outline or links")
    outline, links = payload.get("outline", []), payload.get("links", [])
    if not isinstance(outline, list) or not isinstance(links, list):
        raise ValueError("TOC manifest outline and links must be lists")
    previous = 0
    for row in outline:
        if not isinstance(row, list) or len(row) != 3:
            raise ValueError("Each outline row must be [level, title, physical_page]")
        level, title, number = row
        if type(level) is not int or not 1 <= level <= previous + 1 or not isinstance(title, str) or not title.strip():
            raise ValueError(f"Invalid TOC outline row: {row!r}")
        physical_page(number, len(doc), "Bookmark destination")
        previous = level
    for item in links:
        if not isinstance(item, dict) or not {"source_page", "target_page", "bbox"} <= item.keys():
            raise ValueError("Each TOC link requires source_page, target_page and bbox")
        source = physical_page(item["source_page"], len(doc), "Link source")
        physical_page(item["target_page"], len(doc), "Link destination")
        coordinates = item["bbox"]
        if (not isinstance(coordinates, list) or len(coordinates) != 4
                or any(type(value) not in (int, float) or not isfinite(value) for value in coordinates)):
            raise ValueError(f"Invalid TOC link rectangle on page {source}")
        page = doc[source - 1]
        if not valid_box(pdf.Rect(coordinates), page.rect * page.derotation_matrix):
            raise ValueError(f"TOC link rectangle is outside page {source}: {coordinates}")
    added_outline = [] if existing and not replace_navigation else outline
    accepted_links = links if replace_navigation else combine_links(doc, [], links)
    return added_outline, accepted_links, {
        "mode": "manifest",
        "existing_bookmarks": len(existing),
        "new_outline_items": len(added_outline),
        "links": len(accepted_links),
        "manifest_outline_ignored": len(outline) - len(added_outline),
        "overlapping_links_skipped": len(links) - len(accepted_links),
        "contents_pages": sorted({item["source_page"] for item in links}),
        "ocr_pages": [],
    }


def remove_replaced_navigation(doc, outline, links):
    """Remove only the outline being replaced and the verified incoming link hotspots."""
    corrections = defaultdict(list)
    for item in links:
        corrections[item["source_page"]].append(pdf.Rect(item["bbox"]))
    removals = defaultdict(list)
    for number, boxes in corrections.items():
        page = doc[number - 1]
        originals = page.get_links()
        resolved_xrefs = set()
        for index, raw_box in enumerate(boxes):
            box = raw_box * page.rotation_matrix
            if any((raw_box & previous).get_area() > .15 * min(raw_box.get_area(), previous.get_area())
                   for previous in boxes[:index]):
                raise ValueError(f"Overlapping corrections on PDF page {number}")
            matches = []
            for link in originals:
                old_box = link["from"]
                common = (box & old_box).get_area()
                smaller = min(box.get_area(), old_box.get_area())
                if not smaller or common <= smaller * .15:
                    continue
                close_row = abs((box.y0 + box.y1) - (old_box.y0 + old_box.y1)) <= min(box.height, old_box.height)
                if link["kind"] != pdf.LINK_GOTO or common < smaller * .8 or not close_row:
                    raise ValueError(f"Correction conflicts with another link on PDF page {number}")
                matches.append(link)
            if len(matches) > 1 or (matches and matches[0]["xref"] in resolved_xrefs):
                raise ValueError(f"Ambiguous replacement link on PDF page {number}")
            if matches:
                old_link = matches[0]
                resolved_xrefs.add(old_link["xref"])
                removals[number].append(old_link)
    if outline and doc.get_toc():
        doc.set_toc([])
    for number, old_links in removals.items():
        page = doc[number - 1]
        for link in old_links:
            page.delete_link(link)
    return {number: [link_key(link) for link in old_links] for number, old_links in removals.items()}


class LocalEvidence:
    def __init__(self, doc, ocr_page, ocr_cache):
        self.doc = doc
        self.ocr_page = ocr_page
        self.native = [page.get_text(flags=pdf.TEXTFLAGS_TEXT) for page in doc]
        self.entries = {
            n: self._normalize(n, layout) for n, layout in (ocr_cache or {}).items()
            if type(n) is int and 1 <= n <= len(doc)
        }
        self.ocr_pages = []

    def _normalize(self, number, layout):
        if layout is None:
            data = {}
        elif "evidence" in layout:
            data = {**layout, "evidence_displayed": layout.get("evidence_displayed", True)}
        else:
            if layout.get("page", number) != number:
                raise ValueError(f"OCR layout belongs to a different page than {number}")
            data = {
                "evidence": evidence_from_layout(layout),
                "evidence_displayed": True,
                "evidence_angle": float(layout.get("text_angle") or 0),
            }
        if not isfinite(float(data.get("evidence_angle") or 0)):
            raise ValueError(f"OCR layout has an invalid text angle on page {number}")
        return data

    def load(self, number):
        if number in self.entries:
            return self.entries[number]
        if self.ocr_page is None or any(char.isalpha() for char in self.native[number - 1]):
            return {}
        layout = self.ocr_page(self.doc[number - 1])
        self.ocr_pages.append(number)
        data = self._normalize(number, layout)
        self.entries[number] = data
        return data

    def texts(self, preferred=()):
        return [
            "\n".join(line["text"] for line in self.entries.get(n, {}).get("evidence", ())) or native
            if n in preferred or not any(char.isalpha() for char in native) else native
            for n, native in enumerate(self.native, 1)
        ]

    def folios(self, number):
        page = self.doc[number - 1]
        evidence = self.load(number).get("evidence") or native_lines(page)
        found = set()
        for line in evidence:
            box = pdf.Rect(line["bbox"])
            value = unicodedata.normalize("NFKC", line["text"])
            match = FOLIO.fullmatch(value)
            if (match and box.height <= page.rect.height * .04
                    and (box.y1 <= page.rect.height * .17 or box.y0 >= page.rect.height * .83)):
                printed = int(match[1])
                if printed:
                    found.add(printed)
        return found


def explicit_entries(doc, evidence, pages):
    result = []
    texts = evidence.texts(set(pages))
    for number in pages:
        page = doc[number - 1]
        data = evidence.entries.get(number, {})
        text = texts[number - 1]
        measured_text = geometric_contents(page, data)
        _, items = parse_entries(number, text)
        _, geometric = parse_entries(number, measured_text)
        if sum(bool(item.label) for item in geometric) > sum(bool(item.label) for item in items):
            text, items = measured_text, geometric
        if sum(bool(item.label) for item in items) <= 1:
            # With sparse folios, preserve chapter rows OCR read without a
            # folio. Downstream they still need an exact body-title anchor.
            rows = []
            for line in text.splitlines():
                _, parsed = parse_entries(number, line)
                if parsed:
                    rows.extend(parsed)
                    continue
                line = plain(line).rstrip(" .…·⋯•_–—-")
                if len(line) <= 85 and NUMBERING.match(line) and not BODY_PUNCT.search(line):
                    item = make_entry(number, line)
                    if item and item.short_key and not item.part:
                        rows.append(item)
            if len(rows) > len(items):
                items = rows
        result.extend(items)
    return result


def folio_offset(doc, evidence, pages, entries):
    """Calibrate a decimal folio offset and corroborate it across the book."""
    last_contents = max(pages)
    first = range(last_contents + 1, min(len(doc), last_contents + 9) + 1)
    votes = Counter(
        number - printed
        for number in first
        for printed in evidence.folios(number)
        if number - printed + 1 > last_contents
    )
    if not votes:
        return None
    best, count = votes.most_common(1)[0]
    other = max((value for candidate, value in votes.items() if candidate != best), default=0)
    if count < 3 or other + 1 >= count:
        return None
    targets = sorted({
        int(item.label) + best
        for item in entries if item.label and item.label.isdecimal()
        and 1 <= int(item.label) + best <= len(doc)
    })
    beyond = [number for number in targets if number not in first]
    if not beyond:
        return best
    checks = sorted({beyond[0], beyond[len(beyond) // 2], beyond[-1]})
    observed = [(number, evidence.folios(number)) for number in checks]
    if any(len(found) == 1 and number - best not in found for number, found in observed):
        return None
    confirmations = sum(number - best in found for number, found in observed)
    return best if confirmations >= min(2, len(checks)) and observed[-1][0] - best in observed[-1][1] else None


def complete_folio(row, title, item):
    """Require the whole optical numeric run, not a digit from a split folio."""
    # A RapidOCR box may cover the title, leaders and folio in one measured row.
    # Use that entire box when the complete title and folio were read together.
    last_text, last_box = row.words[-1]
    if last_box.x0 < title.x1 - 0.5 and last_box.x1 <= title.x1 + 0.5 and any(
        dot in last_text for dot in (".", "…", "·", "⋯", "•")
    ):
        _, packed = parse_entries(item.page, " ".join(value for value, _ in row.words))
        if any(value.key == item.key and value.label == item.label and value.explicit_separator
               for value in packed):
            return True

    current = ""
    right = 0.0
    for value, box in row.words:
        if box.x0 < title.x1 - 0.5:
            continue
        token = unicodedata.normalize("NFKC", value).strip().lstrip(".·⋯•").strip()
        if token.isdecimal():
            if current and box.x0 - right > max(2.5, row.height * 0.46):
                return False
            current += token
            right = box.x1
        elif any(char.isalpha() for char in token):
            break
        elif current and token:
            # An intervening leader belongs to a different printed number.
            break
    return current == item.label


def source_geometry(doc, cache, items):
    prepared = {}
    details = {}
    for item in items:
        page = doc[item.page - 1]
        if item.page not in prepared:
            data = cache.entries.get(item.page, {})
            rows = optical_rows(measured_words(page, data))
            prepared[item.page] = rows, prepare_runs(rows, page.rect.width)
        rows, runs = prepared[item.page]
        candidates = [(box, score) for box, score in source_candidates(item, runs, page.rect.width)
                      if score[0] == 3 or score[0] == 2 and score[1]]
        verified = [
            (box, score) for box, score in candidates
            if item.label and item.label.isdecimal()
            and any(abs(row.center - (box.y0 + box.y1) / 2) <= max(2, row.height * .45)
                    and complete_folio(row, box, item) for row in rows)
        ]
        details[id(item)] = candidates, verified
    return details


def monotone_folios(items, geometry, anchors):
    """Keep the longest nondecreasing printed sequence, favoring exact body titles."""
    known = [item for item in items if item.label and item.label.isdecimal()
             and (geometry[id(item)][1] or id(item) in anchors)]
    scores, parents = [], []
    for i, item in enumerate(known):
        weight = len(known) + 1 if id(item) in anchors else 1
        choices = [j for j in range(i) if int(known[j].label) <= int(item.label)]
        parent = max(choices, key=scores.__getitem__) if choices else None
        scores.append(weight + (scores[parent] if parent is not None else 0))
        parents.append(parent)
    selected = set()
    current = max(range(len(scores)), key=scores.__getitem__) if scores else None
    while current is not None:
        selected.add(id(known[current]))
        current = parents[current]
    return selected


def measured_links(doc, cache, resolved, geometry, anchored):
    by_page = defaultdict(list)
    for item, target in resolved:
        by_page[item.page].append((item, target))
    links, unlocated = [], []
    for n, entries in by_page.items():
        page = doc[n - 1]
        used = []
        for item, target in sorted(entries, key=lambda pair: -len(pair[0].key)):
            options, verified = geometry[id(item)]
            candidates = options if id(item) in anchored else verified
            box = best_box(candidates, used)
            if box is None:
                unlocated.append({"page": n, "title": item.title})
                continue
            angle = float(cache.entries.get(n, {}).get("evidence_angle") or 0)
            rectangle = link_coordinates(box, page, angle)
            if not rectangle.is_empty:
                used.append(box)
                links.append({"source_page": n, "target_page": target, "bbox": list(rectangle)})
    links.sort(key=lambda item: (item["source_page"], item["bbox"][1], item["bbox"][0]))
    return combine_links(doc, [], links), unlocated


def plan_local_toc(document, *, entries_path=None, toc_pages=(), body_page_one=None,
                   ocr_page=None, ocr_cache=None, toc_page_limit=24, replace_navigation=False):
    """Return a new outline, verified source links and an audit summary.

    Pages and destinations are one-based physical PDF pages. The optional
    ocr_page callback accepts a PyMuPDF Page and returns local evidence or an
    existing prepare_pdf layout. No model or network client is used.
    """
    existing = document.get_toc()
    if entries_path is not None:
        if toc_pages or body_page_one is not None:
            raise ValueError("Choose a TOC manifest or printed contents discovery")
        return manifest_navigation(document, entries_path, existing, replace_navigation=replace_navigation)
    if replace_navigation:
        raise ValueError("Replacing navigation requires a verified TOC manifest")
    if type(toc_page_limit) is not int or toc_page_limit < 1:
        raise ValueError("TOC page search limit must be a positive integer")
    pages = sorted({physical_page(n, len(document), "Printed contents page") for n in toc_pages})
    if body_page_one is not None:
        physical_page(body_page_one, len(document), "Physical page for printed page 1")
    cache = LocalEvidence(document, ocr_page, ocr_cache)
    if pages:
        for number in pages:
            cache.load(number)
        items = explicit_entries(document, cache, pages)
    else:
        limit = min(toc_page_limit, len(document))
        if body_page_one is not None and body_page_one > 1:
            limit = min(limit, body_page_one - 1)
        for number in range(1, limit + 1):
            cache.load(number)
        pages, items = contents_entries(
            document, cache.entries, existing, cache.texts(range(1, limit + 1))[:limit]
        )
        if not pages:
            # Recognize a small contents section even if OCR omitted most page
            # numbers. The printed heading and two measured title rows identify
            # the contents; independent body evidence identifies destinations.
            for number in range(1, limit + 1):
                page = document[number - 1]
                text = geometric_contents(page, cache.entries.get(number, {}))
                if parse_entries(number, text)[0]:
                    candidates = explicit_entries(document, cache, [number])
                    if len(candidates) >= 2:
                        pages, items = [number], candidates
                        break
    if body_page_one is not None and body_page_one in pages:
        raise ValueError("Printed page 1 cannot map to a printed contents page")
    excluded = set(pages)
    if ocr_page is not None and pages and any(not item.label for item in items):
        start = body_page_one or max(pages) + 1
        for number in range(start, min(len(document), start + 8) + 1):
            if number not in excluded:
                cache.load(number)
    index = target_index(document, cache.texts(), items, excluded, existing)
    anchors, headings, labels, offset, trusted_labels = index
    basis = "matching titles" if offset is not None else None
    if body_page_one is not None:
        offset, basis = body_page_one - 1, "supplied printed page 1"
    elif any(item.label and item.label.isdecimal() for item in items) and offset is None and not trusted_labels:
        offset = folio_offset(document, cache, pages, items)
        anchors, headings, labels, title_offset, trusted_labels = target_index(
            document, cache.texts(), items, excluded, existing
        )
        if offset is not None:
            basis = "locally checked printed folios"
        elif title_offset is not None:
            offset, basis = title_offset, "matching titles"
    if basis is None and trusted_labels:
        basis = "PDF page labels"
    index = anchors, headings, labels, offset, trusted_labels
    exact = {id(item) for item in items
             if len(anchors.get(item.key) or headings.get(item.key, ())) == 1}
    geometry = source_geometry(document, cache, items)
    monotonic = monotone_folios(items, geometry, exact)
    resolved, unresolved = [], []
    for item in items:
        if not item.label and id(item) not in exact:
            continue
        target = resolve_target(item, index, len(document), excluded)
        if offset is not None and item.label and item.label.isdecimal():
            predicted = int(item.label) + offset
            if (not 1 <= predicted <= len(document) or predicted in excluded
                    or target is not None and target != predicted
                    or id(item) not in exact and id(item) not in monotonic):
                target = None
        if target is not None and id(item) not in exact and not geometry[id(item)][1]:
            target = None
        if target is None:
            unresolved.append({"page": item.page, "title": item.title, "printed_page": item.label})
        else:
            resolved.append((item, target))
    links, unlocated = measured_links(document, cache, resolved, geometry, exact)
    outline = build_outline(resolved) if not existing else []
    if not existing and toc_pages and len(resolved) == 1:
        item, target = resolved[0]
        outline = [[1, item.title, target]]
    for row in outline:
        row[1] = SECTION_SPACE.sub(r"\1", HAN_SPACE.sub("", row[1]))
    return outline, links, {
        "mode": "printed_contents",
        "existing_bookmarks": len(existing),
        "new_outline_items": len(outline),
        "links": len(links),
        "contents_pages": pages,
        "entries": len(items),
        "matched_targets": len(resolved),
        "printed_page_offset": offset,
        "destination_basis": basis,
        "unresolved": unresolved,
        "unlocated": unlocated,
        "ocr_pages": cache.ocr_pages,
    }

