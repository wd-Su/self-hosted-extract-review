"""Export approved page text alongside the original visible PDF."""

from argparse import ArgumentParser
from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher
from hashlib import sha256
from io import BytesIO
import json
from math import isfinite
import os
from pathlib import Path
import re
from statistics import median
import tempfile
import unicodedata

from fontTools import subset
from fontTools.ttLib import TTFont
import pymupdf as pdf
from toc_navigation import plan_navigation


@dataclass
class Row:
    text: str
    box: pdf.Rect


def json_file(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def compact(text):
    return "".join(c for c in text if not c.isspace())


def reading_text(text):
    return "\n".join(line.strip() for line in text.splitlines() if line.strip())


def evidence_from_layout(layout):
    if not all(layout.get(key) for key in ("width", "height", "pdf_width", "pdf_height")):
        raise ValueError(f"Layout missing image or page dimensions for {layout.get('page')}")
    sx = layout["pdf_width"] / layout["width"]
    sy = layout["pdf_height"] / layout["height"]
    def scaled(item):
        x0, y0, x1, y1 = item["bbox"]
        return {"text": item["text"], "bbox": [x0 * sx, y0 * sy, x1 * sx, y1 * sy]}

    return [
        {**scaled(row), "words": [scaled(word) for word in row.get("words", [])]}
        for row in layout["lines"]
    ]


def load_evidence(directory, number, filename=None):
    layout_path = directory / (filename or f"p{number:04d}.json") if directory else None
    if not layout_path or not layout_path.is_file():
        return {}
    layout = json_file(layout_path)
    if layout.get("page") != number:
        raise ValueError(f"Layout page does not match its file: {layout_path.name}")
    angle = float(layout.get("text_angle") or 0)
    if not isfinite(angle):
        raise ValueError(f"Invalid OCR text angle: {layout_path.name}")
    return {
        "evidence": evidence_from_layout(layout),
        "evidence_displayed": True,
        "evidence_angle": angle,
    }


def load_pages(args):
    manifest = json_file(args.manifest) if args.manifest else {}
    if args.results_dir:
        if "pages" in manifest:
            raise ValueError("Use pages in a manifest or a results directory, not both")
        pages = []
        for candidate in sorted(args.results_dir.glob("p*.json")):
            key = re.fullmatch(r"p(\d+)", candidate.stem)
            if not key:
                continue
            number = int(key[1])
            data = json_file(candidate)
            if "id" in data and data["id"] != candidate.stem:
                raise ValueError(f"Result ID does not match its file: {candidate.name}")
            if "page" in data and data["page"] != number:
                raise ValueError(f"Result page does not match its file: {candidate.name}")
            status = data.get("status")
            finish = data.get("finish_reason")
            if status in {"error", "failed", "truncated"} or finish in {
                "length", "max_tokens", "content_filter", "error", "cancelled", "tool_calls",
            }:
                raise ValueError(f"Result failed or was incomplete: {candidate.name}")
            if not (
                status in {"reviewed", "approved"}
                or data.get("approved") is True
                or (args.accept_ok and status == "ok")
            ):
                raise ValueError(f"Result still needs approval: {candidate.name}")
            if data.get("blank"):
                text = markdown = ""
            else:
                text = data.get("text", data.get("markdown"))
                markdown = data.get("markdown", text)
            pages.append({
                "page": number, "text": text, "markdown": markdown,
                **load_evidence(args.layout_dir, number, candidate.name),
            })
    else:
        pages = manifest.get("pages", [])
    by_page = {}
    for entry in pages:
        number = entry["page"]
        if type(number) is not int or number < 1 or number in by_page:
            raise ValueError(f"Invalid or duplicate page number: {number}")
        text = entry.get("text")
        if not isinstance(text, str) or not isinstance(entry.get("markdown", text), str):
            raise ValueError(f"Page {number} requires approved text, or an empty string for a blank")
        if "overlay" in entry and type(entry["overlay"]) is not bool:
            raise ValueError(f"Page {number} overlay must be true or false")
        by_page[number] = entry
    return by_page, manifest.get("links", []), manifest.get("bookmarks", []), manifest.get("outline", [])


def search_chars(text):
    normalized, offsets = [], []
    for index, char in enumerate(text):
        for glyph in unicodedata.normalize("NFKC", char).lower():
            if glyph.isalnum():
                normalized.append(glyph)
                offsets.append(index)
    return "".join(normalized), offsets


def valid_box(box, page_box):
    return (
        box.is_valid and not box.is_empty and not box.is_infinite
        and all(isfinite(value) for value in box) and box in page_box
    )


def evidence_rows(items, page_box, to_display=None):
    rows = []
    for item in items:
        box = pdf.Rect(*item["bbox"])
        if to_display is not None:
            box = box * to_display
        if not valid_box(box, page_box):
            raise ValueError(f"Invalid evidence rectangle {box}, expected within {page_box}")
        rows.append(Row(item["text"], box))
    return rows


def match_text(value):
    return compact(unicodedata.normalize("NFKC", value))


def contiguous_lines(items):
    run = []
    for text, box in items:
        if run:
            previous = run[-1][1]
            height = max(median(part.height for _, part in run), box.height)
            center = median((part.y0 + part.y1) / 2 for _, part in run)
            if (not previous.x1 - .7 <= box.x0 <= previous.x1 + max(4.5, height * 1.65)
                    or abs(center - (box.y0 + box.y1) / 2) > max(1.3, height * .48)):
                yield run
                run = []
        run.append((text, box))
    if run:
        yield run


def reading_boxes(items, page_box):
    """Keep miniature glyphs on their printed prose baseline when copying."""
    for line in contiguous_lines(items):
        plain = "".join(text.strip() for text, _ in line)
        if len(line) < 3 or sum(char.isalnum() for char in plain) < 5:
            yield from (Row(text, box) for text, box in line)
            continue
        typical = median(box.height for _, box in line)
        anchors = [box for _, box in line if box.height >= typical * .72]
        top = median(box.y0 for box in anchors) - typical * .08
        bottom = median(box.y1 for box in anchors) + typical * .10
        boxes = [pdf.Rect(box.x0, min(top, box.y0), box.x1, max(bottom, box.y1)) for _, box in line]
        for index, ((before, _), (after, _)) in enumerate(zip(line, line[1:])):
            before, after = before.strip(), after.strip()
            if not before or not after:
                continue
            a, b = boxes[index:index + 2]
            gap = b.x0 - a.x1
            if (0 <= gap <= typical * .38 and unicodedata.east_asian_width(before[-1]) in {"W", "F"}
                    and unicodedata.east_asian_width(after[0]) in {"W", "F"}):
                a.x1 = b.x0 = (a.x1 + b.x0) / 2
        yield from (Row(text, box & page_box) for (text, _), box in zip(line, boxes))


def scan_region(page, clip):
    scale = 4
    return page.get_pixmap(matrix=pdf.Matrix(scale, scale), clip=clip,
                           colorspace=pdf.csGRAY, alpha=False, annots=False), scale


def approved_placements(text, items, page_box, to_display):
    placements = evidence_rows(items, page_box, to_display)
    approved = match_text(text)
    for placement in placements:
        original = match_text(placement.text)
        if not original or original not in approved:
            raise ValueError(f"Verified placement must correspond to approved page text: {placement.text!r}")
        if "\n" in placement.text or "\r" in placement.text:
            raise ValueError("Split verified placements into single-line boxes")
    return placements


def fallback_rows(text, page_box):
    lines = []
    for line in text.splitlines():
        while len(line) > 160:
            cut = line.rfind(" ", 80, 160)
            cut = 160 if cut == -1 else cut
            lines.append(line[:cut])
            line = line[cut:]
        if line:
            lines.append(line)
    box = page_box + (
        page_box.width * 0.08, page_box.height * 0.06,
        -page_box.width * 0.08, -page_box.height * 0.06,
    )
    step = box.height / max(1, len(lines))
    return [
        Row(line, pdf.Rect(box.x0, box.y0 + i * step, box.x1, box.y0 + (i + 0.86) * step))
        for i, line in enumerate(lines)
    ]


def aligned_rows(text, evidence, page_box):
    if not text:
        return []
    if not evidence:
        return fallback_rows(text, page_box)
    desired, offsets = search_chars(text)
    known_lines = [search_chars(item.text)[0] for item in evidence]
    known = "".join(known_lines)
    matches = [
        block for block in SequenceMatcher(None, known, desired, autojunk=False)
        .get_matching_blocks() if block.size >= 3
    ]
    if not matches or sum(x.size for x in matches) < min(len(known), len(desired)) * 0.24:
        return fallback_rows(text, page_box)
    anchors = {0: 0, len(known): len(desired)}
    for i, j, size in matches:
        if i > 0:
            anchors[i] = j
        if i + size < len(known):
            anchors[i + size] = j + size
    points = sorted(anchors)

    def source_offset(target):
        if target == len(known):
            return len(text)
        r = bisect_left(points, target)
        if r == 0:
            return 0
        a, b = points[r-1:r+1]
        approx = round(anchors[a] + (anchors[b] - anchors[a]) * (target - a) / (b - a))
        return offsets[approx] if approx < len(offsets) else len(text)

    result = []
    start = consumed = 0
    for row, known_line in zip(evidence, known_lines):
        consumed += len(known_line)
        end = max(start, source_offset(consumed))
        lines = [line.strip() for line in text[start:end].splitlines() if line.strip()]
        step = row.box.height / max(1, len(lines))
        for i, line in enumerate(lines):
            result.append(Row(line, pdf.Rect(
                row.box.x0, row.box.y0 + step * i,
                row.box.x1, row.box.y0 + step * (i + 1),
            )))
        start = end
    return result


class OverlayFonts:
    def __init__(self, paths, texts):
        remaining = {ord(char) for text in texts for char in text if not char.isspace()}
        if remaining:
            remaining.add(32)
        self.resources = {}
        self.chars = {}
        self.installed = set()
        sources = []
        for path in paths:
            font = TTFont(path, fontNumber=0)
            try:
                sources.append((path, font.getBestCmap()))
            finally:
                font.close()
        while remaining:
            before = len(remaining)
            for path, cmap in sources:
                # Separate glyph aliases to give each CID one Unicode mapping.
                glyphs = {}
                for point in sorted(remaining.intersection(cmap)):
                    glyphs.setdefault(cmap[point], point)
                selected = set(glyphs.values())
                if not selected:
                    continue
                with TTFont(path, fontNumber=0) as font:
                    options = subset.Options(retain_gids=True)
                    options.drop_tables += ["GSUB", "GPOS", "GDEF", "meta", "MERG"]
                    writer = subset.Subsetter(options=options)
                    writer.populate(unicodes=selected)
                    writer.subset(font)
                    buffer = BytesIO()
                    font.save(buffer)
                blob = buffer.getvalue()
                alias = f"ApprovedText{len(self.resources)}"
                self.resources[alias] = (blob, pdf.Font(fontbuffer=blob))
                self.chars.update((chr(n), alias) for n in selected)
                remaining.difference_update(selected)
            if len(remaining) == before:
                preview = ", ".join(f"U+{n:04X}" for n in sorted(remaining)[:15])
                raise ValueError(f"Provide --font files covering missing characters: {preview}")

    def runs(self, text):
        active = None
        letters = []
        for char in text:
            char = " " if char.isspace() else char
            alias = self.chars[char]
            if letters and alias != active:
                yield active, "".join(letters)
                letters = []
            letters.append(char)
            active = alias
        if letters:
            yield active, "".join(letters)

    def install(self, page, alias):
        font_xref = page.insert_font(fontname=alias, fontbuffer=self.resources[alias][0])
        if font_xref in self.installed:
            return
        self.installed.add(font_xref)
        document = page.parent
        kind, entry = document.xref_get_key(font_xref, "ToUnicode")
        if kind != "xref":
            return
        cmap = int(entry.split()[0])
        original = document.xref_stream(cmap)
        # Repair bare supplementary-plane scalars in generated ToUnicode.
        pattern = re.compile(rb"^(<[0-9A-Fa-f]{4}>)( <[0-9A-Fa-f]{4}>)? <([0-9A-Fa-f]{5,6})>$", re.M)

        def utf16(point):
            return b"<" + chr(point).encode("utf-16-be").hex().encode("ascii") + b">"

        def replace(match):
            scalar = int(match[3], 16)
            if match[2] is None:
                return match[1] + b" " + utf16(scalar)
            count = int(match[2].strip()[1:-1], 16) - int(match[1][1:-1], 16) + 1
            return match[1] + match[2] + b" [" + b" ".join(
                utf16(scalar + i) for i in range(count)
            ) + b"]"

        corrected = pattern.sub(replace, original)
        if corrected != original:
            document.update_stream(cmap, corrected)


def place_text(page, page_box, rows, fonts, measured=False, angle=0.0):
    shape = page.new_shape()
    used = set()
    rotation = page.rotation
    derotate = page.derotation_matrix
    center = (page_box.tl + page_box.br) / 2
    restore_skew = pdf.Matrix(angle)
    glyph_skew = pdf.Matrix(-angle)
    for row in rows:
        height = row.box.height
        runs = list(fonts.runs(row.text))
        if measured:
            used_fonts = [fonts.resources[alias][1] for alias, _ in runs]
            ascender = max(font.ascender for font in used_fonts)
            descender = min(font.descender for font in used_fonts)
            fontsize = 0.98 * height / (ascender - descender)
            y = row.box.y0 + height * 0.01 + fontsize * ascender
        else:
            fontsize = min(28, height * 0.76)
            y = row.box.y1 - height * 0.12
        widths = [
            fonts.resources[alias][1].text_length(chunk, fontsize=fontsize)
            for alias, chunk in runs
        ]
        natural = max(0.05, sum(widths))
        width = row.box.width if measured else min(
            natural * 2, max(row.box.width, min(page_box.width - 8, natural * 0.50)),
        )
        if not measured and natural * 0.50 > width:
            shrink = width / (natural * 0.50)
            fontsize *= shrink
            natural *= shrink
            widths = [segment * shrink for segment in widths]
        scale = width / natural
        stretch = (pdf.Matrix(1, scale) if rotation in {90, 270} else pdf.Matrix(scale, 1)) * glyph_skew
        x = row.box.x0 if measured else max(
            page_box.x0 + 3, min(row.box.x0, page_box.x1 - width - 3),
        )
        for (alias, chunk), run_width in zip(runs, widths):
            if alias not in used:
                fonts.install(page, alias)
                used.add(alias)
            # Fit and order the text on the displayed page. Shape coordinates
            # are unrotated; compensating the page's rotation keeps characters
            # horizontal when the reader follows its /Rotate entry.
            origin = ((pdf.Point(x, y) - center) * restore_skew + center) * derotate
            lines = shape.insert_text(
                origin, chunk, fontsize=fontsize, fontname=alias,
                render_mode=3, rotate=rotation, morph=(origin, stretch),
            )
            if lines != 1:
                raise ValueError(f"Could not insert text on PDF page {page.number + 1}")
            x += run_width * scale
    shape.commit(overlay=True)


def add_navigation(doc, links, edits, outline_rows):
    initial_outline = doc.get_toc(simple=False)
    if outline_rows and initial_outline:
        raise ValueError("An outline already exists. Use bookmarks to edit its existing entries.")
    if outline_rows:
        previous_level = 0
        for item in outline_rows:
            if not isinstance(item, list) or len(item) != 3:
                raise ValueError("Outline items must contain level, title, and one-based physical page.")
            level, title, target = item
            if (type(level) is not int or not 1 <= level <= previous_level + 1
                    or not isinstance(title, str) or not title.strip()
                    or type(target) is not int or not 1 <= target <= len(doc)):
                raise ValueError(f"Invalid outline item: {item!r}")
            previous_level = level
        doc.set_toc(outline_rows)
        initial_outline = doc.get_toc(simple=False)
    seen = set()
    for edit in edits:
        index = edit["index"]
        if type(index) is not int or not 1 <= index <= len(initial_outline) or index in seen:
            raise ValueError(f"Invalid or duplicate one-based bookmark index {index}")
        seen.add(index)
        target = edit.get("target_page")
        if target is None:
            doc.set_toc_item(index - 1, title=edit["title"])
        else:
            if type(target) is not int or not 1 <= target <= len(doc):
                raise ValueError(f"Invalid bookmark destination {target}")
            original = initial_outline[index - 1]
            doc.set_toc_item(
                index - 1, title=edit.get("title", original[1]), kind=pdf.LINK_GOTO,
                pno=target, to=pdf.Point(0, 0),
            )
    expected = {}
    for item in links:
        number, target = item["source_page"], item["target_page"]
        if any(type(x) is not int or not 1 <= x <= len(doc) for x in (number, target)):
            raise ValueError(f"Invalid link {number} -> {target}")
        page = doc[number - 1]
        box = pdf.Rect(*item["bbox"])
        page_box = page.rect * page.derotation_matrix
        if not valid_box(box, page_box):
            raise ValueError(f"Invalid link rectangle on page {number}: {box}")
        page.insert_link({"kind": pdf.LINK_GOTO, "from": box, "page": target - 1})
        expected.setdefault(number, []).append((box * page.rotation_matrix, target))
    return doc.get_toc(simple=False), expected


def combine_links(doc, supplied, discovered):
    occupied = {}
    source_links = {}
    for link in supplied:
        occupied.setdefault(link["source_page"], []).append(pdf.Rect(link["bbox"]))
    accepted = []
    for link in discovered:
        number = link["source_page"]
        if number not in occupied:
            occupied[number] = []
        box = pdf.Rect(link["bbox"])
        if any((box & other).get_area() > .15 * min(box.get_area(), other.get_area())
               for other in occupied[number]):
            continue
        if number not in source_links:
            page = doc[number - 1]
            source_links[number] = [item["from"] * page.derotation_matrix for item in page.get_links()]
        if any((box & existing).get_area() > .15 * box.get_area() for existing in source_links[number]):
            continue
        occupied[number].append(box)
        accepted.append(link)
    return [*supplied, *accepted]


def images(page):
    return [(im[2:9], sha256(page.parent.xref_stream_raw(im[0])).digest()) for im in page.get_images()]


def simple_value(value):
    if isinstance(value, (pdf.Point, pdf.Rect)):
        return tuple(round(v, 4) for v in value)
    if isinstance(value, (list, tuple)):
        return tuple(simple_value(v) for v in value)
    return value


def link_key(link):
    return tuple(sorted(
        (key, simple_value(value)) for key, value in link.items() if key not in {"xref", "id"}
    ))


def outline_keys(outline):
    return [
        (tuple(row[:3]), tuple(sorted(
            (key, simple_value(value)) for key, value in row[3].items() if key != "xref"
        ))) for row in outline
    ]


def verify_measured_geometry(page, rows, box, angle):
    expected = [(char, row.box) for row in rows for char in row.text if not char.isspace()]
    if not expected:
        return
    visible_geometry = page.get_text("rawdict", flags=pdf.TEXTFLAGS_TEXT, sort=False)
    chars = [
        (char["c"], pdf.Rect(char["bbox"]))
        for block in visible_geometry["blocks"]
        for line in block.get("lines", [])
        for span in line["spans"]
        for char in span["chars"]
        if not char["c"].isspace()
    ][-len(expected):]
    if len(chars) != len(expected):
        raise ValueError(f"Could not verify measured selection positions on page {page.number + 1}")
    center = (box.tl + box.br) / 2
    deskew = pdf.Matrix(-angle)
    for (found, actual), (char, measured) in zip(chars, expected):
        point = ((actual.tl + actual.br) / 2) * page.rotation_matrix
        point = (point - center) * deskew + center
        if found != char or point not in measured + (-0.5, -0.5, 0.5, 0.5):
            raise ValueError(f"Selection is outside its measured position on page {page.number + 1}")


def verify(source, output, text_by_page, outline, added_links, measured_by_page, *, removed_links=None):
    removed_links = removed_links or {}
    with pdf.open(source) as original, pdf.open(output) as result:
        if (
            len(original) != len(result) or original.get_page_labels() != result.get_page_labels()
            or outline_keys(result.get_toc(simple=False)) != outline_keys(outline)
        ):
            raise ValueError("Page count, page labels or bookmarks changed unexpectedly")
        for i, page in enumerate(result):
            old = original[i]
            if old.rect != page.rect or old.rotation != page.rotation:
                raise ValueError(f"PDF dimensions or rotation changed on page {i + 1}")
            if images(old) != images(page):
                raise ValueError(f"PDF image stream changed on page {i + 1}")
            if old.get_pixmap(alpha=False).digest != page.get_pixmap(alpha=False).digest:
                raise ValueError(f"Visible PDF raster changed on page {i + 1}")
            if compact(page.get_text(sort=False)) != text_by_page[i + 1]:
                raise ValueError(f"Selectable text lost or changed on page {i + 1}")
            if i + 1 in measured_by_page:
                verify_measured_geometry(page, *measured_by_page[i + 1])
            old_links = Counter(link_key(link) for link in old.get_links())
            for key in removed_links.get(i + 1, ()):
                if old_links[key] <= 0:
                    raise ValueError(f"Replacement link was absent from the source on page {i + 1}")
                old_links[key] -= 1
            current_links = list(page.get_links())
            remaining = Counter(link_key(link) for link in current_links)
            if any(remaining[key] < count for key, count in old_links.items()):
                raise ValueError(f"An existing link was changed on page {i + 1}")
            for box, target in added_links.get(i + 1, []):
                found = next((link for link in current_links if link["kind"] == pdf.LINK_GOTO
                    and link.get("page") == target - 1
                    and remaining[link_key(link)] > old_links[link_key(link)]
                    and (link["from"] & box).get_area() >= 0.97 * box.get_area()), None)
                if found is None:
                    raise ValueError(f"An added link on page {i + 1} failed round trip")
                remaining[link_key(found)] -= 1
            if remaining != old_links:
                raise ValueError(f"Unexpected link set on page {i + 1}")


def stage_path(destination):
    fd, path = tempfile.mkstemp(prefix=".pdf-export-", suffix=destination.suffix, dir=destination.parent)
    os.close(fd)
    return Path(path)


def publish(staged):
    # Reserve new file identities so a concurrent creator cannot be overwritten.
    published = []
    try:
        for temporary, destination in staged:
            identity = temporary.stat()
            if os.name == "nt":
                # Windows rename atomically rejects an existing destination.
                os.rename(temporary, destination)
            else:
                os.link(temporary, destination)
            published.append((identity, destination))
    except OSError:
        for identity, destination in reversed(published):
            if destination.exists() and os.path.samestat(identity, destination.stat()):
                destination.unlink()
        raise


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, help="Approved pages, or optional navigation with --results-dir")
    parser.add_argument("--results-dir", type=Path, help="Approved pNNNN.json results")
    parser.add_argument("--layout-dir", type=Path, help="Optional prepare_pdf page_layout directory")
    parser.add_argument("--accept-ok", action="store_true", help="Caller has accepted the runner's successful results")
    parser.add_argument("--font", type=Path, action="append", default=[], help="Repeat for font fallbacks")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--markdown", type=Path, help="Optional extracted text companion")
    geometry = parser.add_mutually_exclusive_group()
    geometry.add_argument("--strict-geometry", action="store_true",
                          help="Overlay only approved text with measured positions (default)")
    geometry.add_argument("--approximate-geometry", dest="strict_geometry", action="store_false",
                          help="Use approximate line placement for new text layers")
    parser.set_defaults(strict_geometry=True)
    parser.add_argument("--no-overlay", action="store_true", help="Export navigation without adding selectable text")
    parser.add_argument("--no-auto-navigation", action="store_true",
                        help="Use only navigation provided in the source or manifest")
    args = parser.parse_args()
    if not (args.manifest or args.results_dir or args.no_overlay):
        parser.error("Supply --manifest or --results-dir, or use --no-overlay for navigation only")
    if args.accept_ok and not args.results_dir:
        parser.error("--accept-ok applies to --results-dir")
    if args.layout_dir and not (args.results_dir or args.no_overlay):
        parser.error("--layout-dir applies to --results-dir or --no-overlay")
    source, output = args.source.resolve(), args.output.resolve()
    companion = args.markdown.resolve() if args.markdown else None
    destinations = [output] + ([companion] if companion else [])
    if source in destinations or len(set(destinations)) != len(destinations):
        raise ValueError("Source, PDF and optional Markdown paths must be distinct")
    for dest in destinations:
        if dest.exists():
            raise FileExistsError(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)

    entries, manual_links, bookmarks, manual_outline = load_pages(args)
    with pdf.open(source) as doc:
        expected = set(range(1, len(doc) + 1))
        if args.no_overlay:
            for page in doc:
                number = page.number + 1
                entry = entries.setdefault(number, {"page": number, "text": page.get_text(sort=False)})
                if args.layout_dir and not entry.get("evidence"):
                    entry.update(load_evidence(args.layout_dir, number))
        if set(entries) != expected:
            raise ValueError(
                f"Page manifest does not cover the source exactly. "
                f"Missing: {sorted(expected - set(entries))[:20]}; "
                f"unexpected: {sorted(set(entries) - expected)[:20]}"
            )
        outline_rows, discovered_links, nav_report = ([], [], {})
        if not args.no_auto_navigation:
            outline_rows, discovered_links, nav_report = plan_navigation(
                doc, entries, find_outline=not manual_outline and not bookmarks and not doc.get_toc(),
            )
        links = combine_links(doc, manual_links, discovered_links)
        new_outline = manual_outline or outline_rows
        overlays = {}
        measured_by_page = {}
        search_expected = {}
        geometry_partial_pages = []
        for page in doc:
            number = page.number + 1
            entry = entries[number]
            existing = compact(page.get_text(sort=False))
            search_expected[number] = existing
            approved = reading_text(entry["text"])
            if not args.no_overlay and approved and entry.get("overlay", not existing):
                box = page.rect
                matrix = None if entry.get("evidence_displayed") else page.rotation_matrix
                measured = args.strict_geometry or "placements" in entry
                angle = 0.0
                if "placements" in entry:
                    rows = approved_placements(approved, entry["placements"], box, page.rotation_matrix)
                elif args.strict_geometry:
                    from layout_alignment import aligned_words

                    angle = entry.get("evidence_angle", 0.0)
                    scan = None if angle else lambda clip: scan_region(page, clip)
                    measured_words = aligned_words(approved, entry.get("evidence", []), box, matrix, scan=scan)
                    rows = list(reading_boxes(measured_words, box))
                else:
                    rows = aligned_rows(
                        approved, evidence_rows(entry.get("evidence", []), box, matrix), box,
                    )
                placed = "".join(row.text for row in rows)
                if compact(placed) != compact(approved):
                    if not measured:
                        raise ValueError(f"Text placement lost characters on PDF page {number}")
                    geometry_partial_pages.append(number)
                if rows:
                    overlays[number] = rows, box, measured, angle
                    if measured:
                        measured_by_page[number] = rows, box, angle
                    search_expected[number] += compact(placed)
        fonts = OverlayFonts(args.font, [
            row.text for rows, _, _, _ in overlays.values() for row in rows
        ])
        for number, (rows, box, measured, angle) in overlays.items():
            place_text(doc[number - 1], box, rows, fonts, measured=measured, angle=angle)
        outline, new_links = add_navigation(doc, links, bookmarks, new_outline)
        staged = [(stage_path(destination), destination) for destination in destinations]
        try:
            temporary_pdf = staged[0][0]
            doc.save(temporary_pdf, garbage=3)
            verify(source, temporary_pdf, search_expected, outline, new_links, measured_by_page)
            if companion:
                with staged[1][0].open("w", encoding="utf-8", newline="\n") as f:
                    for page in sorted(entries):
                        entry = entries[page]
                        f.write(f"<!-- PDF page {page} -->\n\n{entry.get('markdown', entry['text']).strip()}\n\n")
            publish(staged)
        finally:
            for temporary, _ in staged:
                temporary.unlink(missing_ok=True)

    print(json.dumps({
        "verified_pages": len(entries),
        "text_overlays": len(overlays),
        "bookmark_count": len(outline),
        "links_added": len(links),
        "auto_navigation": {
            **nav_report,
            "bookmarks_added": len(outline_rows),
            "links_added": len(links) - len(manual_links),
        },
        "geometry_partial_pages": geometry_partial_pages,
        "pdf": str(output),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
