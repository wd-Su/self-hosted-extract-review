"""Place reviewed PDF text only where the source supplies word or ink geometry."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
from math import isfinite
import re
from statistics import median
import unicodedata

import pymupdf as pdf


FORMULA = re.compile(
    r"(?<!\\)\$\$.*?(?<!\\)\$\$|\\\[.*?\\\]|\\\(.*?\\\)"
    r"|(?<![\\$])\$(?!\$)[^\n$]*?(?<!\\)\$(?!\$)"
    r"|\\begin\s*\{(equation\*?|align\*?|gather\*?|multline\*?|displaymath)\}.*?"
    r"\\end\s*\{\1\}",
    re.S,
)
INLINE_GLYPHS = dict(zip(
    ("alpha", "beta", "gamma", "delta", "epsilon", "theta", "lambda", "mu", "nu",
     "pi", "rho", "sigma", "tau", "phi", "chi", "psi", "omega", "Gamma",
     "Delta", "Theta", "Lambda", "Pi", "Sigma", "Phi", "Psi", "Omega"),
    "αβγδεθλμνπρστφχψωΓΔΘΛΠΣΦΨΩ",
))


@dataclass
class Word:
    text: str
    box: pdf.Rect


@dataclass
class Match:
    start: int
    end: int


def visible_text(text):
    def inline(match):
        formula = match[0]
        if formula.startswith("\\("):
            term = formula[2:-2].strip()
        elif formula.startswith("$") and not formula.startswith("$$"):
            term = formula[1:-1].strip()
        else:
            return "\ufffc"
        if re.fullmatch(r"[a-zA-Z0-9]", term):
            return term
        if term.startswith("\\"):
            return INLINE_GLYPHS.get(term[1:], "\ufffc")
        return "\ufffc"

    text = FORMULA.sub(inline, text)
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    text = re.sub(r"(?m)^[ \t]*(?:#{1,6}[ \t]+|>[ \t]*|[\x60~]{3,}[^\n]*$)", "", text)
    text = re.sub(r"(?m)^[ |:\-]+(?:\|[ |:\-]+)+$", "", text)
    return "\n".join(
        line.replace("|", " ") if line.lstrip().startswith("|") else line
        for line in text.splitlines()
    )


def fold(glyph):
    normalized = unicodedata.normalize("NFKC", glyph).casefold()
    return normalized if len(normalized) == 1 else glyph


class Review:
    def __init__(self, text):
        self.text = visible_text(text)
        self.offsets = [i for i, glyph in enumerate(self.text) if not glyph.isspace()]
        self.visual = "".join(self.text[i] for i in self.offsets)
        self.key = "".join(map(fold, self.visual))
        self.anchors = defaultdict(list)
        for i in range(len(self.key) - 2):
            anchor = self.key[i:i + 3]
            if "\ufffc" not in anchor and any(glyph.isalnum() for glyph in anchor):
                self.anchors[anchor].append(i)

    def locate(self, source, *, whole_row=False):
        meaningful = sum(glyph.isalnum() for glyph in source)
        if meaningful < 3:
            return None
        first = self.key.find(source)
        if first >= 0 and self.key.find(source, first + 1) < 0:
            return Match(first, first + len(source))
        if meaningful < 6:
            return None

        # Exact anchors on both sides vote even when a small OCR omission moves
        # their relative offsets by several characters.
        votes = Counter()
        for i in range(len(source) - 2):
            positions = self.anchors.get(source[i:i + 3], ())
            if len(positions) <= 64:
                votes.update(position - i for position in positions)
        pad = min(22, max(7, len(source) // 5))
        candidates = {}
        for offset, _ in votes.most_common(5):
            lo = max(0, offset - pad)
            hi = min(len(self.key), offset + len(source) + pad)
            matcher = SequenceMatcher(None, source, self.key[lo:hi], autojunk=False)
            blocks = [block for block in matcher.get_matching_blocks() if block.size >= 3]
            if not blocks:
                continue
            first_block, last_block = blocks[0], blocks[-1]
            start = max(0, lo + first_block.b - first_block.a)
            end = min(len(self.key), lo + last_block.b + len(source) - last_block.a)
            hits = sum(block.size for block in blocks)
            score = hits / max(len(source), end - start)
            if hits >= 6 and score >= (0.86 if whole_row else 0.68):
                candidates[start, end] = score
        if not candidates:
            return None
        ranked = sorted(candidates, key=candidates.get, reverse=True)
        a, b = ranked[0]
        if any(
            abs(left - a) > max(3, len(source) // 3) and candidates[left, right] >= candidates[a, b] - 0.03
            for left, right in ranked[1:]
        ):
            return None
        return Match(a, b)

    def single_line(self, match):
        return "\n" not in self.text[self.offsets[match.start]:self.offsets[match.end - 1] + 1]

    def exact_runs(self, words, occupied):
        """Keep exact local runs when a complete printed line could not be matched."""
        keys = ["".join(map(fold, word.text)) for word in words]
        options = defaultdict(set)
        for start in range(len(words)):
            sample = ""
            for end in range(start, min(start + 8, len(words))):
                sample += keys[end]
                if sum(glyph.isalpha() for glyph in sample) < 4:
                    continue
                position = self.key.find(sample)
                if position < 0:
                    break
                if self.key.find(sample, position + 1) >= 0:
                    continue
                for i in range(start, end + 1):
                    if tuple(words[i].box) not in occupied:
                        options[i].add(position)
                    position += len(keys[i])
        for i, positions in options.items():
            if len(positions) == 1:
                position = next(iter(positions))
                value = self.visual[position:position + len(keys[i])]
                yield position, value, words[i].box


def measured_lines(lines, page_box, to_display):
    fragments = []
    for line in lines:
        words = []
        for record in line.get("words", ()):
            box = pdf.Rect(record["bbox"])
            if to_display is not None:
                box = box * to_display
            if (not box.is_valid or box.is_empty or box.is_infinite
                    or not all(isfinite(value) for value in box) or box not in page_box):
                raise ValueError(f"Invalid evidence rectangle {box}, expected within {page_box}")
            text = "".join(record["text"].split())
            if text:
                words.append(Word(text, box))
        if not words:
            continue
        words.sort(key=lambda word: word.box.x0)
        height = median(word.box.height for word in words)
        center = median((word.box.y0 + word.box.y1) / 2 for word in words)
        fragments.append((center, height, min(w.box.x0 for w in words),
                          max(w.box.x1 for w in words), words))
    if not fragments:
        return []
    typical_height = median(fragment[1] for fragment in fragments)
    rows = []
    for center, height, left, right, words in sorted(fragments, key=lambda row: (row[0], row[2])):
        candidates = [
            row for row in rows[-6:]
            if abs(center - row[0]) <= min(typical_height * 0.37, max(height, row[1]) * 0.4)
            and all(right <= x0 + 0.3 or left >= x1 - 0.3 for x0, x1, _ in row[2])
        ]
        if candidates:
            row = min(candidates, key=lambda item: abs(center - item[0]))
            row[2].append((left, right, words))
        else:
            rows.append((center, height, [(left, right, words)]))
    return [[words for _, _, words in sorted(parts, key=lambda part: part[0])] for _, _, parts in rows]


def recover_gap(value, words, boundary, scan):
    """Measure an isolated printed glyph or an ASCII word between matched neighbors."""
    single = len(value) == 1 and value.isalnum()
    ascii_word = re.fullmatch(r"[A-Za-z]{2,12}", value) is not None
    if not (single or ascii_word):
        return None
    local = [word.box for word in words[max(0, boundary - 5):boundary + 5]]
    typical = median(box.height for box in local)
    left, right = words[boundary - 1].box, words[boundary].box
    gap = right.x0 - left.x1
    max_gap = 1.8 if single else max(2, len(value) * 0.9)
    min_gap = 0.37 if single else len(value) * 0.26
    if not typical * min_gap <= gap <= typical * max_gap:
        return None
    body = [box for box in local if box.height >= typical * 0.72]
    top = median(box.y0 for box in body)
    bottom = median(box.y1 for box in body)
    if abs((left.y0 + left.y1) / 2 - (right.y0 + right.y1) / 2) > typical * 0.67:
        return None
    clip = pdf.Rect(left.x1 + typical * 0.06, top - typical * 0.08,
                    right.x0 - typical * 0.06, bottom + typical * 0.08)
    sampled = scan(clip)
    if sampled is None:
        return None
    if isinstance(sampled, tuple):
        pixmap, scale = sampled
        sx = sy = scale
        ox, oy = pixmap.x / sx, pixmap.y / sy
    else:
        pixmap = sampled
        sx, sy = pixmap.width / clip.width, pixmap.height / clip.height
        ox, oy = clip.x0, clip.y0
    if pixmap.n != 1 or pixmap.width < 5 or pixmap.height < 6:
        return None
    dark = memoryview(pixmap.samples)
    hits_x = [0] * pixmap.width
    hits_y = [0] * pixmap.height
    threshold = 170 if ascii_word else 145
    stride = pixmap.stride
    for y in range(pixmap.height):
        for x in range(pixmap.width):
            if dark[y * stride + x] < threshold:
                hits_x[x] += 1
                hits_y[y] += 1
    columns = [i for i, hits in enumerate(hits_x) if hits >= max(2, pixmap.height * 0.07)]
    rows = [i for i, hits in enumerate(hits_y) if hits >= max(2, pixmap.width * 0.045)]
    if not columns or not rows:
        return None
    x0, x1, y0, y1 = columns[0], columns[-1] + 1, rows[0], rows[-1] + 1
    width, height = (x1 - x0) / sx, (y1 - y0) / sy
    fill = sum(hits_y[y0:y1]) / ((x1 - x0) * (y1 - y0))
    if (x0 == 0 or x1 == pixmap.width or y0 == 0 or y1 == pixmap.height
            or not typical * 0.46 <= height <= typical * 1.12 or not 0.09 <= fill <= 0.67):
        return None
    if single:
        if not typical * 0.22 <= width <= typical * 1.35:
            return None
    else:
        split = max(1, round(typical * sx * 0.10))
        components = 1 + sum(b - a > split for a, b in zip(columns, columns[1:]))
        if components != len(value) or not typical * len(value) * 0.28 <= width <= typical * len(value) * 0.86:
            return None
    return pdf.Rect(ox + x0 / sx, oy + y0 / sy, ox + x1 / sx, oy + y1 / sy)


def joined_glyph(words, deleted, retained):
    fragment, neighbor = words[deleted], words[retained]
    if (len(fragment.text) != 1 or len(neighbor.text) != 1
            or fold(fragment.text) != fold(neighbor.text)
            or unicodedata.east_asian_width(fragment.text) not in {"W", "F"}):
        return None
    begin, end = min(deleted, retained), max(deleted, retained)
    local = [word.box.width for i, word in enumerate(words)
             if max(0, begin - 4) <= i <= end + 4 and i not in (deleted, retained)
             and len(word.text) == 1 and word.text.isalnum()]
    if len(local) < 3:
        return None
    typical = median(local)
    left, right = words[begin].box, words[end].box
    full = left | right
    gap = right.x0 - left.x1
    difference = abs((left.y0 + left.y1) - (right.y0 + right.y1)) / 2
    if (min(left.width, right.width) <= typical * 0.45 and full.width <= typical * 1.28
            and -typical * 0.2 <= gap <= typical * 0.27 and difference <= typical * 0.24):
        return full
    return None


def project(review, words, source, match, scan):
    target = review.key[match.start:match.end]
    approved = review.visual[match.start:match.end]
    offsets = [0]
    for word in words:
        offsets.append(offsets[-1] + len(word.text))
    boundary = {offset: i for i, offset in enumerate(offsets)}
    result = [""] * len(source)
    positions = [-1] * len(source)
    additions = {}
    deletions = []
    differences = SequenceMatcher(None, source, target, autojunk=False).get_opcodes()
    for i, (operation, a, b, c, d) in enumerate(differences):
        value = approved[c:d]
        if operation == "equal":
            result[a:b] = value
            positions[a:b] = range(match.start + c, match.start + d)
            continue
        before = differences[i - 1] if i else None
        after = differences[i + 1] if i + 1 < len(differences) else None
        left = before[2] - before[1] if before and before[0] == "equal" else 0
        right = after[2] - after[1] if after and after[0] == "equal" else 0
        if (operation == "replace" and b - a == d - c <= 2 and "\ufffc" not in value
                and all(x.isalnum() == y.isalnum() for x, y in zip(source[a:b], value))
                and (min(left, right) >= 2 and left + right >= 7
                     or a == 0 and right >= 9 or b == len(source) and left >= 9)):
            result[a:b] = value
            positions[a:b] = range(match.start + c, match.start + d)
        if operation == "delete" and b - a == 1 and min(left, right) >= 2 and a in boundary:
            deletions.append(a)
        if operation == "insert" and scan is not None and min(left, right) >= 3 and left + right >= 9:
            word_index = boundary.get(a, 0)
            if not 0 < word_index < len(words):
                continue
            first = review.offsets[match.start + c]
            stop = review.offsets[match.start + d - 1] + 1
            if review.text[first:stop] != value:
                continue
            box = recover_gap(value, words, word_index, scan)
            if box:
                additions[word_index] = (match.start + c, value, box)
    placed = []
    claimed = set()
    merges = {}
    for offset in deletions:
        deleted = boundary[offset]
        for retained in (deleted - 1, deleted + 1):
            if not 0 <= retained < len(words) or positions[offsets[retained]] < 0:
                continue
            joined = joined_glyph(words, deleted, retained)
            if joined is not None:
                merges[retained] = joined
                claimed.add(tuple(words[deleted].box))
                break
    for i, word in enumerate(words):
        if i in additions:
            placed.append(additions[i])
        approved_letters = result[offsets[i]:offsets[i + 1]]
        if all(approved_letters):
            placed.append((positions[offsets[i]], "".join(approved_letters), merges.get(i, word.box)))
            claimed.add(tuple(word.box))
    return placed, claimed


def aligned_words(text, lines, page_box, to_display, *, scan=None):
    """Return reviewed (text, displayed point box) pairs in evidenced reading order.

    Evidence uses the existing per-line words list with text and bbox keys.
    Optional scan(clip) supplies a grayscale Pixmap or (Pixmap, scale) in
    displayed coordinates for locally recovering a missing glyph or word.
    """
    review = Review(text)
    placements = []
    occupied = set()

    def align(words, *, whole_row=False):
        source = "".join(fold(glyph) for word in words for glyph in word.text)
        match = review.locate(source, whole_row=whole_row)
        if match is None or whole_row and not review.single_line(match):
            return False
        segments, claimed = project(review, words, source, match, scan)
        if whole_row and len(segments) < len(words) * 0.88:
            return False
        placements.extend(segments)
        occupied.update(claimed)
        return bool(segments)

    rows = measured_lines(lines, page_box, to_display)
    for parts in rows:
        if len(parts) > 1 and align([word for part in parts for word in part], whole_row=True):
            continue
        for words in parts:
            align(words)
    for parts in rows:
        for words in parts:
            placements.extend(review.exact_runs(words, occupied))
    return [(value, box) for _, value, box in sorted(placements, key=lambda item: item[0])]

