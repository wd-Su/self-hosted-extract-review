#!/usr/bin/env python3
"""Convert scanned/image PDFs into lossless dual-layer searchable PDFs using RapidOCR."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import ctypes
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
import json
from math import isfinite
import os
from pathlib import Path
import re
import sys
import tempfile
import time
import unicodedata
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


def _preload_windows_vcruntime() -> None:
    """Prevent Anaconda's older msvcp140.dll from breaking newer onnxruntime builds."""
    if os.name != "nt":
        return
    sys32 = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
    for dll_name in ("msvcp140.dll", "vcruntime140_1.dll"):
        dll_path = sys32 / dll_name
        if dll_path.is_file():
            try:
                ctypes.WinDLL(str(dll_path))
            except OSError:
                pass


_preload_windows_vcruntime()

import numpy as np
import pymupdf as pdf
from fontTools import subset
from fontTools.ttLib import TTFont
from rapidocr import LangDet, LangRec, ModelType, OCRVersion, RapidOCR

from export_pdf import outline_keys


@dataclass
class TextLine:
    text: str
    bbox: Tuple[float, float, float, float]  # (x0, y0, x1, y1) in displayed PDF coords
    score: float


DEFAULT_FONT_CANDIDATES: Tuple[str, ...] = (
    # Windows CJK + broad Unicode fallback
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\simsun.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\Deng.ttf",
    r"C:\Windows\Fonts\ARIALUNI.ttf",
    r"C:\Windows\Fonts\segoeui.ttf",
    r"C:\Windows\Fonts\seguisym.ttf",
    r"C:\Windows\Fonts\arial.ttf",
    r"C:\Windows\Fonts\YuGothM.ttc",
    r"C:\Windows\Fonts\malgun.ttf",
    # macOS
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/Supplemental/Songti.ttc",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    # Linux
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)

# Worker globals for ProcessPoolExecutor (Windows spawn-safe)
_WORKER_ENGINE: Optional[RapidOCR] = None
_WORKER_DOC: Optional[pdf.Document] = None
_WORKER_DPI: int = 200
_WORKER_MIN_SCORE: float = 0.5


def compact_text(text: str) -> str:
    return "".join(ch for ch in text if not ch.isspace())


def format_eta(seconds: float) -> str:
    secs = max(0, int(round(seconds)))
    h, rem = divmod(secs, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h{m:02d}m{s:02d}s"
    if m:
        return f"{m}m{s:02d}s"
    return f"{s}s"


def parse_page_ranges(spec: Optional[str], total_pages: int) -> List[int]:
    """Parse 1-based page range string like '1-3,5,8-10' into sorted 0-based indices."""
    if not spec:
        return list(range(total_pages))
    selected = set()
    for part in spec.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            start_s, end_s = token.split("-", 1)
            start = int(start_s.strip()) if start_s.strip() else 1
            end = int(end_s.strip()) if end_s.strip() else total_pages
            if start < 1 or end < start or end > total_pages:
                raise ValueError(
                    f"Page range '{token}' is out of bounds for {total_pages}-page PDF"
                )
            selected.update(range(start - 1, end))
        else:
            page_num = int(token)
            if page_num < 1 or page_num > total_pages:
                raise ValueError(
                    f"Page {page_num} is out of bounds for {total_pages}-page PDF"
                )
            selected.add(page_num - 1)
    if not selected:
        raise ValueError(f"No pages selected from specification: {spec!r}")
    return sorted(selected)


def discover_fonts(user_fonts: Sequence[Path]) -> List[Path]:
    found: List[Path] = []
    seen = set()
    for candidate in [*user_fonts, *(Path(p) for p in DEFAULT_FONT_CANDIDATES)]:
        resolved = candidate.expanduser()
        key = str(resolved).lower()
        if key not in seen and resolved.is_file():
            found.append(resolved)
            seen.add(key)
    if not found:
        raise FileNotFoundError(
            "No usable TrueType/OpenType fonts found. Pass --font /path/to/cjk-font.ttf"
        )
    return found


class OverlayFonts:
    """Subsets system fonts to only the OCR'd characters for small, portable PDFs."""

    def __init__(self, paths: Sequence[Path], texts: Iterable[str]):
        raw_chars = {ord(ch) for text in texts for ch in text if not ch.isspace()}
        if raw_chars:
            raw_chars.add(32)

        self.resources: dict[str, Tuple[bytes, pdf.Font]] = {}
        self.chars: dict[str, str] = {}
        self.installed: set[int] = set()
        self.missing_chars: set[int] = set()

        sources: List[Tuple[Path, dict[int, str]]] = []
        for path in paths:
            try:
                font = TTFont(path, fontNumber=0)
            except Exception:
                continue
            try:
                cmap = font.getBestCmap()
                if cmap:
                    sources.append((path, cmap))
            finally:
                font.close()

        if not sources:
            raise ValueError("None of the candidate font files could be loaded by fontTools")

        remaining = set(raw_chars)
        while remaining:
            before = len(remaining)
            for path, cmap in sources:
                glyphs: dict[str, int] = {}
                for codepoint in sorted(remaining.intersection(cmap)):
                    glyphs.setdefault(cmap[codepoint], codepoint)
                selected = set(glyphs.values())
                if not selected:
                    continue
                with TTFont(path, fontNumber=0) as font:
                    options = subset.Options(retain_gids=True)
                    options.drop_tables += ["GSUB", "GPOS", "GDEF", "meta", "MERG"]
                    subsetter = subset.Subsetter(options=options)
                    subsetter.populate(unicodes=selected)
                    subsetter.subset(font)
                    buffer = BytesIO()
                    font.save(buffer)
                blob = buffer.getvalue()
                alias = f"OcrText{len(self.resources)}"
                self.resources[alias] = (blob, pdf.Font(fontbuffer=blob))
                for cp in selected:
                    self.chars[chr(cp)] = alias
                remaining.difference_update(selected)
            if len(remaining) == before:
                self.missing_chars = remaining
                break

    def sanitize(self, text: str) -> str:
        """Keep only characters covered by loaded fonts (with NFKC fallback)."""
        out: List[str] = []
        for ch in text:
            if ch.isspace():
                if " " in self.chars:
                    out.append(" ")
                continue
            if ch in self.chars:
                out.append(ch)
                continue
            norm = unicodedata.normalize("NFKC", ch)
            for nch in norm:
                if nch.isspace() and " " in self.chars:
                    out.append(" ")
                elif nch in self.chars:
                    out.append(nch)
        return "".join(out)

    def runs(self, text: str) -> Iterable[Tuple[str, str]]:
        active: Optional[str] = None
        buf: List[str] = []
        for ch in text:
            ch = " " if ch.isspace() else ch
            alias = self.chars.get(ch)
            if alias is None:
                continue
            if buf and alias != active:
                yield active, "".join(buf)  # type: ignore[misc]
                buf = []
            buf.append(ch)
            active = alias
        if buf and active is not None:
            yield active, "".join(buf)

    def install(self, page: pdf.Page, alias: str) -> None:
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
        pattern = re.compile(
            rb"^(<[0-9A-Fa-f]{4}>)( <[0-9A-Fa-f]{4}>)? <([0-9A-Fa-f]{5,6})>$", re.M
        )

        def utf16(point: int) -> bytes:
            return b"<" + chr(point).encode("utf-16-be").hex().encode("ascii") + b">"

        def replace(match: re.Match[bytes]) -> bytes:
            scalar = int(match[3], 16)
            if match[2] is None:
                return match[1] + b" " + utf16(scalar)
            count = (
                int(match[2].strip()[1:-1], 16)
                - int(match[1][1:-1], 16)
                + 1
            )
            return (
                match[1]
                + match[2]
                + b" ["
                + b" ".join(utf16(scalar + i) for i in range(count))
                + b"]"
            )

        corrected = pattern.sub(replace, original)
        if corrected != original:
            document.update_stream(cmap, corrected)


def place_invisible_text(
    page: pdf.Page, lines: Sequence[TextLine], fonts: OverlayFonts
) -> str:
    """Embed invisible OCR text layer aligned with bounding boxes on a PDF page."""
    if not lines:
        return ""

    shape = page.new_shape()
    used_aliases: set[str] = set()
    rotation = page.rotation
    derotate = page.derotation_matrix
    page_box = page.rect
    placed_texts: List[str] = []

    for item in lines:
        clean_text = fonts.sanitize(item.text).strip()
        if not clean_text:
            continue
        box = pdf.Rect(*item.bbox) & page_box
        if box.is_empty or box.width < 0.5 or box.height < 0.5:
            continue

        runs = list(fonts.runs(clean_text))
        if not runs:
            continue

        used_fonts = [fonts.resources[alias][1] for alias, _ in runs]
        ascender = max(f.ascender for f in used_fonts)
        descender = min(f.descender for f in used_fonts)
        em_span = max(0.25, ascender - descender)
        is_vertical = box.height > box.width * 1.5 and len(clean_text) >= 2

        if is_vertical:
            text_rotate = (rotation + 90) % 360
            fontsize = max(1.0, 0.96 * box.width / em_span)
            widths = [
                fonts.resources[alias][1].text_length(chunk, fontsize=fontsize)
                for alias, chunk in runs
            ]
            natural_width = max(0.05, sum(widths))
            scale = box.height / natural_width
            if scale < 0.25 or scale > 4.0 or not isfinite(scale):
                fontsize = max(0.5, fontsize * min(max(scale, 0.05), 4.0))
                widths = [
                    fonts.resources[alias][1].text_length(chunk, fontsize=fontsize)
                    for alias, chunk in runs
                ]
                natural_width = max(0.05, sum(widths))
                scale = box.height / natural_width

            stretch = (
                pdf.Matrix(1, scale)
                if text_rotate in {90, 270}
                else pdf.Matrix(scale, 1)
            )
            x = box.x0 + box.width * 0.02 + fontsize * ascender
            y = box.y1

            for (alias, chunk), run_width in zip(runs, widths):
                if alias not in used_aliases:
                    fonts.install(page, alias)
                    used_aliases.add(alias)
                origin = pdf.Point(x, y) * derotate
                rc = shape.insert_text(
                    origin,
                    chunk,
                    fontsize=fontsize,
                    fontname=alias,
                    render_mode=3,
                    rotate=text_rotate,
                    morph=(origin, stretch),
                )
                if rc != 1:
                    raise RuntimeError(
                        f"Failed to insert vertical invisible text {chunk!r} on page {page.number + 1}"
                    )
                y -= run_width * scale
        else:
            text_rotate = rotation
            fontsize = max(1.0, 0.96 * box.height / em_span)
            widths = [
                fonts.resources[alias][1].text_length(chunk, fontsize=fontsize)
                for alias, chunk in runs
            ]
            natural_width = max(0.05, sum(widths))
            scale = box.width / natural_width
            if scale < 0.25 or scale > 4.0 or not isfinite(scale):
                fontsize = max(0.5, fontsize * min(max(scale, 0.05), 4.0))
                widths = [
                    fonts.resources[alias][1].text_length(chunk, fontsize=fontsize)
                    for alias, chunk in runs
                ]
                natural_width = max(0.05, sum(widths))
                scale = box.width / natural_width

            stretch = (
                pdf.Matrix(1, scale)
                if text_rotate in {90, 270}
                else pdf.Matrix(scale, 1)
            )
            x = box.x0
            y = box.y0 + box.height * 0.02 + fontsize * ascender

            for (alias, chunk), run_width in zip(runs, widths):
                if alias not in used_aliases:
                    fonts.install(page, alias)
                    used_aliases.add(alias)
                origin = pdf.Point(x, y) * derotate
                rc = shape.insert_text(
                    origin,
                    chunk,
                    fontsize=fontsize,
                    fontname=alias,
                    render_mode=3,
                    rotate=text_rotate,
                    morph=(origin, stretch),
                )
                if rc != 1:
                    raise RuntimeError(
                        f"Failed to insert invisible text {chunk!r} on page {page.number + 1}"
                    )
                x += run_width * scale
        placed_texts.append(clean_text)

    if placed_texts:
        shape.commit(overlay=True)
    return "\n".join(placed_texts)


def create_ocr_engine(
    ocr_version: str = "PP-OCRv6",
    model_type: str = "small",
    lang: str = "ch",
    min_score: float = 0.5,
    max_side_len: int = 3200,
    det_model: Optional[str] = None,
    rec_model: Optional[str] = None,
    cls_model: Optional[str] = None,
    model_dir: Optional[str] = None,
    use_cls: bool = True,
    intra_threads: int = -1,
    inter_threads: int = -1,
    log_level: str = "warning",
) -> RapidOCR:
    ocr_ver_enum = OCRVersion(ocr_version)
    model_type_enum = ModelType(model_type)
    det_lang_enum = (
        LangDet(lang) if lang in {e.value for e in LangDet} else LangDet.MULTI
    )
    rec_lang_enum = LangRec(lang)
    params: dict[str, object] = {
        "Global.text_score": min_score,
        "Global.max_side_len": max_side_len,
        "Global.use_cls": use_cls,
        "Global.log_level": log_level,
        "Det.ocr_version": ocr_ver_enum,
        "Det.model_type": model_type_enum,
        "Det.lang_type": det_lang_enum,
        "Rec.ocr_version": ocr_ver_enum,
        "Rec.model_type": model_type_enum,
        "Rec.lang_type": rec_lang_enum,
    }
    if intra_threads > 0:
        params["EngineConfig.onnxruntime.intra_op_num_threads"] = intra_threads
    if inter_threads > 0:
        params["EngineConfig.onnxruntime.inter_op_num_threads"] = inter_threads
    if det_model:
        params["Det.model_path"] = det_model
    if rec_model:
        params["Rec.model_path"] = rec_model
    if cls_model:
        params["Cls.model_path"] = cls_model
    if model_dir:
        params["Global.model_root_dir"] = model_dir
    return RapidOCR(params=params)


def ocr_single_page(
    engine: RapidOCR, page: pdf.Page, dpi: int, min_score: float
) -> List[TextLine]:
    pix = page.get_pixmap(dpi=dpi, colorspace=pdf.csRGB, alpha=False, annots=False)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    img_bgr = img[:, :, ::-1].copy()

    res = engine(img_bgr)
    if res is None or res.boxes is None or not res.txts:
        return []

    sx = page.rect.width / pix.width
    sy = page.rect.height / pix.height

    lines: List[TextLine] = []
    for box, text, score in zip(res.boxes, res.txts, res.scores):
        score_f = float(score)
        if score_f < min_score:
            continue
        cleaned = str(text).strip()
        if not cleaned:
            continue
        xs = [float(pt[0]) * sx for pt in box]
        ys = [float(pt[1]) * sy for pt in box]
        x0 = max(page.rect.x0, min(xs))
        y0 = max(page.rect.y0, min(ys))
        x1 = min(page.rect.x1, max(xs))
        y1 = min(page.rect.y1, max(ys))
        if x1 > x0 and y1 > y0:
            lines.append(TextLine(text=cleaned, bbox=(x0, y0, x1, y1), score=score_f))
    return lines


def _init_worker(
    pdf_path_str: str,
    engine_kwargs: Dict[str, Any],
    dpi: int,
    min_score: float,
) -> None:
    global _WORKER_ENGINE, _WORKER_DOC, _WORKER_DPI, _WORKER_MIN_SCORE
    _preload_windows_vcruntime()
    _WORKER_ENGINE = create_ocr_engine(**engine_kwargs)
    _WORKER_DOC = pdf.open(pdf_path_str)
    _WORKER_DPI = dpi
    _WORKER_MIN_SCORE = min_score


def _worker_ocr_page(
    src_idx: int,
) -> Tuple[int, List[Tuple[str, Tuple[float, float, float, float], float]], float]:
    assert _WORKER_ENGINE is not None and _WORKER_DOC is not None
    t0 = time.perf_counter()
    lines = ocr_single_page(
        _WORKER_ENGINE, _WORKER_DOC[src_idx], dpi=_WORKER_DPI, min_score=_WORKER_MIN_SCORE
    )
    dt = time.perf_counter() - t0
    serialized = [(item.text, item.bbox, item.score) for item in lines]
    return src_idx, serialized, dt


def _file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _checkpoint_fingerprint(
    source: Path, engine_kwargs: Dict[str, Any], dpi: int, min_score: float,
    engine: Optional[RapidOCR] = None,
) -> str:
    settings = {
        key: value for key, value in engine_kwargs.items()
        if key not in {"intra_threads", "inter_threads", "log_level"}
    }
    for key in ("det_model", "rec_model", "cls_model", "model_dir"):
        if settings.get(key):
            path = Path(settings[key]).expanduser().resolve()
            settings[key] = str(path)
            if key != "model_dir" and path.is_file():
                settings[key] = [str(path), _file_sha256(path)]
    if engine is not None:
        from omegaconf import OmegaConf

        settings["configured_engine"] = OmegaConf.to_container(engine.cfg, resolve=True, enum_to_str=True)
    identity = {
        "schema": 1, "source_sha256": _file_sha256(source), "rapidocr": version("rapidocr"),
        "dpi": dpi, "min_score": min_score, "settings": settings,
    }
    return sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _load_checkpoint(
    checkpoint_path: Path, fingerprint: str,
) -> Dict[int, Tuple[List[TextLine], float]]:
    cached: Dict[int, Tuple[List[TextLine], float]] = {}
    if not checkpoint_path.is_file():
        return cached
    with checkpoint_path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            try:
                rec = json.loads(raw_line)
            except json.JSONDecodeError:
                continue
            if not isinstance(rec, dict) or rec.get("fingerprint") != fingerprint:
                continue
            src_idx = rec.get("src_idx")
            if not isinstance(src_idx, int):
                continue
            lines = [
                TextLine(
                    text=str(item[0]),
                    bbox=(
                        float(item[1][0]),
                        float(item[1][1]),
                        float(item[1][2]),
                        float(item[1][3]),
                    ),
                    score=float(item[2]),
                )
                for item in rec.get("lines", [])
            ]
            cached[src_idx] = (lines, float(rec.get("elapsed_sec", 0.0)))
    return cached


def _append_checkpoint(
    checkpoint_path: Path,
    fingerprint: str,
    src_idx: int,
    lines: Sequence[TextLine],
    elapsed_sec: float,
) -> None:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "fingerprint": fingerprint,
        "src_idx": src_idx,
        "elapsed_sec": round(elapsed_sec, 3),
        "lines": [
            [item.text, [round(v, 3) for v in item.bbox], round(item.score, 4)]
            for item in lines
        ],
    }
    with checkpoint_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def _page_image_fingerprints(page: pdf.Page) -> List[Tuple[tuple, bytes]]:
    return [
        (im[2:9], sha256(page.parent.xref_stream_raw(im[0])).digest())
        for im in page.get_images()
    ]


def verify_output_pdf(
    source_path: Path,
    output_path: Path,
    source_indices: Sequence[int],
    ocr_placed_by_out_idx: dict[int, str],
    extract_only: bool,
    pixel_check_limit: int = 50,
) -> dict[str, object]:
    """Verify lossless visuals, preserved TOC/geometry, and searchable text layer."""
    with pdf.open(source_path) as src, pdf.open(output_path) as dst:
        expected_pages = len(source_indices) if extract_only else len(src)
        if len(dst) != expected_pages:
            raise ValueError(
                f"Page count mismatch: expected {expected_pages}, got {len(dst)}"
            )
        if not extract_only and outline_keys(src.get_toc(simple=False)) != outline_keys(dst.get_toc(simple=False)):
            raise ValueError("Bookmarks/TOC changed unexpectedly")

        ocr_out_indices = sorted(ocr_placed_by_out_idx.keys())
        if len(ocr_out_indices) <= pixel_check_limit:
            pixel_check_set = set(ocr_out_indices)
        else:
            # Always check first, last, and evenly spaced sample across the entire document.
            step = (len(ocr_out_indices) - 1) / max(1, pixel_check_limit - 1)
            pixel_check_set = {
                ocr_out_indices[round(i * step)] for i in range(pixel_check_limit)
            }

        checked_ocr_pages = 0
        pixel_checked_pages = 0
        total_extracted_chars = 0
        for out_idx in range(len(dst)):
            src_idx = source_indices[out_idx] if extract_only else out_idx
            old_page = src[src_idx]
            new_page = dst[out_idx]
            if old_page.rect != new_page.rect or old_page.rotation != new_page.rotation:
                raise ValueError(
                    f"Page dimensions or rotation changed on output page {out_idx + 1}"
                )
            if _page_image_fingerprints(old_page) != _page_image_fingerprints(new_page):
                raise ValueError(
                    f"Original image stream changed on output page {out_idx + 1}"
                )
            if out_idx in ocr_placed_by_out_idx:
                if out_idx in pixel_check_set:
                    old_pix = old_page.get_pixmap(dpi=72, alpha=False)
                    new_pix = new_page.get_pixmap(dpi=72, alpha=False)
                    if old_pix.digest != new_pix.digest:
                        raise ValueError(
                            f"Visible rendering altered on output page {out_idx + 1}"
                        )
                    pixel_checked_pages += 1
                extracted = compact_text(new_page.get_text("text"))
                expected = compact_text(ocr_placed_by_out_idx[out_idx])
                if expected and not extracted:
                    raise ValueError(
                        f"Text layer missing after save on output page {out_idx + 1}"
                    )
                if expected and expected not in extracted and len(extracted) < len(expected):
                    raise ValueError(
                        f"Extracted text shorter than placed text on output page {out_idx + 1}: "
                        f"{len(extracted)} < {len(expected)}"
                    )
                checked_ocr_pages += 1
                total_extracted_chars += len(extracted)

    return {
        "verified": True,
        "output_pages": expected_pages,
        "verified_ocr_pages": checked_ocr_pages,
        "pixel_verified_pages": pixel_checked_pages,
        "extracted_chars_on_ocr_pages": total_extracted_chars,
    }


def resolve_worker_count(requested_workers: int, num_pages_to_ocr: int) -> int:
    if num_pages_to_ocr <= 1:
        return 1
    cpu_count = os.cpu_count() or 4
    if requested_workers > 0:
        return min(requested_workers, num_pages_to_ocr, max(1, cpu_count))
    # Auto mode: single process for tiny jobs, up to 8 workers for larger PDFs.
    if num_pages_to_ocr <= 4:
        return 1
    return min(8, num_pages_to_ocr, max(1, cpu_count // 4))


def process_pdf(
    input_path: Path,
    output_path: Path,
    engine_kwargs: Dict[str, Any],
    font_paths: Sequence[Path],
    engine: Optional[RapidOCR] = None,
    pages_spec: Optional[str] = None,
    extract_only: bool = False,
    mode: str = "auto",
    min_existing_chars: int = 20,
    dpi: int = 200,
    min_score: float = 0.5,
    workers: int = 0,
    checkpoint: Optional[Path] = None,
    save_text: Optional[Path] = None,
    save_json: Optional[Path] = None,
    verify: bool = True,
    quiet: bool = False,
) -> dict[str, object]:
    t0 = time.perf_counter()
    source_size = input_path.stat().st_size
    if checkpoint is not None:
        checkpoint = checkpoint.resolve()
        for path in (input_path.resolve(), output_path.resolve()):
            if checkpoint == path or (checkpoint.exists() and path.exists() and checkpoint.samefile(path)):
                raise ValueError("The OCR checkpoint must be separate from the input and output PDFs.")

    with pdf.open(input_path) as src_doc:
        total_pages = len(src_doc)
        selected_indices = parse_page_ranges(pages_spec, total_pages)

        if extract_only:
            out_to_src = {i: idx for i, idx in enumerate(selected_indices)}
            src_to_out = {idx: i for i, idx in enumerate(selected_indices)}
            target_out_indices = list(range(len(selected_indices)))
        else:
            out_to_src = {i: i for i in range(total_pages)}
            src_to_out = {i: i for i in range(total_pages)}
            target_out_indices = list(selected_indices)

        # Phase 1: check existing text layer so we only OCR pages that actually need it.
        skipped_existing: Dict[int, int] = {}
        pages_needing_ocr_src: List[int] = []
        for out_idx in target_out_indices:
            src_idx = out_to_src[out_idx]
            existing_len = len(compact_text(src_doc[src_idx].get_text("text")))
            if mode == "auto" and existing_len >= min_existing_chars:
                skipped_existing[src_idx] = existing_len
            else:
                pages_needing_ocr_src.append(src_idx)

    # Load checkpoint cache if provided.
    cached_by_src: Dict[int, Tuple[List[TextLine], float]] = {}
    fingerprint = ""
    if checkpoint is not None:
        fingerprint = _checkpoint_fingerprint(input_path, engine_kwargs, dpi, min_score, engine)
        cached_by_src = _load_checkpoint(checkpoint, fingerprint)

    ocr_results_by_src: Dict[int, List[TextLine]] = {}
    elapsed_by_src: Dict[int, float] = {}
    remaining_src: List[int] = []
    resumed_count = 0
    for src_idx in pages_needing_ocr_src:
        if src_idx in cached_by_src:
            ocr_results_by_src[src_idx], elapsed_by_src[src_idx] = cached_by_src[src_idx]
            resumed_count += 1
        else:
            remaining_src.append(src_idx)

    actual_workers = resolve_worker_count(workers, len(remaining_src))
    if not quiet:
        print(
            f"Source: {input_path.name} ({total_pages} pages) | "
            f"selected={len(selected_indices)}, to_ocr={len(remaining_src)}, "
            f"resumed={resumed_count}, skipped={len(skipped_existing)}, workers={actual_workers}",
            flush=True,
        )

    # Phase 2: run OCR (single-process or multi-process pool).
    ocr_t0 = time.perf_counter()
    completed_ocr = 0
    total_to_ocr = len(remaining_src)

    if remaining_src:
        if actual_workers <= 1:
            local_engine = engine or create_ocr_engine(**engine_kwargs)
            with pdf.open(input_path) as src_doc:
                for src_idx in remaining_src:
                    p_t0 = time.perf_counter()
                    lines = ocr_single_page(
                        local_engine, src_doc[src_idx], dpi=dpi, min_score=min_score
                    )
                    p_dt = time.perf_counter() - p_t0
                    ocr_results_by_src[src_idx] = lines
                    elapsed_by_src[src_idx] = p_dt
                    if checkpoint is not None:
                        _append_checkpoint(checkpoint, fingerprint, src_idx, lines, p_dt)
                    completed_ocr += 1
                    if not quiet:
                        avg = (time.perf_counter() - ocr_t0) / completed_ocr
                        eta = format_eta(avg * (total_to_ocr - completed_ocr))
                        chars = sum(len(compact_text(item.text)) for item in lines)
                        print(
                            f"[{completed_ocr}/{total_to_ocr}] ({100.0 * completed_ocr / total_to_ocr:5.1f}%) "
                            f"Page {src_idx + 1}: {len(lines)} lines, {chars} chars "
                            f"({p_dt:.2f}s | ETA {eta})",
                            flush=True,
                        )
        else:
            cpu_count = os.cpu_count() or 4
            worker_engine_kwargs = dict(engine_kwargs)
            worker_engine_kwargs["intra_threads"] = max(1, min(4, cpu_count // actual_workers))
            worker_engine_kwargs["inter_threads"] = 1
            with ProcessPoolExecutor(
                max_workers=actual_workers,
                initializer=_init_worker,
                initargs=(str(input_path), worker_engine_kwargs, dpi, min_score),
            ) as pool:
                futures = {
                    pool.submit(_worker_ocr_page, src_idx): src_idx
                    for src_idx in remaining_src
                }
                for fut in as_completed(futures):
                    src_idx, serialized, p_dt = fut.result()
                    lines = [
                        TextLine(text=t, bbox=b, score=s) for t, b, s in serialized
                    ]
                    ocr_results_by_src[src_idx] = lines
                    elapsed_by_src[src_idx] = p_dt
                    if checkpoint is not None:
                        _append_checkpoint(checkpoint, fingerprint, src_idx, lines, p_dt)
                    completed_ocr += 1
                    if not quiet and (
                        total_to_ocr <= 30
                        or completed_ocr % 10 == 0
                        or completed_ocr == 1
                        or completed_ocr == total_to_ocr
                    ):
                        wall = time.perf_counter() - ocr_t0
                        avg = wall / completed_ocr
                        eta = format_eta(avg * (total_to_ocr - completed_ocr))
                        chars = sum(len(compact_text(item.text)) for item in lines)
                        print(
                            f"[{completed_ocr}/{total_to_ocr}] ({100.0 * completed_ocr / total_to_ocr:5.1f}%) "
                            f"Page {src_idx + 1}: {len(lines)} lines, {chars} chars "
                            f"(throughput {completed_ocr / max(0.01, wall):.2f} p/s | ETA {eta})",
                            flush=True,
                        )

    # Phase 3: embed subsetted invisible text layer and save atomically.
    if not quiet:
        print("Embedding invisible text layer and saving PDF...", flush=True)

    if extract_only:
        with pdf.open(input_path) as src_doc:
            work_doc = pdf.open()
            for idx in selected_indices:
                work_doc.insert_pdf(src_doc, from_page=idx, to_page=idx)
    else:
        work_doc = pdf.open(input_path)

    placed_by_out_idx: dict[int, str] = {}
    missing_chars: List[str] = []
    json_pages: List[dict[str, object]] = []

    try:
        all_texts = [
            item.text
            for src_idx in sorted(ocr_results_by_src)
            for item in ocr_results_by_src[src_idx]
        ]
        if all_texts:
            fonts = OverlayFonts(font_paths, all_texts)
            if fonts.missing_chars:
                missing_chars = [f"U+{cp:04X}" for cp in sorted(fonts.missing_chars)]
            for src_idx in sorted(ocr_results_by_src):
                out_idx = src_to_out[src_idx]
                placed = place_invisible_text(
                    work_doc[out_idx], ocr_results_by_src[src_idx], fonts
                )
                placed_by_out_idx[out_idx] = placed

        for out_idx in target_out_indices:
            src_idx = out_to_src[out_idx]
            if src_idx in skipped_existing:
                json_pages.append(
                    {
                        "source_page": src_idx + 1,
                        "output_page": out_idx + 1,
                        "status": "skipped_existing_text",
                        "existing_chars": skipped_existing[src_idx],
                        "lines": [],
                    }
                )
            else:
                lines = ocr_results_by_src.get(src_idx, [])
                json_pages.append(
                    {
                        "source_page": src_idx + 1,
                        "output_page": out_idx + 1,
                        "status": "ocr",
                        "char_count": sum(len(compact_text(item.text)) for item in lines),
                        "elapsed_sec": round(elapsed_by_src.get(src_idx, 0.0), 3),
                        "lines": [
                            {
                                "text": item.text,
                                "bbox": [round(v, 2) for v in item.bbox],
                                "score": round(item.score, 4),
                            }
                            for item in lines
                        ],
                    }
                )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=".ocr-pdf-", suffix=".pdf", dir=str(output_path.parent)
        )
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            # Compress embedded fonts without recompressing the source's image streams.
            work_doc.save(tmp_path, garbage=3, deflate_fonts=True, encryption=pdf.PDF_ENCRYPT_KEEP)
            work_doc.close()

            verify_report: dict[str, object] = {"verified": False}
            if verify:
                if not quiet:
                    print("Verifying output PDF integrity and text layer...", flush=True)
                verify_report = verify_output_pdf(
                    source_path=input_path,
                    output_path=tmp_path,
                    source_indices=selected_indices,
                    ocr_placed_by_out_idx=placed_by_out_idx,
                    extract_only=extract_only,
                )

            os.replace(tmp_path, output_path)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise
    finally:
        if not work_doc.is_closed:
            work_doc.close()

    if save_text:
        save_text.parent.mkdir(parents=True, exist_ok=True)
        chunks: List[str] = []
        for entry in json_pages:
            page_no = entry["source_page"]
            if entry["status"] == "ocr":
                body = "\n".join(line["text"] for line in entry["lines"])  # type: ignore[index]
                chunks.append(f"=== Page {page_no} ===\n{body}\n")
        save_text.write_text("\n".join(chunks), encoding="utf-8")

    if save_json:
        save_json.parent.mkdir(parents=True, exist_ok=True)
        save_json.write_text(
            json.dumps(
                {
                    "source": str(input_path),
                    "output": str(output_path),
                    "pages": json_pages,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    elapsed = time.perf_counter() - t0
    summary: dict[str, object] = {
        "source": str(input_path),
        "output": str(output_path),
        "total_source_pages": total_pages,
        "selected_pages": len(selected_indices),
        "ocr_pages": len(ocr_results_by_src),
        "resumed_pages": resumed_count,
        "skipped_existing_pages": len(skipped_existing),
        "workers_used": actual_workers,
        "missing_font_chars": missing_chars,
        "elapsed_sec": round(elapsed, 2),
        "source_size_kb": round(source_size / 1024, 1),
        "output_size_kb": round(output_path.stat().st_size / 1024, 1),
        **verify_report,
    }
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert scanned PDFs into lossless dual-layer searchable PDFs with RapidOCR."
    )
    parser.add_argument(
        "input",
        type=Path,
        help="Input PDF file or directory of PDF files",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output PDF file path (or output directory when input is a directory). "
        "Defaults to <name>_ocr.pdf alongside input.",
    )
    parser.add_argument(
        "--in-place",
        action="store_true",
        help="Overwrite the original PDF file after verification succeeds",
    )
    parser.add_argument(
        "--pages",
        type=str,
        default=None,
        help="1-based page ranges to OCR, e.g. '1-5,10,12-15' (default: all pages)",
    )
    parser.add_argument(
        "--extract-only",
        action="store_true",
        help="Only export the pages specified by --pages into the output PDF",
    )
    parser.add_argument(
        "--mode",
        choices=("auto", "force"),
        default="auto",
        help="'auto' skips pages that already have selectable text; 'force' OCRs all selected pages",
    )
    parser.add_argument(
        "--min-existing-chars",
        type=int,
        default=20,
        help="In auto mode, pages with at least this many existing chars are skipped (default: 20)",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=200,
        help="Rasterization DPI for OCR (default: 200; use 250-300 for tiny print)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Number of parallel OCR worker processes (0 = auto, 1 = single process)",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Optional JSONL checkpoint file for resuming interrupted multi-page OCR runs",
    )
    parser.add_argument(
        "--ocr-version",
        choices=("PP-OCRv6", "PP-OCRv5", "PP-OCRv4"),
        default="PP-OCRv6",
        help="PaddleOCR model generation in RapidOCR (default: PP-OCRv6)",
    )
    parser.add_argument(
        "--model-type",
        choices=("small", "tiny", "medium", "mobile", "server"),
        default="small",
        help="Model size variant (PP-OCRv6: tiny/small/medium; PP-OCRv4/v5: mobile/server)",
    )
    parser.add_argument(
        "--lang",
        type=str,
        default="ch",
        help="Language code (default: ch, supports Simplified/Traditional Chinese + English)",
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=0.5,
        help="Minimum OCR confidence score (0.0-1.0, default: 0.5)",
    )
    parser.add_argument(
        "--no-cls",
        action="store_true",
        help="Disable 180-degree text-line orientation classifier (recommended for upright books to prevent TOC dot-leader flips)",
    )
    parser.add_argument(
        "--det-model",
        type=str,
        default=None,
        help="Optional path to custom ONNX detection model",
    )
    parser.add_argument(
        "--rec-model",
        type=str,
        default=None,
        help="Optional path to custom ONNX recognition model",
    )
    parser.add_argument(
        "--cls-model",
        type=str,
        default=None,
        help="Optional path to custom ONNX orientation classifier model",
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default=None,
        help="Optional custom model cache directory",
    )
    parser.add_argument(
        "--font",
        type=Path,
        action="append",
        default=[],
        help="Optional TTF/TTC/OTF font file(s) for invisible text embedding (repeatable)",
    )
    parser.add_argument(
        "--save-text",
        type=Path,
        default=None,
        help="Optional path to save recognized plain text (.txt)",
    )
    parser.add_argument(
        "--save-json",
        type=Path,
        default=None,
        help="Optional path to save structured OCR JSON results",
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip post-save verification checks",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Reduce console output to final JSON summary",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    input_path: Path = args.input.expanduser().resolve()
    if not input_path.exists():
        print(f"Error: input path does not exist: {input_path}", file=sys.stderr)
        return 2
    if args.in_place and args.output is not None:
        print("Error: cannot use --in-place and --output together", file=sys.stderr)
        return 2
    if args.extract_only and not args.pages:
        print("Error: --extract-only requires --pages", file=sys.stderr)
        return 2

    font_paths = discover_fonts(args.font)
    engine_kwargs: Dict[str, Any] = {
        "ocr_version": args.ocr_version,
        "model_type": args.model_type,
        "lang": args.lang,
        "min_score": args.min_score,
        "det_model": args.det_model,
        "rec_model": args.rec_model,
        "cls_model": args.cls_model,
        "model_dir": args.model_dir,
        "use_cls": not args.no_cls,
    }

    if input_path.is_file():
        if args.in_place:
            out_path = input_path
        elif args.output is not None:
            out_path = args.output.expanduser().resolve()
        else:
            out_path = input_path.with_name(f"{input_path.stem}_ocr.pdf")

        summary = process_pdf(
            input_path=input_path,
            output_path=out_path,
            engine_kwargs=engine_kwargs,
            font_paths=font_paths,
            pages_spec=args.pages,
            extract_only=args.extract_only,
            mode=args.mode,
            min_existing_chars=args.min_existing_chars,
            dpi=args.dpi,
            min_score=args.min_score,
            workers=args.workers,
            checkpoint=args.checkpoint.expanduser().resolve() if args.checkpoint else None,
            save_text=args.save_text,
            save_json=args.save_json,
            verify=not args.no_verify,
            quiet=args.quiet,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    if input_path.is_dir():
        pdf_files = sorted(p for p in input_path.glob("*.pdf") if not p.stem.endswith("_ocr"))
        if not pdf_files:
            print(f"No PDF files found in directory: {input_path}", file=sys.stderr)
            return 1
        out_dir = (
            input_path
            if args.in_place
            else (
                args.output.expanduser().resolve()
                if args.output is not None
                else input_path.with_name(f"{input_path.name}_ocr")
            )
        )
        summaries = []
        for idx, pdf_file in enumerate(pdf_files, start=1):
            if not args.quiet:
                print(f"\n=== [{idx}/{len(pdf_files)}] {pdf_file.name} ===", flush=True)
            target_pdf = pdf_file if args.in_place else (out_dir / f"{pdf_file.stem}_ocr.pdf")
            file_checkpoint = (
                args.checkpoint.expanduser().resolve() / f"{pdf_file.stem}.jsonl"
                if args.checkpoint
                else None
            )
            summaries.append(
                process_pdf(
                    input_path=pdf_file,
                    output_path=target_pdf,
                    engine_kwargs=engine_kwargs,
                    font_paths=font_paths,
                    pages_spec=args.pages,
                    extract_only=args.extract_only,
                    mode=args.mode,
                    min_existing_chars=args.min_existing_chars,
                    dpi=args.dpi,
                    min_score=args.min_score,
                    workers=args.workers,
                    checkpoint=file_checkpoint,
                    verify=not args.no_verify,
                    quiet=args.quiet,
                )
            )
        print(json.dumps({"files": summaries}, ensure_ascii=False, indent=2))
        return 0

    print(f"Error: unsupported input path: {input_path}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
