"""Read local OCR evidence and make scanned PDF words searchable."""

from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from fontTools.ttLib import TTFont
import pymupdf as pdf

from export_pdf import OverlayFonts, place_text, reading_boxes
from prepare_pdf import WinOCR, tesseract_lines


TESSERACT_LANGUAGES = {
    "zh": "chi_sim", "zh-hans": "chi_sim", "zh-cn": "chi_sim",
    "zh-hant": "chi_tra", "zh-tw": "chi_tra", "en": "eng", "en-us": "eng", "en-gb": "eng",
}
WINDOWS_LANGUAGES = {
    "chi_sim": "zh-Hans", "chi_tra": "zh-Hant", "eng": "en-US",
}


def windows_image_limit(shell):
    script = "[Windows.Media.Ocr.OcrEngine,Windows.Foundation,ContentType=WindowsRuntime]::MaxImageDimension"
    try:
        result = subprocess.run(
            [shell, "-NoLogo", "-NoProfile", "-NonInteractive", "-Command", script],
            capture_output=True, encoding="utf-8", timeout=10, check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        limit = int(result.stdout.strip())
        return limit if limit > 1 else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def displayed_evidence(lines, pixmap, page_box):
    image_box = pdf.Rect(0, 0, pixmap.width, pixmap.height)
    scale = pdf.Matrix(page_box.width / pixmap.width, page_box.height / pixmap.height)
    evidence = []
    for line in lines:
        words = []
        box = pdf.Rect()
        for word in line.get("words", []):
            text = " ".join(word["text"].split())
            if not text or not all(math.isfinite(value) for value in word["bbox"]):
                continue
            measured = pdf.Rect(word["bbox"]) & image_box
            if measured.is_empty:
                continue
            measured = measured * scale
            words.append({"text": text, "bbox": list(measured)})
            box |= measured
        if words:
            evidence.append({
                "text": line["text"].strip() or " ".join(word["text"] for word in words),
                "bbox": list(box), "words": words,
            })
    return evidence


class LocalOCR:
    """Use one offline engine to return OCR boxes in displayed PDF points."""

    def __init__(self, *, dpi=200, language="zh-Hans", backend="auto"):
        if not isinstance(dpi, (int, float)) or not math.isfinite(dpi) or dpi <= 0:
            raise ValueError("OCR dpi must be positive and finite.")
        if backend not in {"auto", "windows", "tesseract"}:
            raise ValueError("OCR backend must be auto, windows, or tesseract.")
        self.dpi = dpi
        self.language = language
        self.requested_backend = backend
        self.backend = None
        self.win = None
        self.max_edge = None
        self.succeeded = False
        self.resources = ExitStack()

    def __enter__(self):
        self.succeeded = False
        with ExitStack() as started:
            scratch = started.enter_context(TemporaryDirectory(prefix="local-pdf-ocr-"))
            self.image = Path(scratch) / "page.png"
            shell = shutil.which("powershell.exe") if os.name == "nt" else None
            if self.requested_backend == "windows" or self.requested_backend == "auto" and shell:
                if not shell:
                    raise RuntimeError("Windows OCR requires Windows PowerShell.")
                self.backend = "windows"
                self.max_edge = windows_image_limit(shell)
                language = WINDOWS_LANGUAGES.get((self.language or "").casefold(), self.language)
                self.win = WinOCR(language)
                started.callback(self.win.close)
            else:
                self.select_tesseract()
            self.resources = started.pop_all()
        return self

    def __exit__(self, *exc):
        return self.resources.__exit__(*exc)

    def select_tesseract(self):
        if not shutil.which("tesseract"):
            raise RuntimeError("No local OCR engine is available. Install Tesseract or use Windows OCR.")
        self.backend = "tesseract"
        self.max_edge = None

    def render(self, page):
        scale = self.dpi / 72
        if self.max_edge:
            scale = min(scale, (self.max_edge - 1) / max(page.rect.width, page.rect.height))
        pixmap = page.get_pixmap(
            matrix=pdf.Matrix(scale, scale), colorspace=pdf.csGRAY, alpha=False, annots=False,
        )
        pixmap.save(self.image)
        return pixmap

    def read(self, page):
        """Return evidence without changing the supplied page."""
        pixmap = self.render(page)
        if self.backend == "windows":
            try:
                rows, angle = self.win.read(self.image)
            except (OSError, RuntimeError, ValueError):
                if self.requested_backend != "auto" or self.succeeded or not shutil.which("tesseract"):
                    raise
                self.select_tesseract()
                pixmap = self.render(page)
        if self.backend == "tesseract":
            language = TESSERACT_LANGUAGES.get((self.language or "").casefold(), self.language)
            try:
                rows, angle = tesseract_lines(self.image, language), 0
            except subprocess.CalledProcessError as exc:
                detail = (exc.stderr or "").strip()
                raise RuntimeError(detail or "Tesseract could not read the rasterized page.") from exc
        self.succeeded = True
        return {
            "evidence": displayed_evidence(rows, pixmap, page.rect),
            "evidence_angle": float(angle), "evidence_displayed": True,
        }


def local_fonts(directory):
    bundled = directory / "fallback.ttf"
    bundled.write_bytes(pdf.Font("cjk").buffer)
    paths = [bundled]
    if os.name == "nt":
        fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
        for name in ("seguisym.ttf", "segoeui.ttf", "msyh.ttc", "simsun.ttc"):
            path = fonts / name
            if path.is_file():
                paths.append(path)
    covered = set()
    for path in paths:
        with TTFont(path, fontNumber=0) as font:
            covered.update(font.getBestCmap())
    return paths, covered


def select_words(evidence, covered):
    output = []
    omitted = 0
    for line in evidence:
        for word in line["words"]:
            text = word["text"]
            if all(ord(char) in covered for char in text):
                output.append((text, word["bbox"]))
            else:
                omitted += 1
    return output, omitted


def add_local_ocr(document, pages, *, dpi=200, language="zh-Hans", backend="auto",
                  progress=None, on_evidence=None):
    """Add invisible OCR on selected zero-based pages with no selectable text.

    Progress callbacks receive the zero-based index and ocred/empty/skipped.
    Evidence callbacks receive the index and raw displayed-point OCR record.
    """
    indices = list(pages)
    if any(type(index) is not int or not 0 <= index < len(document) for index in indices):
        raise ValueError("OCR page index is outside the document.")
    indices = list(dict.fromkeys(indices))
    reader = LocalOCR(dpi=dpi, language=language, backend=backend)
    statuses = {"ocred": [], "empty": [], "skipped": []}
    native = {index for index in indices if document[index].get_text().strip()}
    engine_name = None
    unsupported_words = 0

    with ExitStack() as stack:
        if len(native) < len(indices):
            directory = Path(stack.enter_context(TemporaryDirectory(prefix="local-pdf-layout-")))
            font_paths, covered = local_fonts(directory)
            engine = stack.enter_context(reader)
        characters = set()
        for index in indices:
            if index in native:
                status = "skipped"
            else:
                data = engine.read(document[index])
                if on_evidence:
                    on_evidence(index, data)
                words, omitted = select_words(data["evidence"], covered)
                unsupported_words += omitted
                status = "ocred" if words else "empty"
                if words:
                    characters.update(char for text, _ in words for char in text)
                    (directory / f"{index}.json").write_text(
                        json.dumps({"words": words, "angle": data["evidence_angle"]}, ensure_ascii=False),
                        encoding="utf-8",
                    )
                engine_name = engine.backend
            statuses[status].append(index)
            if progress:
                progress(index, status)

        if statuses["ocred"]:
            fonts = OverlayFonts(font_paths, ["".join(sorted(characters))])
            for index in statuses["ocred"]:
                page = document[index]
                data = json.loads((directory / f"{index}.json").read_text(encoding="utf-8"))
                items = ((text, pdf.Rect(bbox)) for text, bbox in data["words"])
                rows = list(reading_boxes(items, page.rect))
                place_text(page, page.rect, rows, fonts, measured=True, angle=data["angle"])

    return {
        "backend": engine_name,
        **{status: len(numbers) for status, numbers in statuses.items()},
        **{f"{status}_pages": numbers for status, numbers in statuses.items()},
        "unsupported_words": unsupported_words,
    }
