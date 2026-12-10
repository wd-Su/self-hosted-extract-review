"""Add PDF navigation or a searchable local OCR layer without a model session."""

import argparse
from contextlib import ExitStack, redirect_stdout
import json
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory


_SUSPICIOUS_TITLE_RE = re.compile(r"(?:…{2,}|\.{3,}|·{3,}|⋯{2,})")
_FRONTMATTER_LABELS = {"封面", "封底", "版权页", "扉页", "cover", "titlepage", "copyright"}


def _pick_spread(items, limit):
    if len(items) <= limit:
        return list(items)
    step = (len(items) - 1) / max(1, limit - 1)
    seen, picked = set(), []
    for i in range(limit):
        idx = round(i * step)
        if idx not in seen:
            seen.add(idx)
            picked.append(items[idx])
    return picked


def build_audit_summary(doc, outline, ocr_report, toc_report, *, do_ocr, do_toc):
    """Build a compact (~200-300 token) quality audit for lightweight AI gatekeeping."""
    from prepare_pdf import native_lines
    from toc_navigation import body_headings, normalized, without_number

    warnings = []
    audit = {}
    page_count = len(doc)

    if do_toc:
        if not outline:
            warnings.append("no_bookmarks_found: output PDF has 0 bookmarks")
        unresolved = toc_report.get("unresolved") or []
        unlocated = toc_report.get("unlocated") or []
        if unresolved:
            warnings.append(f"unresolved_toc_entries: {len(unresolved)} TOC entries could not be resolved")
        if unlocated:
            warnings.append(f"unlocated_toc_links: {len(unlocated)} TOC links could not be located")
        ignored = toc_report.get("manifest_outline_ignored", 0) + toc_report.get("overlapping_links_skipped", 0)
        if ignored:
            warnings.append(f"manifest_navigation_skipped: {ignored} items overlap existing navigation or each other")
        if page_count >= 80 and 0 < len(outline) < 5:
            warnings.append(f"sparse_toc_for_book_length: only {len(outline)} bookmarks for {page_count} pages")

        suspicious = [
            row[1] for row in outline
            if _SUSPICIOUS_TITLE_RE.search(row[1]) or len(row[1]) > 90
        ]
        if suspicious:
            warnings.append(f"suspicious_toc_titles: {len(suspicious)} titles look garbled or contain leader dots")
            audit["suspicious_title_samples"] = suspicious[:5]

        if outline:
            sampled = _pick_spread(outline, 5)
            checks = []
            mismatches = 0
            target_headings = {}
            for level, title, target_page in sampled:
                if target_page not in target_headings:
                    text = ""
                    if 1 <= target_page <= page_count:
                        page = doc[target_page - 1]
                        # Ignore narrow top/bottom margins where repeated
                        # running heads and folios do not establish a target.
                        margin = min(30.0, .045 * page.rect.height)
                        text = "\n".join(
                            line["text"] for line in native_lines(page)
                            if line["bbox"][3] > page.rect.y0 + margin
                            and line["bbox"][1] < page.rect.y1 - margin
                        )
                    target_headings[target_page] = text, body_headings([text], set())
                page_txt, headings = target_headings[target_page]
                full_norm = normalized(title)
                matched = full_norm in headings
                if not matched and not without_number(title)[1]:
                    matched = any(
                        normalized(without_number(line)[2]) == full_norm
                        and normalized(line) in headings
                        for line in page_txt.splitlines()
                    )
                is_frontmatter = full_norm in _FRONTMATTER_LABELS
                if not matched and not is_frontmatter:
                    mismatches += 1
                snippet = " ".join(page_txt.split())[:80]
                checks.append({
                    "level": level,
                    "title": title,
                    "target_page": target_page,
                    "title_found_on_target": matched,
                    "target_snippet": snippet,
                })
            audit["bookmark_checks"] = checks
            if mismatches:
                warnings.append(
                    f"bookmark_target_mismatch: {mismatches}/{len(checks)} sampled bookmarks did not match a target heading"
                )

    if do_ocr:
        missing_chars = ocr_report.get("missing_font_chars") or []
        if missing_chars:
            warnings.append(f"missing_font_chars: {len(missing_chars)} characters missing from fonts")

        low_text_pages = []
        non_empty_pages = []
        for idx in range(page_count):
            raw = doc[idx].get_text(sort=False)
            compact_len = sum(1 for ch in raw if not ch.isspace())
            if compact_len < 15:
                low_text_pages.append(idx + 1)
            else:
                non_empty_pages.append((idx + 1, compact_len, " ".join(raw.split())[:100]))

        audit["low_text_page_count"] = len(low_text_pages)
        if low_text_pages:
            audit["low_text_page_sample"] = low_text_pages[:10]
        if page_count >= 10 and len(low_text_pages) / page_count > 0.25:
            warnings.append(
                f"high_ratio_low_text_pages: {len(low_text_pages)}/{page_count} pages have fewer than 15 chars"
            )
        if non_empty_pages:
            audit["ocr_text_samples"] = [
                {"page": pno, "chars": chars, "snippet": snippet}
                for pno, chars, snippet in _pick_spread(non_empty_pages, 3)
            ]

    return warnings, audit

def rapidocr_options(args):
    return {
        "ocr_version": args.ocr_version,
        "model_type": args.model_type,
        "lang": args.language or "ch",
        "model_dir": str(args.model_dir.resolve()) if args.model_dir else None,
        "use_cls": not args.no_cls,
        "intra_threads": min(4, os.cpu_count() or 1),
        "inter_threads": 1,
    }


def rapidocr_evidence(lines):
    return {"evidence": lines, "evidence_displayed": True}


def run(args):
    do_ocr = args.mode in {"ocr", "ocr+toc"}
    do_toc = args.mode in {"toc", "ocr+toc"}
    use_rapidocr = args.engine == "rapidocr"
    needs_toc_ocr = do_toc and args.manifest is None and args.engine != "none"
    if use_rapidocr and (do_ocr or needs_toc_ocr):
        # The imported OCR script initializes the Windows runtime before the
        # first PDF module is loaded, including under Anaconda.
        import ocr_pdf
    import pymupdf
    from export_pdf import add_navigation, compact, publish, stage_path, verify
    from local_ocr import LocalOCR, add_local_ocr
    from local_toc import plan_local_toc, remove_replaced_navigation
    from prepare_pdf import page_numbers

    source = args.source.resolve(strict=True)
    output = args.output.resolve()
    if output == source or output.exists():
        raise FileExistsError(f"Choose a new output path: {output}")
    checkpoint = args.checkpoint.expanduser().resolve() if args.checkpoint else None
    if checkpoint in {source, output}:
        raise ValueError("The OCR checkpoint must be separate from the input and output PDFs.")
    output.parent.mkdir(parents=True, exist_ok=True)

    with ExitStack() as files:
        doc = files.enter_context(pymupdf.open(source))
        if not doc.is_pdf or doc.needs_pass or not len(doc):
            raise ValueError("The source must be a nonempty PDF that can be opened.")
        selected = [n - 1 for n in page_numbers(args.pages, len(doc))] if do_ocr and not use_rapidocr else []
        toc_pages = list(page_numbers(args.toc_pages, len(doc))) if args.toc_pages else []
        toc_candidates = set(toc_pages) if toc_pages else range(1, args.toc_scan_limit + 1)
        toc_evidence = {}

        done = 0

        def progress(_index, _status):
            nonlocal done
            done += 1
            if not args.quiet and (done % 25 == 0 or done == len(selected)):
                print(f"OCR {done}/{len(selected)}", file=sys.stderr, flush=True)

        def remember_evidence(index, data):
            if index + 1 in toc_candidates:
                toc_evidence[index + 1] = data

        ocr_report = {}
        if do_ocr and use_rapidocr:
            scratch = Path(files.enter_context(TemporaryDirectory(prefix=".quick-pdf-", dir=output.parent)))
            searchable = scratch / "searchable.pdf"
            geometry = scratch / "ocr.json" if needs_toc_ocr else None
            with redirect_stdout(sys.stderr):
                summary = ocr_pdf.process_pdf(
                    source, searchable, rapidocr_options(args), ocr_pdf.discover_fonts([]),
                    pages_spec=args.pages, dpi=args.dpi, workers=args.ocr_workers,
                    checkpoint=checkpoint,
                    save_json=geometry, quiet=args.quiet,
                )
            ocr_report = {"backend": "rapidocr", "model": args.ocr_version, "model_type": args.model_type}
            ocr_report.update({key: summary[key] for key in (
                "ocr_pages", "resumed_pages", "skipped_existing_pages", "workers_used", "verified_ocr_pages",
                "extracted_chars_on_ocr_pages", "missing_font_chars", "elapsed_sec",
            )})
            if geometry:
                for entry in json.loads(geometry.read_text(encoding="utf-8"))["pages"]:
                    number = entry["source_page"]
                    if number in toc_candidates and entry["lines"]:
                        toc_evidence[number] = rapidocr_evidence(entry["lines"])
            doc = files.enter_context(pymupdf.open(searchable))
        elif do_ocr:
            ocr_report = add_local_ocr(
                doc, selected, dpi=args.dpi, language=args.language, backend=args.engine, progress=progress,
                on_evidence=remember_evidence if needs_toc_ocr else None,
            )

        reader = None

        def read_evidence(page):
            # Evidence-only OCR for a contents or anchor page that lacks a text layer.
            nonlocal reader
            if use_rapidocr:
                if reader is None:
                    reader = ocr_pdf.create_ocr_engine(**rapidocr_options(args))
                lines = [
                    {"text": row.text, "bbox": list(row.bbox)}
                    for row in ocr_pdf.ocr_single_page(reader, page, dpi=args.dpi, min_score=0.5)
                ]
                return rapidocr_evidence(lines)
            if reader is None:
                reader = files.enter_context(LocalOCR(dpi=args.dpi, language=args.language, backend=args.engine))
            return reader.read(page)

        if do_toc:
            outline_rows, links, toc_report = plan_local_toc(
                doc, entries_path=args.manifest, toc_pages=toc_pages,
                body_page_one=args.body_page_one, toc_page_limit=args.toc_scan_limit,
                ocr_page=read_evidence if needs_toc_ocr else None, ocr_cache=toc_evidence,
                replace_navigation=args.replace_navigation,
            )
            if not (outline_rows or links or doc.get_toc()) and not do_ocr:
                raise ValueError("No reliable navigation found. Supply --toc-pages and "
                                 "--body-page-one, or a verified --manifest. No PDF was written.")
        else:
            outline_rows, links, toc_report = [], [], {}

        removed_links = {}
        if args.replace_navigation:
            toc_report["bookmarks_replaced"] = len(doc.get_toc()) if outline_rows else 0
            removed_links = remove_replaced_navigation(doc, outline_rows, links)
            toc_report["links_replaced"] = sum(map(len, removed_links.values()))
        outline, added = add_navigation(doc, links, [], outline_rows)
        expected = {i: compact(page.get_text(sort=False)) for i, page in enumerate(doc, 1)}
        if not do_ocr:
            with pymupdf.open(source) as original:
                if any(compact(page.get_text(sort=False)) != expected[i] for i, page in enumerate(original, 1)):
                    raise RuntimeError("Bookmark-only mode changed the text layer.")
        staged = stage_path(output)
        compressed_staged = None
        compression_report = {}
        do_compress = bool(
            args.compress
            or args.compress_preset is not None
            or args.compress_codec is not None
            or args.compress_max_dpi is not None
            or args.compress_no_clean_bg
        )
        try:
            doc.save(staged, garbage=3, encryption=pymupdf.PDF_ENCRYPT_KEEP)
            verify(source, staged, expected, outline, added, {}, removed_links=removed_links)
            warnings, audit = build_audit_summary(
                doc, doc.get_toc(simple=True), ocr_report, toc_report, do_ocr=do_ocr, do_toc=do_toc,
            )
            publish_target = staged
            if do_compress:
                import compress_pdf

                compressed_staged = stage_path(output)
                with redirect_stdout(sys.stderr):
                    compression_report = compress_pdf.compress_pdf(
                        staged,
                        compressed_staged,
                        preset=args.compress_preset or "balanced",
                        codec=args.compress_codec,
                        max_dpi=args.compress_max_dpi,
                        clean_bg=False if args.compress_no_clean_bg else None,
                        workers=args.ocr_workers,
                        verify=True,
                        quiet=args.quiet,
                    )
                if compression_report.get("warnings"):
                    warnings.extend(f"compress:{msg}" for msg in compression_report["warnings"])
                publish_target = compressed_staged
            publish([(publish_target, output)])
        finally:
            staged.unlink(missing_ok=True)
            if compressed_staged is not None:
                compressed_staged.unlink(missing_ok=True)

    return {
        "pdf": str(output),
        "mode": args.mode,
        "verified_pages": len(expected),
        "bookmarks": len(outline),
        "bookmarks_added": len(outline_rows),
        "links_added": sum(map(len, added.values())),
        "warnings": warnings,
        "audit": audit,
        "ocr": ocr_report,
        "navigation": toc_report,
        "compression": compression_report,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--mode", choices=("toc", "ocr", "ocr+toc"), default="ocr+toc",
                   help="default: ocr+toc")
    p.add_argument("--pages", help="Physical pages to make selectable, e.g. 1-3,7")
    p.add_argument("--engine", choices=("rapidocr", "auto", "windows", "tesseract", "none"),
                   default="rapidocr", help="default: rapidocr")
    p.add_argument("--language", help="Engine-specific language, e.g. ch, zh-Hans or chi_sim+eng")
    p.add_argument("--dpi", type=int, default=200)
    p.add_argument("--ocr-workers", type=int, default=0, help="RapidOCR worker processes; 0 selects automatically")
    p.add_argument("--ocr-version", choices=("PP-OCRv6", "PP-OCRv5", "PP-OCRv4"), default="PP-OCRv6")
    p.add_argument("--model-type", choices=("tiny", "small", "medium", "mobile", "server"), default="small")
    p.add_argument("--model-dir", type=Path, help="RapidOCR model cache directory")
    p.add_argument("--no-cls", action="store_true", help="Disable RapidOCR line orientation classification")
    p.add_argument("--checkpoint", type=Path, help="Optional JSONL checkpoint file for resuming RapidOCR runs")
    p.add_argument("--toc-pages", help="Physical pages of the printed contents, e.g. 5-10")
    p.add_argument("--body-page-one", type=int, help="Physical page that corresponds to printed page 1")
    p.add_argument("--toc-scan-limit", type=int, default=24, help="Count of initial pages to consider for a printed contents")
    p.add_argument("--manifest", type=Path, help="Verified navigation JSON with outline and/or links")
    p.add_argument("--replace-navigation", action="store_true",
                   help="Apply a verified manifest over the existing outline and matching links")
    p.add_argument("--compress", action="store_true",
                   help="Compress scanned page images after OCR and navigation verification (keeps text, bookmarks, and links intact)")
    p.add_argument("--compress-preset", choices=("balanced", "crisp", "compact", "compat-jpeg"), default=None,
                   help="Post-OCR compression preset (implies --compress; default when --compress is set: balanced)")
    p.add_argument("--compress-codec", choices=("jp2", "jpeg"), default=None,
                   help="Override post-OCR image codec (implies --compress)")
    p.add_argument("--compress-max-dpi", type=int, default=None,
                   help="Cap compressed image DPI after OCR (implies --compress)")
    p.add_argument("--compress-no-clean-bg", action="store_true",
                   help="Disable grayscale paper bleed-through cleaning during post-OCR compression (implies --compress)")
    p.add_argument("--quiet", action="store_true", help="Only print the final JSON summary")
    args = p.parse_args()
    if args.mode == "toc" and args.pages:
        p.error("--pages selects pages for an OCR text layer; use --toc-pages here")
    if args.mode == "ocr" and (args.toc_pages or args.body_page_one is not None or args.manifest):
        p.error("Navigation options require --mode toc or ocr+toc")
    if args.mode != "toc" and args.engine == "none":
        p.error("--engine none is only for navigation without OCR")
    if args.replace_navigation and args.manifest is None:
        p.error("--replace-navigation requires --manifest")
    if args.checkpoint and (args.mode == "toc" or args.engine != "rapidocr"):
        p.error("--checkpoint requires a RapidOCR text-layer mode")
    if args.dpi <= 0 or args.toc_scan_limit <= 0:
        p.error("--dpi and --toc-scan-limit must be positive")
    if args.compress_max_dpi is not None and args.compress_max_dpi <= 0:
        p.error("--compress-max-dpi must be positive")
    if args.ocr_workers < 0:
        p.error("--ocr-workers must be zero or positive")
    try:
        report = run(args)
    except ImportError as exc:
        p.exit(1, f"{p.prog}: {exc}. Install the PDF dependencies with pip install -r requirements.txt.\n")
    except (OSError, RuntimeError, ValueError) as exc:
        p.exit(1, f"{p.prog}: {exc}\n")
    # Keep long books from printing one line per unresolved TOC item and
    # retain a useful headline count next to a small set of samples.
    navigation = report["navigation"]
    for key in ("unlocated", "unresolved"):
        if isinstance(navigation.get(key), list):
            navigation[f"{key}_count"] = len(navigation[key])
            navigation[key] = navigation[key][:5]
    for key in ("ocred_pages", "empty_pages", "skipped_pages"):
        pages = report["ocr"].pop(key, [])
        if key == "empty_pages" and pages:
            report["ocr"]["empty_physical_page_sample"] = [number + 1 for number in pages[:10]]
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
