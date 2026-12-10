#!/usr/bin/env python3
"""Smart scanned-PDF compressor preserving visual sharpness, OCR text layers, bookmarks, and links."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pymupdf as pdf
from PIL import Image


PRESETS: Dict[str, Dict[str, Any]] = {
    "balanced": {
        "codec": "jp2",
        "max_dpi": 200,
        "jp2_db": 33.0,
        "jpeg_quality": 72,
        "clean_bg": True,
        "black_point": 12,
        "white_point": 222,
    },
    "crisp": {
        "codec": "jp2",
        "max_dpi": 240,
        "jp2_db": 36.0,
        "jpeg_quality": 80,
        "clean_bg": True,
        "black_point": 10,
        "white_point": 230,
    },
    "compact": {
        "codec": "jp2",
        "max_dpi": 180,
        "jp2_db": 30.0,
        "jpeg_quality": 62,
        "clean_bg": True,
        "black_point": 15,
        "white_point": 216,
    },
    "compat-jpeg": {
        "codec": "jpeg",
        "max_dpi": 200,
        "jp2_db": 33.0,
        "jpeg_quality": 70,
        "clean_bg": True,
        "black_point": 12,
        "white_point": 222,
    },
}


def _make_lut(black_point: int, white_point: int) -> np.ndarray:
    bp = max(0, min(black_point, 100))
    wp = max(bp + 40, min(white_point, 255))
    x = np.arange(256, dtype=np.float32)
    lut = np.clip((x - bp) * (255.0 / (wp - bp)), 0.0, 255.0)
    return np.rint(lut).astype(np.uint8)


def _is_effectively_grayscale(img_rgb: Image.Image) -> bool:
    """Detect RGB scans that actually contain only grayscale/B&W content."""
    thumb = img_rgb.copy()
    thumb.thumbnail((256, 256), Image.Resampling.BILINEAR)
    arr = np.asarray(thumb, dtype=np.int16)
    if arr.ndim != 3 or arr.shape[2] < 3:
        return True
    chroma = arr[:, :, :3].max(axis=2) - arr[:, :, :3].min(axis=2)
    return bool(np.percentile(chroma, 99.5) <= 18 and (chroma > 25).mean() < 0.005)


def _compress_image_task(task: Dict[str, Any]) -> Dict[str, Any]:
    xref: int = task["xref"]
    raw_bytes: bytes = task["raw_bytes"]
    orig_size: int = task["orig_size"]
    eff_dpi: float = task["eff_dpi"]
    codec: str = task["codec"]
    max_dpi: int = task["max_dpi"]
    jp2_db: float = task["jp2_db"]
    jpeg_quality: int = task["jpeg_quality"]
    clean_bg: bool = task["clean_bg"]
    black_point: int = task["black_point"]
    white_point: int = task["white_point"]
    min_savings_ratio: float = task["min_savings_ratio"]
    force_grayscale: bool = task["force_grayscale"]

    try:
        im = Image.open(io.BytesIO(raw_bytes))
        im.load()
    except Exception as exc:
        return {"xref": xref, "status": "decode_error", "error": str(exc), "orig_size": orig_size}

    orig_w, orig_h = im.size
    if orig_w < 64 or orig_h < 64:
        return {"xref": xref, "status": "skipped_tiny", "orig_size": orig_size}

    converted_to_gray = False
    if im.mode in ("1", "L"):
        im = im.convert("L")
        is_gray = True
    elif im.mode in ("LA", "RGBA", "PA"):
        return {"xref": xref, "status": "skipped_alpha", "orig_size": orig_size}
    else:
        im_rgb = im.convert("RGB")
        if force_grayscale or _is_effectively_grayscale(im_rgb):
            im = im_rgb.convert("L")
            is_gray = True
            converted_to_gray = True
        else:
            im = im_rgb
            is_gray = False

    new_w, new_h = orig_w, orig_h
    if max_dpi > 0 and eff_dpi > max_dpi * 1.04:
        scale = max_dpi / eff_dpi
        new_w = max(64, int(round(orig_w * scale)))
        new_h = max(64, int(round(orig_h * scale)))
        if new_w < orig_w and new_h < orig_h:
            im = im.resize((new_w, new_h), Image.Resampling.LANCZOS)

    if clean_bg and is_gray:
        lut = _make_lut(black_point, white_point)
        arr = np.asarray(im)
        if np.percentile(arr, 85) >= 180:
            im = Image.fromarray(lut[arr], mode="L")

    buf = io.BytesIO()
    if codec == "jp2":
        target_db = jp2_db if is_gray else min(42.0, jp2_db + 2.0)
        im.save(buf, format="JPEG2000", quality_mode="dB", quality_layers=[target_db])
    elif codec == "jpeg":
        target_q = jpeg_quality if is_gray else min(90, jpeg_quality + 6)
        save_kwargs: Dict[str, Any] = {"format": "JPEG", "quality": target_q, "optimize": True}
        if not is_gray:
            save_kwargs["subsampling"] = 2
        im.save(buf, **save_kwargs)
    else:
        raise ValueError(f"Unsupported codec: {codec}")

    new_bytes = buf.getvalue()
    new_size = len(new_bytes)
    if new_size >= orig_size * (1.0 - min_savings_ratio):
        return {
            "xref": xref,
            "status": "kept_original",
            "orig_size": orig_size,
            "candidate_size": new_size,
        }

    return {
        "xref": xref,
        "status": "compressed",
        "orig_size": orig_size,
        "new_size": new_size,
        "new_bytes": new_bytes,
        "converted_to_gray": converted_to_gray,
        "new_dims": (new_w, new_h),
    }


def _collect_image_tasks(doc: pdf.Document, cfg: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[int, int], int]:
    """Collect unique compressible image xrefs with their maximum effective display DPI."""
    xref_max_dpi: Dict[int, float] = {}
    xref_page_idx: Dict[int, int] = {}
    skipped_masked = 0

    for page_idx, page in enumerate(doc):
        rects_by_xref: Dict[int, List[pdf.Rect]] = {}
        for info in page.get_image_info(xrefs=True):
            xref = info.get("xref", 0)
            if xref:
                rects_by_xref.setdefault(xref, []).append(pdf.Rect(info["bbox"]))

        for im_tuple in page.get_images(full=True):
            xref = im_tuple[0]
            smask = im_tuple[1]
            width = im_tuple[2]
            height = im_tuple[3]
            if smask:
                skipped_masked += 1
                continue
            rects = rects_by_xref.get(xref)
            if rects:
                eff_dpi = max(
                    max(
                        width / max(0.1, r.width / 72.0),
                        height / max(0.1, r.height / 72.0),
                    )
                    for r in rects
                    if r.width > 1 and r.height > 1
                )
            else:
                eff_dpi = max(
                    width / max(0.1, page.rect.width / 72.0),
                    height / max(0.1, page.rect.height / 72.0),
                )
            if xref not in xref_max_dpi or eff_dpi > xref_max_dpi[xref]:
                xref_max_dpi[xref] = eff_dpi
                xref_page_idx[xref] = page_idx

    tasks: List[Dict[str, Any]] = []
    for xref, eff_dpi in sorted(xref_max_dpi.items()):
        try:
            raw_stream = doc.xref_stream_raw(xref)
            extracted = doc.extract_image(xref)
        except Exception:
            continue
        if not extracted or not extracted.get("image"):
            continue
        if extracted.get("bpc") == 1:
            continue
        tasks.append(
            {
                "xref": xref,
                "raw_bytes": extracted["image"],
                "orig_size": len(raw_stream),
                "eff_dpi": eff_dpi,
                **cfg,
            }
        )
    return tasks, xref_page_idx, skipped_masked


def _compact_text(text: str) -> str:
    return "".join(ch for ch in text if not ch.isspace())


def _simple_value(value: Any) -> Any:
    if isinstance(value, (pdf.Point, pdf.Rect)):
        return tuple(round(v, 4) for v in value)
    if isinstance(value, (list, tuple)):
        return tuple(_simple_value(v) for v in value)
    return value


def _link_key(link: Dict[str, Any]) -> Tuple[Tuple[str, Any], ...]:
    return tuple(
        sorted(
            (key, _simple_value(value))
            for key, value in link.items()
            if key not in {"xref", "id"}
        )
    )


def _outline_keys(outline: Sequence[Any]) -> List[Tuple[Any, ...]]:
    return [
        (
            tuple(row[:3]),
            tuple(
                sorted(
                    (key, _simple_value(value))
                    for key, value in row[3].items()
                    if key != "xref"
                )
            ),
        )
        for row in outline
    ]


def verify_compressed_pdf(source_path: Path, output_path: Path) -> Dict[str, Any]:
    """Verify page count, page labels, bookmarks, links, geometry, and text layer are preserved."""
    with pdf.open(source_path) as src, pdf.open(output_path) as dst:
        page_count = len(dst)
        if len(src) != page_count:
            raise ValueError(f"Page count changed: {len(src)} -> {page_count}")
        if src.get_page_labels() != dst.get_page_labels():
            raise ValueError("Page labels changed unexpectedly")
        if _outline_keys(src.get_toc(simple=False)) != _outline_keys(dst.get_toc(simple=False)):
            raise ValueError("Bookmarks/TOC changed unexpectedly")
        for idx in range(page_count):
            sp, dp = src[idx], dst[idx]
            if sp.rect != dp.rect or sp.rotation != dp.rotation:
                raise ValueError(f"Page {idx + 1} geometry or rotation changed")
            if _compact_text(sp.get_text("text")) != _compact_text(dp.get_text("text")):
                raise ValueError(f"Page {idx + 1} text layer changed during compression")
            if Counter(_link_key(lk) for lk in sp.get_links()) != Counter(_link_key(lk) for lk in dp.get_links()):
                raise ValueError(f"Page {idx + 1} links changed during compression")
    return {"verified": True, "verified_pages": page_count}


def compress_pdf(
    input_path: Path,
    output_path: Path,
    *,
    preset: str = "balanced",
    codec: Optional[str] = None,
    max_dpi: Optional[int] = None,
    jp2_db: Optional[float] = None,
    jpeg_quality: Optional[int] = None,
    clean_bg: Optional[bool] = None,
    black_point: Optional[int] = None,
    white_point: Optional[int] = None,
    force_grayscale: bool = False,
    min_savings_ratio: float = 0.08,
    workers: int = 0,
    verify: bool = True,
    quiet: bool = False,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    cfg = dict(PRESETS[preset])
    if codec is not None:
        cfg["codec"] = codec
    if max_dpi is not None:
        cfg["max_dpi"] = max_dpi
    if jp2_db is not None:
        cfg["jp2_db"] = jp2_db
    if jpeg_quality is not None:
        cfg["jpeg_quality"] = jpeg_quality
    if clean_bg is not None:
        cfg["clean_bg"] = clean_bg
    if black_point is not None:
        cfg["black_point"] = black_point
    if white_point is not None:
        cfg["white_point"] = white_point
    cfg["min_savings_ratio"] = min_savings_ratio
    cfg["force_grayscale"] = force_grayscale

    source_bytes = input_path.stat().st_size
    doc = pdf.open(input_path)
    total_pages = len(doc)

    try:
        tasks, xref_page_idx, skipped_masked = _collect_image_tasks(doc, cfg)
        cpu_count = os.cpu_count() or 4
        actual_workers = (
            min(workers, len(tasks), cpu_count)
            if workers > 0
            else (1 if len(tasks) <= 4 else min(8, len(tasks), max(1, cpu_count // 2)))
        )

        if not quiet:
            print(
                f"Compress: {input_path.name} ({source_bytes / 1024**2:.2f} MB, {total_pages} pages) | "
                f"images={len(tasks)}, preset={preset}, codec={cfg['codec']}, max_dpi={cfg['max_dpi']}, "
                f"clean_bg={cfg['clean_bg']}, workers={actual_workers}",
                flush=True,
            )

        results: List[Dict[str, Any]] = []
        if tasks:
            if actual_workers <= 1:
                for idx, task in enumerate(tasks, start=1):
                    results.append(_compress_image_task(task))
                    if not quiet and (idx % 50 == 0 or idx == len(tasks)):
                        print(f"  [{idx}/{len(tasks)}] images processed", flush=True)
            else:
                with ProcessPoolExecutor(max_workers=actual_workers) as pool:
                    futures = [pool.submit(_compress_image_task, task) for task in tasks]
                    done = 0
                    for fut in as_completed(futures):
                        results.append(fut.result())
                        done += 1
                        if not quiet and (done % 50 == 0 or done == len(tasks)):
                            print(f"  [{done}/{len(tasks)}] images processed", flush=True)

        compressed_count = 0
        kept_original = 0
        rgb_to_gray = 0
        errors = 0

        for res in results:
            status = res["status"]
            if status == "compressed":
                xref = res["xref"]
                page = doc[xref_page_idx[xref]]
                page.replace_image(xref, stream=res["new_bytes"])
                compressed_count += 1
                if res.get("converted_to_gray"):
                    rgb_to_gray += 1
            elif status == "decode_error":
                errors += 1
            else:
                kept_original += 1

        output_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".compress-pdf-", suffix=".pdf", dir=str(output_path.parent))
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            doc.save(tmp_path, garbage=4, deflate=True, clean=True, encryption=pdf.PDF_ENCRYPT_KEEP)
            doc.close()

            verify_report: Dict[str, Any] = {"verified": False}
            if verify:
                verify_report = verify_compressed_pdf(input_path, tmp_path)

            os.replace(tmp_path, output_path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
    finally:
        if not doc.is_closed:
            doc.close()

    output_bytes = output_path.stat().st_size
    ratio = (output_bytes / source_bytes) if source_bytes else 1.0
    warnings: List[str] = []
    if output_bytes >= source_bytes * 0.95:
        warnings.append("minimal_size_reduction: output is >= 95% of pre-compression size")
    if errors:
        warnings.append(f"image_decode_errors: {errors} images could not be re-encoded and were kept intact")

    return {
        "preset": preset,
        "codec": cfg["codec"],
        "max_dpi": cfg["max_dpi"],
        "clean_bg": cfg["clean_bg"],
        "pages": total_pages,
        "before_size_mb": round(source_bytes / 1024**2, 2),
        "after_size_mb": round(output_bytes / 1024**2, 2),
        "saved_mb": round((source_bytes - output_bytes) / 1024**2, 2),
        "size_ratio_pct": round(ratio * 100.0, 1),
        "images_total": len(tasks),
        "images_compressed": compressed_count,
        "images_kept_original": kept_original,
        "images_skipped_masked": skipped_masked,
        "rgb_converted_to_gray": rgb_to_gray,
        "warnings": warnings,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        **verify_report,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path, help="Input PDF file or directory of PDF files")
    p.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output PDF file (or output directory). Defaults to <stem>_compressed.pdf alongside input.",
    )
    p.add_argument(
        "--preset",
        choices=tuple(PRESETS.keys()),
        default="balanced",
        help="Compression preset: balanced (default, JP2 200dpi 33dB), crisp, compact, compat-jpeg",
    )
    p.add_argument("--codec", choices=("jp2", "jpeg"), default=None, help="Override image codec")
    p.add_argument("--max-dpi", type=int, default=None, help="Cap image resolution to this DPI")
    p.add_argument("--jp2-db", type=float, default=None, help="JPEG2000 target PSNR in dB (e.g. 30-38)")
    p.add_argument("--jpeg-quality", type=int, default=None, help="JPEG quality 1-95 (when codec=jpeg)")
    bg = p.add_mutually_exclusive_group()
    bg.add_argument("--clean-bg", dest="clean_bg", action="store_true", help="Remove paper grain & bleed-through on grayscale pages")
    bg.add_argument("--no-clean-bg", dest="clean_bg", action="store_false", help="Disable background whitening")
    p.set_defaults(clean_bg=None)
    p.add_argument("--black-point", type=int, default=None, help="Background clean black point (default 12)")
    p.add_argument("--white-point", type=int, default=None, help="Background clean white point (default 222)")
    p.add_argument("--grayscale", action="store_true", help="Convert all pages (including color covers) to grayscale")
    p.add_argument("--workers", type=int, default=0, help="Parallel worker processes (0 = auto)")
    p.add_argument("--no-verify", action="store_true", help="Skip post-save verification")
    p.add_argument("--quiet", action="store_true", help="Only print final JSON summary")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    input_path: Path = args.input.expanduser().resolve()
    if not input_path.exists():
        print(f"Error: input path does not exist: {input_path}", file=sys.stderr)
        return 2

    if input_path.is_file():
        out_path = (
            args.output.expanduser().resolve()
            if args.output is not None
            else input_path.with_name(f"{input_path.stem}_compressed.pdf")
        )
        if out_path == input_path:
            print("Error: output path must differ from input path", file=sys.stderr)
            return 2
        summary = compress_pdf(
            input_path,
            out_path,
            preset=args.preset,
            codec=args.codec,
            max_dpi=args.max_dpi,
            jp2_db=args.jp2_db,
            jpeg_quality=args.jpeg_quality,
            clean_bg=args.clean_bg,
            black_point=args.black_point,
            white_point=args.white_point,
            force_grayscale=args.grayscale,
            workers=args.workers,
            verify=not args.no_verify,
            quiet=args.quiet,
        )
        print(json.dumps({"source": str(input_path), "output": str(out_path), **summary}, ensure_ascii=False, indent=2))
        return 0

    if input_path.is_dir():
        pdf_files = sorted(p for p in input_path.glob("*.pdf") if not p.stem.endswith("_compressed"))
        if not pdf_files:
            print(f"No PDF files found in directory: {input_path}", file=sys.stderr)
            return 1
        out_dir = (
            args.output.expanduser().resolve()
            if args.output is not None
            else input_path.with_name(f"{input_path.name}_compressed")
        )
        summaries = []
        for idx, pdf_file in enumerate(pdf_files, start=1):
            if not args.quiet:
                print(f"\n=== [{idx}/{len(pdf_files)}] {pdf_file.name} ===", flush=True)
            out_file = out_dir / f"{pdf_file.stem}_compressed.pdf"
            summary = compress_pdf(
                pdf_file,
                out_file,
                preset=args.preset,
                codec=args.codec,
                max_dpi=args.max_dpi,
                jp2_db=args.jp2_db,
                jpeg_quality=args.jpeg_quality,
                clean_bg=args.clean_bg,
                black_point=args.black_point,
                white_point=args.white_point,
                force_grayscale=args.grayscale,
                workers=args.workers,
                verify=not args.no_verify,
                quiet=args.quiet,
            )
            summaries.append({"source": str(pdf_file), "output": str(out_file), **summary})
        print(json.dumps({"files": summaries}, ensure_ascii=False, indent=2))
        return 0

    print(f"Error: unsupported input path: {input_path}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
