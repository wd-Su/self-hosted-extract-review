import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from ocr_pdf import TextLine, _append_checkpoint, _checkpoint_fingerprint, _load_checkpoint
from quick_pdf import build_audit_summary
import pymupdf as pdf


TITLE = "Chapter 1 Mathematical Analysis"
SOURCE_BOX = [72, 125, 240, 145]


def sample_book():
    doc = pdf.open()
    doc.new_page().insert_text((72, 100), "Table of Contents")
    chapter = doc.new_page()
    chapter.insert_text((72, 120), "Chapter 1")
    chapter.insert_text((72, 140), "Mathematical Analysis")
    wrong = doc.new_page()
    wrong.insert_text((72, 18), TITLE)
    wrong.insert_text((72, 120), "Chapter 2 Mathematical Methods")
    wrong.insert_text((72, 140), f"See {TITLE} for definitions.")
    return doc


class QuickPdfTests(unittest.TestCase):
    def test_bookmark_audit_requires_a_complete_target_heading(self):
        with sample_book() as doc:
            for page, matched in [(3, False), (2, True)]:
                with self.subTest(page=page):
                    warnings, audit = build_audit_summary(
                        doc, [[1, TITLE, page]], {}, {}, do_ocr=False, do_toc=True,
                    )
                    self.assertEqual(audit["bookmark_checks"][0]["title_found_on_target"], matched)
                    self.assertEqual(any(w.startswith("bookmark_target_mismatch") for w in warnings), not matched)

    def test_reviewed_manifest_replaces_navigation_in_the_saved_copy(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, output, manifest = (root / name for name in ("draft.pdf", "reviewed.pdf", "nav.json"))
            with sample_book() as doc:
                doc.set_toc([[1, TITLE, 3]])
                doc[0].insert_link({"kind": pdf.LINK_GOTO, "from": pdf.Rect(SOURCE_BOX), "page": 2})
                doc[0].insert_link({
                    "kind": pdf.LINK_URI, "from": pdf.Rect(72, 175, 240, 195), "uri": "https://example.org/",
                })
                doc.save(source)
            manifest.write_text(json.dumps({
                "outline": [[1, TITLE, 2]],
                "links": [{"source_page": 1, "target_page": 2, "bbox": SOURCE_BOX}],
            }), encoding="utf-8")
            result = subprocess.run([
                sys.executable, "-X", "utf8", str(SCRIPTS / "quick_pdf.py"),
                "--mode", "toc", "--engine", "none", "--source", str(source),
                "--output", str(output), "--manifest", str(manifest), "--replace-navigation",
            ], capture_output=True, text=True, encoding="utf-8", check=True)
            self.assertEqual(json.loads(result.stdout)["navigation"]["links_replaced"], 1)
            with pdf.open(source) as draft, pdf.open(output) as reviewed:
                self.assertEqual(draft.get_toc(), [[1, TITLE, 3]])
                self.assertEqual(reviewed.get_toc(), [[1, TITLE, 2]])
                links = {link["kind"]: link for link in reviewed[0].get_links()}
                self.assertEqual(links[pdf.LINK_GOTO]["page"], 1)
                self.assertEqual(links[pdf.LINK_URI]["uri"], "https://example.org/")
                self.assertEqual([p.get_text() for p in draft], [p.get_text() for p in reviewed])

    def test_checkpoint_rejects_old_records_other_sources_and_other_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first, second = root / "first.pdf", root / "second.pdf"
            for path, text in ((first, "ALPHA"), (second, "BRAVO")):
                with pdf.open() as doc:
                    doc.new_page().insert_text((72, 100), text)
                    doc.save(path)
            self.assertEqual(first.stat().st_size, second.stat().st_size)
            checkpoint = root / "progress.jsonl"
            checkpoint.write_text(json.dumps({
                "source_size": first.stat().st_size, "dpi": 200, "src_idx": 1, "lines": [],
            }) + "\n", encoding="utf-8")
            settings = {"model_type": "small", "use_cls": True}
            fingerprint = _checkpoint_fingerprint(first, settings, 200, 0.5)
            _append_checkpoint(checkpoint, fingerprint, 0, [TextLine("ALPHA", (1, 2, 3, 4), .99)], .1)
            self.assertEqual(list(_load_checkpoint(checkpoint, fingerprint)), [0])
            cases = [
                (second, settings, 200),
                (first, {**settings, "model_type": "medium"}, 200),
                (first, {**settings, "use_cls": False}, 200),
                (first, settings, 250),
            ]
            for path, config, dpi in cases:
                with self.subTest(path=path.name, config=config, dpi=dpi):
                    other = _checkpoint_fingerprint(path, config, dpi, 0.5)
                    self.assertEqual(_load_checkpoint(checkpoint, other), {})


if __name__ == "__main__":
    unittest.main()
