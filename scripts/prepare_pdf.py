"""Prepare independent PDF-page work units and optional layout evidence."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess

import pymupdf


def write_atomic(path, data):
    tmp = path.with_suffix(path.suffix+".part")
    tmp.write_bytes(data)
    tmp.replace(path)


def write_json(path, value):
    write_atomic(path, (json.dumps(value, ensure_ascii=False, indent=2)+"\n").encode("utf-8"))


def page_numbers(spec, total):
    if not spec:
        return range(1,total+1)
    result = []
    for item in spec.split(","):
        first, separator, last = item.strip().partition("-")
        low, high = int(first), int(last if separator else first)
        if not 1 <= low <= high <= total:
            raise ValueError(f"Page selection outside 1–{total}")
        result.extend(range(low,high+1))
    return sorted(set(result))


def native_lines(page):
    lines = []
    for block in page.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT)["blocks"]:
        for line in block.get("lines", []):
            value = "".join(span["text"] for span in line["spans"]).strip()
            if value:
                box = pymupdf.Rect(line["bbox"]) * page.rotation_matrix
                lines.append({"text": value, "bbox": list(box)})
    return lines


class WinOCR:
    def __init__(self, language):
        ps = shutil.which("powershell.exe")
        if not ps:
            raise RuntimeError("Windows PowerShell is unavailable; choose Tesseract or no OCR.")
        script = Path(__file__).with_name("winocr.ps1")
        cmd = [ps,"-NoLogo","-NoProfile","-NonInteractive","-File",str(script)]
        if language:
            cmd.extend(["-Language",language])
        self.child = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                                      encoding="utf-8", bufsize=1, creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))

    def read(self, image):
        self.child.stdin.write(str(image.resolve())+"\n")
        self.child.stdin.flush()
        output = self.child.stdout.readline()
        if not output:
            raise RuntimeError("Windows OCR worker ended unexpectedly.")
        response = json.loads(output)
        if response.get("error"):
            raise RuntimeError(response["error"])
        return response["lines"], response.get("text_angle") or 0

    def close(self):
        try:
            self.child.stdin.close()
            self.child.wait(timeout=5)
        except (BrokenPipeError,subprocess.TimeoutExpired):
            self.child.kill()
            self.child.wait(timeout=5)
        finally:
            self.child.stdout.close()


def tesseract_lines(image, language):
    binary = shutil.which("tesseract")
    if not binary:
        raise RuntimeError("Tesseract executable is unavailable.")
    cmd = [binary,str(image),"stdout"]
    if language:
        cmd.extend(["-l",language])
    cmd.append("tsv")
    result = subprocess.run(cmd,capture_output=True,encoding="utf-8",timeout=90,check=True)
    grouped = {}
    for row in csv.DictReader(io.StringIO(result.stdout),delimiter="\t"):
        if row["level"] != "5" or not row["text"].strip():
            continue
        key = tuple(row[k] for k in ("block_num","par_num","line_num"))
        x,y,w,h = (int(row[k]) for k in ("left","top","width","height"))
        grouped.setdefault(key,[]).append((row["text"],(x,y,x+w,y+h)))
    return [{"text":" ".join(value for value,_ in words),
             "bbox":[min(b[0] for _,b in words),min(b[1] for _,b in words),
                     max(b[2] for _,b in words),max(b[3] for _,b in words)],
             "words":[{"text":value,"bbox":box} for value,box in words]} for words in grouped.values()]


def prepare(args):
    source, root = args.source.resolve(strict=True), args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    layout, images = root/"page_layout", root/"images"
    layout.mkdir(exist_ok=True)
    images.mkdir(exist_ok=True)
    with source.open("rb") as file:
        digest = hashlib.file_digest(file,"sha256").hexdigest() if hasattr(hashlib,"file_digest") else hashlib.sha256(file.read()).hexdigest()
    state = root/"preparation.json"
    if state.exists() and json.loads(state.read_text(encoding="utf-8")).get("source_sha256") != digest:
        raise ValueError("This preparation directory belongs to a different source PDF.")
    manifest = []
    win = WinOCR(args.language) if args.ocr == "windows" else None
    try:
        with pymupdf.open(source) as doc:
            selected = page_numbers(args.pages,len(doc))
            for i in selected:
                page, unit = doc[i-1], f"p{i:04d}"
                w,h = page.rect.width,page.rect.height
                lines = native_lines(page)
                scanned = not lines or args.force_ocr
                text_angle = 0
                hint = {"id":unit}
                if scanned or args.render_all:
                    scale = min(args.width/w,args.max_edge/max(w,h))
                    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale,scale),colorspace=pymupdf.csGRAY if args.grayscale else pymupdf.csRGB,alpha=False)
                    width,height = pix.width,pix.height
                    path = images/f"{unit}.jpg"
                    write_atomic(path,pix.tobytes("jpg",jpg_quality=args.jpeg_quality))
                    hint["image"] = path.relative_to(root).as_posix()
                    if scanned and args.ocr != "none":
                        if win:
                            lines, text_angle = win.read(path)
                        else:
                            lines = tesseract_lines(path,args.language)
                    else:
                        for line in lines:
                            line["bbox"] = [x*(width/w if index%2==0 else height/h) for index,x in enumerate(line["bbox"])]
                else:
                    width,height = w,h
                for index,line in enumerate(lines,1):
                    line["id"] = index
                baseline = "\n".join(line["text"] for line in lines)
                if len(baseline)>args.hint_chars:
                    half=args.hint_chars//2
                    baseline=baseline[:half]+"\n[OCR hint shortened]\n"+baseline[-half:]
                hint["text"] = f"Physical PDF page {i}.\n<source_text>\n{baseline}\n</source_text>"
                write_json(layout/f"{unit}.json",{"page":i,"width":width,"height":height,"pdf_width":w,"pdf_height":h,
                                                  "coordinate_space":"displayed-page","text_angle":text_angle,"lines":lines})
                manifest.append(hint)
            write_json(state,{"source_sha256":digest,"source_pages":len(doc),"units":len(manifest)})
    finally:
        if win:
            win.close()
    payload="".join(json.dumps(unit,ensure_ascii=False)+"\n" for unit in manifest)
    write_atomic(root/"units.jsonl",payload.encode("utf-8"))
    print(f"Prepared {len(manifest)} work units.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--pages",help="Physical pages, e.g. 1-3,8; default: all")
    p.add_argument("--ocr",choices=["none","windows","tesseract"],default="none")
    p.add_argument("--language",help="OCR engine language, e.g. zh-Hans for Windows or chi_sim+eng for Tesseract")
    p.add_argument("--force-ocr",action="store_true",help="OCR even pages with a native text layer")
    p.add_argument("--render-all",action="store_true",help="Retain source image evidence for every page")
    p.add_argument("--grayscale",action="store_true")
    p.add_argument("--width",type=int,default=1370)
    p.add_argument("--max-edge",type=int,default=2300)
    p.add_argument("--jpeg-quality",type=int,default=88)
    p.add_argument("--hint-chars",type=int,default=3500)
    args=p.parse_args()
    if args.width<300 or args.max_edge<args.width or not 40<=args.jpeg_quality<=100 or args.hint_chars<100:
        p.error("Invalid image or OCR hint sizes.")
    if args.force_ocr and args.ocr=="none":
        p.error("--force-ocr requires a selected OCR engine.")
    prepare(args)


if __name__=="__main__":
    main()
