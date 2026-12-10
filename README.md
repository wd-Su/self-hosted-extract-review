# Self-Hosted Extract & Review

**English** | [简体中文](README.zh-CN.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B%20(3.10%2B%20for%20PDF%20export)-blue.svg)](#requirements)
[![API: OpenAI-Compatible](https://img.shields.io/badge/API-OpenAI--Compatible-green.svg)](#pipeline-tools)
[![Agent Skill](https://img.shields.io/badge/Agent%20Skill-SKILL.md-purple.svg)](SKILL.md)

A production-tested **AI Agent Skill** and **standalone batch pipeline** for high-accuracy extraction, independent verification, and validated export of PDFs, scanned books, long documents, and structured datasets using local, self-hosted, or user-authorized API models.

The Agent Skill entry point is [SKILL.md](SKILL.md). Models, endpoints, concurrency, and tools are configured per task—compatible with local tools, self-hosted OpenAI-compatible servers (vLLM, SGLang, Ollama, llama.cpp, etc.), authorized APIs, native batch APIs, or existing agent orchestrators.

For a searchable scanned PDF with navigation, run `python scripts/quick_pdf.py --source input.pdf --output searchable.pdf`. It uses the integrated `scanned-pdf-ocr` implementation (RapidOCR with PP-OCRv6), keeps the visible source pages by default, adds evidenced navigation, and emits a compact `warnings` + `audit` JSON summary so an agent can gatekeep quality with minimal tokens (inspecting only the few printed TOC or flagged pages if warnings fire, without page-by-page review). For oversized scans, add `--compress` (or `--compress-preset balanced|crisp|compact|compat-jpeg`) to run smart post-OCR image compression (`scripts/compress_pdf.py`) *after* recognition and TOC verification, shrinking typical scans by 60%–75% while verifying that text layers, bookmarks, and links remain 100% intact. Choose `--mode toc` for navigation or `--mode ocr` for the text layer alone. Full page-by-page model review is a separate workflow. [Local PDF commands, compression & gatekeeping](references/pdf-quick.md)

## Showcase: 485-Page Scanned Textbook

End-to-end result on a 485-page pure-image Chinese CS textbook (*Computer Networks, 8th Ed.* / 《计算机网络（第8版）》) using local Quick Mode + Lightweight AI Gatekeeping:

![Real-World Benchmark and Lightweight AI Gatekeeping](assets/demo-gatekeeping-benchmark.png)

### 1. Lossless Searchable Dual-Layer PDF (Before vs. After)

Every scanned page stays 100% pixel-identical while an aligned invisible text layer with subsetted CJK fonts (`+2.44 MB`, 0 missing glyphs across 561,312 characters) makes prose, headings, and architecture diagrams immediately searchable and copyable:

![Before vs After Searchable Dual-Layer PDF](assets/demo-ocr-searchable.png)

### 2. Verified 3-Level Sidebar Outline & Clickable Printed TOC

Upgraded from 17 coarse chapter-only bookmarks (0 links) to **252 verified 3-level bookmarks** and **247 pixel-aligned clickable TOC hotspots** across pages 6–11—all verified exact at `printed_page + 11` while inspecting only the 6 printed TOC pages (zero LLM tokens on the 479 body pages):

![3-Level Sidebar Bookmarks and Clickable Printed TOC](assets/demo-toc-navigation.png)

## Key Features

- **Zero-dependency batch runner (`scripts/run_units.py`)**: Built purely on the Python 3.9+ standard library for any OpenAI-compatible `/v1` vision/chat endpoint.
- **Checkpoint & OOM-safe resumption**: Writes atomic per-unit `<id>.json` checkpoints with request fingerprints; detects `provider_out_of_memory`, pauses new dispatches cleanly while draining in-flight requests, and resumes only pending/failed units.
- **Independent multi-context verification**: Designed for subagent (or fresh-session) review against original source evidence so extraction errors, missing formula numbers, and TOC anomalies are caught before delivery.
- **Precision scanned-PDF reconstruction (`scripts/prepare_pdf.py`, `scripts/export_pdf.py`)**:
  - Extracts native text layers or renders visual evidence with optional **Windows OCR** (`scripts/winocr.ps1`, including skew angle & word bounding boxes) or **Tesseract**.
  - Aligns invisible selectable text strictly to measured word boxes and scanned ink geometry (`scripts/layout_alignment.py`), preserving original scan appearance while keeping full LaTeX formulas in a companion Markdown file.
  - Automatically generates verified sidebar bookmarks and clickable in-page Table of Contents links (`scripts/toc_navigation.py`).
- **Context-light orchestration**: Full OCR payloads and model responses stay on disk while orchestrator sessions only consume concise counts, paths, and suspect unit IDs.

## Workflow Overview

```mermaid
flowchart TD
    A[Verify configured routes, quotas & acceptance criteria] --> B[Register work units & dispatch independent tasks]
    B --> C[Prepare source text, page images & OCR geometry in parallel]
    B --> D[Prepare TOC evidence, coverage & format checks in parallel]
    C --> E[Choose execution mode & concurrency within available budget]
    E --> F[Process independent units in parallel]
    F -. Out of memory / decoding OOM .-> P[Pause dispatch, save in-flight results & report pending count]
    P --> E
    F --> G[Write full results & checkpoints to disk]
    G -. Concise summary .-> S[Orchestrator reads counts, paths & suspect IDs]
    G --> V[Independent subagents verify against originals & record verdicts]
    D --> V
    V --> H{Coverage, content & alignment all verified?}
    H -- Suspects --> I[Crop/re-run or targeted re-review]
    I --> F
    H -- Pass --> J[Generate deliverables & re-open to verify]
```

## Repository Layout

```text
.
├── SKILL.md                      # Agent Skill entry point (Chinese)
├── README.md                     # English documentation (this file)
├── README.zh-CN.md               # Chinese documentation
├── assets/                       # README showcase figures (real textbook run)
├── references/
│   ├── pdf-quick.md              # Local OCR and navigation modes (Chinese)
│   └── pdf-workflow.md           # Detailed scanned-PDF extraction & export guide (Chinese)
├── scripts/
│   ├── quick_pdf.py              # Local OCR, PDF navigation & optional post-OCR compression entry point
│   ├── ocr_pdf.py                # Integrated scanned-pdf-ocr implementation
│   ├── compress_pdf.py           # Smart post-OCR scanned-PDF compressor (JP2/JPEG, bg clean, lossless checks)
│   ├── run_units.py              # Zero-dependency parallel batch runner (Python 3.9+ stdlib)
│   ├── prepare_pdf.py            # PDF page renderer & OCR layout extractor
│   ├── export_pdf.py             # Searchable PDF overlay, bookmark & Markdown exporter
│   ├── layout_alignment.py       # Word-box & ink-geometry text alignment engine
│   ├── toc_navigation.py         # Verified TOC link & bookmark planner
│   └── winocr.ps1                # Windows Runtime OCR worker (word boxes + text angle)
├── requirements.txt              # Dependencies for the PDF tools
└── LICENSE                       # MIT License
```

## Requirements

- **Batch runner (`scripts/run_units.py`)**: Python **3.9+** (standard library only, no third-party dependencies).
- **PDF tools** use Python **3.10+**. Install PyMuPDF, fontTools, and the default RapidOCR runtime with:
  ```bash
  pip install -r requirements.txt
  ```
- **Optional local OCR**:
  - Windows OCR: Windows PowerShell with the target OCR language pack installed (`--ocr windows`).
  - Tesseract: `tesseract` binary and corresponding language data (`--ocr tesseract`).

## Context Verification & Parallel Scheduling

1. **Verify actual routing and request budgets.** Check the active model, endpoint, and client context window loaded in the current session, and confirm real capacity via service configs, account dashboards, or verified run logs. Budgets include system instructions, tool calls, conversation history, and returned payloads; unit requests also count images, outputs, and any reasoning tokens billed against the window. Leave headroom for the next turn. When an orchestrator session nears its context budget, save progress and resume in a fresh session using the same manifest and results directory after re-verifying routes.
2. **Choose concurrency based on config and quotas.** User-configured concurrency is the target; actual dispatch is bounded by service concurrency and rate quotas (in-flight limit, RPM, TPM, per-request input/image limits, and cost budget). If known quotas cover the batch, dispatch directly at the configured level. If self-hosted capacity is unknown, benchmark concurrency on representative units and compare *verified-pass throughput*. All callers sharing an endpoint, account quota, or GPU count toward the same budget.
3. **Let workers choose methods autonomously.** Dispatch independent page ranges, evidence preparation, and verification jobs in parallel. Handoffs specify scope, unit IDs, dedicated output paths, acceptance criteria, and available resources. Workers may pick tools, chunking, and scheduling strategies within authorized bounds, with a single writer per unit. Aggregation checks for missing or duplicate IDs, merges in source order, and publishes uniformly.

When resources cover the entire batch, all independent units can be processed in a single wave—each with its own request and result—or mapped onto a provider's native Batch API or another scheduler using the same unit IDs, quality checks, and checkpoints. If decoding runs out of memory, pause new dispatches, let in-flight tasks save their checkpoints, adjust resources/request options/concurrency, and resume only failed or missing units.

## Independent Verification

Assign review subagents in a fresh context to compare initial outputs against the original source material. Typically, review representative units across page ranges in parallel alongside suspect units flagged by structural checks. For PDFs, split non-overlapping verification tasks across formulas & tables, TOC navigation targets, and selectable text-box alignment. If subagents are unavailable, run the same verification in a separate session. Initial extraction and independent review may use the same validated model.

Each review record stores:
- Unit ID or physical page number
- Source path and evidence region
- Verdict (`pass`, `needs_revision`, or `unverifiable`) and any required edits

The aggregating worker verifies evidence, merges revisions, and re-validates. Final delivery reports initial extraction coverage and independent review coverage separately, noting whether reviews covered full units or targeted regions. When full per-unit second review is requested, every unit must have an independent review record.

## Quick Start with Agent Orchestrators (e.g., `dsh`)

You can register this repository inside any agent skills directory or point your agent directly to `SKILL.md`.

In `dsh` (or another agent CLI/orchestrator), select your configured and authorized model endpoint and start a task with a prompt like:

```text
Please read self-hosted-extract-review/SKILL.md and follow its workflow.
Input: <file or directory>. Deliverable: <target format>.
Use my authorized model, endpoint, and concurrency settings.
Extract and review by independent units, running evidence preparation, validation, and suspect checks in parallel.
Dispatch review subagents to verify representative units and suspects against the originals, recording locations and verdicts.
Choose appropriate tools and chunking autonomously. Write full results to files and return only concise summaries to the session.
Dispatch within known quotas and capacity until full processing, verification, and delivery are complete.
```

> **Note**: When passing an explicit path, use the local absolute path to `SKILL.md`. Keep full OCR payloads and raw replies in files written by batch processes so the orchestrator session only sees statistics, suspect unit IDs, and output paths. On Windows, use `python -X utf8` for Python diagnostic scripts that print Unicode.

When using `dsh` in headless mode, verify active routing because desktop and headless profiles may differ. Example PowerShell invocation with a self-hosted override patch:

```powershell
Get-Content -Raw -Encoding utf8 $taskFile | dsh --profile headless --patch $selfHostedPatch -
```

To avoid consuming commercial API quota, confirm that the orchestrator's main model, all subagents, and all batch scripts point to the same authorized self-hosted environment or designated self-hosted endpoint. Self-hosted HTTP inference still incurs token/compute usage and GPU instance billing according to your hosting setup.

## Pipeline Tools

### 1. Prepare PDF Evidence (Optional)

Prepare per-page work units (`units.jsonl`), rendered page images, and word-level OCR layout geometry (`page_layout/`):

```bash
python scripts/prepare_pdf.py \
  --source input.pdf \
  --out work \
  --pages 1-3,12 \
  --render-all \
  --ocr windows \
  --language zh-Hans
```

Omit `--pages` to process the entire document once parameters are validated. Use `--ocr tesseract` on Linux/macOS (or `--ocr none` to render images without local OCR). Multiple `prepare_pdf.py` processes can run in parallel across disjoint page ranges.

### 2. Run Parallel Batch Extraction (`scripts/run_units.py`)

`scripts/run_units.py` requires only the Python 3.9+ standard library and talks directly to any OpenAI-compatible endpoint. Prepare a UTF-8 `units.jsonl` file where each line has a stable `id`, `text`, and an optional `image` path relative to the manifest directory (or `--assets`), plus an `instruction.txt` defining formatting, anomaly markers, and no-hallucination rules:

```jsonl
{"id":"p0001","text":"Physical PDF page 1. Local OCR candidate text follows...","image":"images/p0001.jpg"}
{"id":"record-020","text":"Insert the record to verify along with bounded source evidence."}
```

Configure `OCR_BATCH_BASE_URL`, `OCR_BATCH_MODEL`, and (when required by your endpoint) `OCR_BATCH_API_KEY`. Point the base URL to your API root (e.g., `http://localhost:8000/v1`). Supply secrets via environment variables or a secret manager—never store keys in manifests or logs.

Set `REVIEW_WORKERS` (or `--workers`) to control in-flight concurrency. For example, if 434 independent units fit within your server capacity, rate limits, image limits, and budget, you can submit `--workers 434` in a single wave (`--workers` bounds in-flight requests; RPM/TPM quotas are managed separately). Use `--dry-run` first to validate inputs without making API calls:

```bash
python scripts/run_units.py --units units.jsonl --instruction instruction.txt \
  --out-dir results --dry-run

python scripts/run_units.py --units units.jsonl --instruction instruction.txt \
  --out-dir results --workers "$REVIEW_WORKERS"
```

Key operational behaviors:
- **Per-endpoint local mutual exclusion**: Local batch runs for the same user serialize per endpoint automatically. If multiple URLs share the same underlying GPU server, pass the same `--pool-id NAME` on each command. Remote hosts and direct orchestrator calls still share the same capacity budget.
- **Graceful OOM handling**: When an explicit `provider_out_of_memory` response is received, the runner stops dispatching new requests, waits for in-flight requests to write their checkpoints, and reports `stopped_on_oom` plus the `pending` count. Adjust concurrency or unit size and re-run against the same `--out-dir` to resume.
- **Fingerprinted checkpoints & model options**: Each unit writes `<id>.json` with status, output, request fingerprint, and usage metrics. Pass provider-specific request options (e.g., reasoning toggles or sampling limits) via `--request-options options.json`. When switching models, verify API protocol, model name, vision support, max output tokens, and provider-specific options rather than reusing another model's config.

### 3. Export Verified Searchable PDF & Markdown (Optional)

After verifying coverage, spot-checking suspect units, and validating formatting, export a searchable PDF with calibrated invisible text overlays, bookmarks, clickable TOC links, and a companion Markdown file (preserving full formulas):

```bash
python scripts/export_pdf.py \
  --source input.pdf \
  --results-dir work/results \
  --layout-dir work/page_layout \
  --accept-ok \
  --font /path/to/font.ttf \
  --output reviewed.pdf \
  --markdown reviewed.md
```

To add/update TOC navigation only without overlaying selectable text:

```bash
python scripts/export_pdf.py --source input.pdf --no-overlay --output navigable.pdf
```

For full details on word-box alignment, ink verification, TOC offset checks, and explicit manifests, see [PDF Workflow Guide (Chinese)](references/pdf-workflow.md).

## Field Notes

- **Verify endpoints with a real request.** Web chat UIs, status dashboards, and model APIs often live on different URLs or ports. Copy the active API endpoint from your service console, preserve hostname and port, and verify `/models` plus a short test request.
- **Re-review low-confidence regions locally.** In scanned books, TOC dot leaders easily trigger repetition loops, and multi-line equation blocks often drop per-line equation numbers. Splitting or cropping suspect regions is far cheaper than re-running entire chapters.
- **Compare total usage alongside quality.** Direct per-page calls and orchestrator-driven calls can produce similar text quality, but orchestrator tool calls, multi-turn history, and reasoning tokens still consume compute budget.

## License

This project is licensed under the [MIT License](LICENSE).
