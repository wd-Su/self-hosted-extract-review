# 本机 PDF 快速处理

直接运行 `scripts/quick_pdf.py`，默认用 [scanned-pdf-ocr 的实现](../scripts/ocr_pdf.py)及 RapidOCR 的 PP-OCRv6 small 模型写入文字层，再根据印刷目录和正文证据生成跳转。三种模式都保留 PDF 原页画面，可直接在终端运行。需要 Python 3.10+ 和 [PDF 脚本依赖](../requirements.txt)。模型文件首次缺失时由 RapidOCR 下载，也可用 `--model-dir` 指定已经准备好的本地模型缓存。

| 模式 | 结果 |
|---|---|
| `toc` | 添加有依据的侧栏书签及页内跳转。对于扫描目录，可以临时识别目录页和少量目标页，识别结果只用于定位目录文字和跳转目标。 |
| `ocr` | 把本机 OCR 的识别框写成可搜索、可选的 PDF 文字层。RapidOCR 跳过已有至少 20 个可提取字符的页。 |
| `ocr+toc` | 默认模式。先写入 OCR 文字层，再用同次识别的证据添加目录导航。 |

## 常用命令

从 skill 根目录运行，或把脚本改成绝对路径。Windows PowerShell 可将 `python` 写作 `python -X utf8`。

```powershell
python -m pip install -r requirements.txt
python scripts/quick_pdf.py --source input.pdf --output searchable-with-toc.pdf
python scripts/quick_pdf.py --source input.pdf --output compact-searchable-with-toc.pdf --no-cls --compress
python scripts/quick_pdf.py --mode toc --source input.pdf --output navigable.pdf
python scripts/quick_pdf.py --mode ocr --source input.pdf --output searchable.pdf
```

- RapidOCR 默认用 `--language ch --dpi 200 --ocr-workers 0`。工作进程数默认为按页数与 CPU 自动选择，可用 `--ocr-workers 1` 限制为单进程。扫描字很小时可调高 DPI。**直立中文扫描书建议加 `--no-cls`**，避免目录点线触发 180° 翻转乱码；超过 50 页的长书建议加 `--checkpoint progress.jsonl` 支持断点续跑。独立 OCR 脚本的批量处理和 `--font` 等参数见 `python scripts/ocr_pdf.py --help`。
- 断点按 PDF 内容哈希和识别设置匹配。换书、DPI、模型或方向分类设置后会重新识别，旧格式的断点记录也会跳过。
- 从脚本或调度器接入时，可加 `--quiet` 只接收最终的 JSON 摘要。
- 可显式切换 `--engine windows --language zh-Hans` 或 `--engine tesseract --language chi_sim+eng`。`--engine auto` 选择系统 OCR 或 Tesseract。仅处理已有文字或已提供目录清单的 PDF 时可用 `--engine none`。
- `--pages 11-15,20` 只为所列物理页写入 OCR，交付 PDF 仍保留全部页。
- 自动发现目录时先看前 24 个物理页。目录位置已知时用 `--toc-pages 5-10`。印刷上的正文第 1 页如果对应 PDF 第 11 页，可同时给 `--body-page-one 11` 校准阿拉伯数字页码。含多段独立页码的书用已核验的物理页清单。
- 目录有歧义或没有可识别的印刷目录时，用 `--manifest navigation.json`。默认保留已有导航。需要把已核验的更正写入草稿时，同时加 `--replace-navigation`。

```json
{
  "outline": [[1, "第一章", 11], [2, "1.1 概论", 12]],
  "links": [{"source_page": 5, "target_page": 11, "bbox": [72, 120, 360, 142]}]
}
```

物理页码从 1 开始。矩形使用未旋转的 PDF 页面点坐标。只需侧栏书签时可省略 `links`。公式、双栏和细小文字的识别仍取决于本机引擎；快速模式的用途是日常搜索、复制和导航。命令保存后重开 PDF 核对页数、渲染、文本和链接，只发布到指定的新路径。

执行更正时，`outline` 应提供完整的已核验书签树。只更正页内跳转时可省略它。脚本替换同一行上可唯一定位的原有内部链接，保留其他链接。遇到冲突或多个候选时会报错。

```powershell
python scripts/quick_pdf.py --mode toc --engine none --source draft.pdf --output reviewed.pdf --manifest navigation.json --replace-navigation
```

## 轻量 AI 把关（快速模式必做，极省 token）

快速模式不逐页用大模型审核正文，但交付前必须由当前 Agent 做三步轻量把关（正常通过仅消耗 ~200–300 token 的 JSON 摘要）：

1. **跑前体检选参（0 token）**：先用 PyMuPDF 看一眼总页数、是否已有书签/文字层和页面旋转角度。常规直立中文扫描书优先加 `--no-cls`；超过 50 页的长书加 `--checkpoint`；若已知原书有明确文字层只需补目录，直接用 `--mode toc --engine none`。
2. **跑后必审 JSON 摘要（~200–300 token）**：`quick_pdf.py` 输出自动包含 `warnings` 红灯列表和 `audit` 抽样：
   - `audit.bookmark_checks`：抽查最多 5 条书签，寻找目标页上的完整标题和章节编号。标题前缀或正文里的提及不足以通过。结果含 `title_found_on_target` 和目标页的短文本片段。
   - `audit.ocr_text_samples` 与 `audit.low_text_page_count`：抽查 3 页正文识别片段及少字页比例。
   - **绿灯放行条件**：`warnings` 为空、抽查书签全部命中目标页、OCR 样本可读正常 → 直接交付，无需额外看图。
3. **仅在命中红灯时定向看图兜底（只看问题页，不看全书）**：
   - **目录告警**：把出问题的印刷目录页和必要的目标标题区交给当前 Agent。结合印刷页码、正文标题和测得的目录行框确认更正，然后用上面的替换命令写入新副本。重开更正后的 PDF，核对被修改的书签及链接落点。
   - **OCR 红灯**（`high_ratio_low_text_pages`、`missing_font_chars` 或 `ocr_text_samples` 明显乱码/缺字）：只渲染 **1–2 页**异常页确认是空白/插图还是识别失败；若属扫描偏淡或字号过小，提高 `--dpi 250–300` 或换 `--model-type medium` 定向或全本重跑。

## 可选识别后智能压缩（`--compress` / `scripts/compress_pdf.py`）

当扫描版 PDF 体积过大（如百兆以上的高码率灰度/伪彩扫描书）时，可在 `quick_pdf.py` 中启用可选的**识别后压缩**。压缩会在**原始高分扫描件完成 OCR、目录写入与无损校验之后**执行，保证识别率零折损，并在压缩后再次复验页数、页标签、文字层、书签和全部点击链接完全不变：

```powershell
# OCR + 目录完成后自动压缩（默认 balanced：JPEG2000 33dB + 200 DPI 上限 + 灰度页轻度去底灰透字）
python scripts/quick_pdf.py --source huge_scan.pdf --output small_searchable.pdf --no-cls --compress

# 指定更保真或更紧凑预设，或覆盖编码/DPI/去底灰行为
python scripts/quick_pdf.py --source huge_scan.pdf --output crisp_searchable.pdf --no-cls --compress-preset crisp
python scripts/quick_pdf.py --source huge_scan.pdf --output legacy_searchable.pdf --no-cls --compress-preset compat-jpeg

# 也可对已有成品（包括完整审核工作流导出的 PDF）单独执行压缩
python scripts/compress_pdf.py reviewed.pdf -o reviewed_compressed.pdf --preset balanced
```

| 预设 (`--compress-preset`) | 编码 | 最大 DPI | 质量 | 去底灰透字 | 适用场景 |
| --- | --- | --- | --- | --- | --- |
| `balanced`（默认） | `jp2` | `200` | `33 dB` | 开 (`white=222`) | 通用扫描教材、含灰度插图/工程图（常见缩小 60%–75%） |
| `crisp` | `jp2` | `240` | `36 dB` | 开 (`white=230`) | 极密公式、精细图纸、高保真归档 |
| `compact` | `jp2` | `180` | `30 dB` | 开 (`white=216`) | 移动端阅读、极限省空间 |
| `compat-jpeg` | `jpeg` | `200` | `Q70` | 开 (`white=222`) | 需兼容极老旧不支持 JPEG2000 的 PDF 阅读器 |

- 自动区分真彩封面/彩图与伪彩灰度扫描页；单张图压缩节省不足 8% 时自动保留原流，绝不反向膨胀。
- 含深色底纹或古籍原色需保留纸张原貌时，可加 `--compress-no-clean-bg`（独立脚本为 `--no-clean-bg`）。
- 启用压缩后，最终 JSON 摘要的 `compression` 字段会报告 `before_size_mb`、`after_size_mb`、`saved_mb`、`size_ratio_pct` 和 `verified`。
