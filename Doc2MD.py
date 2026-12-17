import base64
import hashlib
import io
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Optional, Tuple

import pymupdf
import requests
import streamlit as st
from PIL import Image, ImageDraw, ImageFont

SUPPORTED_IMAGES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"}
SUPPORTED_PDFS = {".pdf"}
CACHE_SCHEMA_VERSION = "v6"

# Prefix list preserved when rejoining hyphenated PDF line wraps
HYPHEN_KEEP_PREFIXES = {
    "auto", "bi", "call", "co", "code", "content", "cross", "data", "dead",
    "domain", "end", "error", "file", "fine", "first", "full", "graph", "hand",
    "head", "high", "in", "line", "long", "low", "macro", "mid", "multi",
    "name", "non", "off", "on", "one", "open", "out", "path", "per", "post",
    "pre", "re", "real", "repo", "rule", "run", "self", "short", "single",
    "source", "step", "string", "sub", "supply", "text", "third", "three",
    "time", "token", "tool", "top", "tree", "two", "type", "well", "work",
    "zero",
}

SYSTEM_PROMPT = """Convert this document page into clean, complete GitHub-Flavored Markdown.

Rules:
1. COMPLETE TRANSCRIPTION: Transcribe EVERY paragraph, bullet list, table, equation, and reference from top to bottom. On Page 1, keep the full title, authors, and affiliations. Never invent headings (such as "Abstract" or "Page N") that are not on the page. Omit only standalone page numbers.
2. HEADINGS: `#` for the document title on Page 1 only; `##` for major sections (`## Abstract`, `## 1 Introduction`, `## 4 Evaluation`, `## References`); `###` for subsections (`### 2.1 ...`, `### 4.1 ...`). Format table/figure captions as **bold**, never `#`.
3. TABLES: Keep every table intact with its exact columns, headers, and individual rows. Use `| |` for empty cells. Never drop a table or merge distinct rows together.
4. VISUALS:
   - Photo/object/icon (outside tables): `> **[Image]:** <1-2 sentence description>`
   - Diagram/flowchart/chart/plot: `> **[Diagram Explanation]:**` followed by clear bullet points explaining every box, step, arrow/loop, slice, and legend item.
5. CODE & MATH: Use backticks for function names, CLI commands, identifiers, and file paths (`realpath()`, `~/.ssh`); use `$...$` only for math formulas (`$w_{in}$`).
6. OUTPUT: Output ONLY raw Markdown. Never echo `<page_text>` tags, prompt instructions, or ```markdown fences.
"""

VISUAL_EXPLAINER_PROMPT = """Inspect this cropped figure from a document page and describe it in Markdown blockquote format.

- If it is a DIAGRAM, FLOWCHART, ARCHITECTURE FIGURE, PIE CHART, BAR CHART, or GRAPH:
  Start with `> **[Diagram Explanation]:**` followed by a brief title/summary and clear bullet points (`> - ...`) explaining every box, step, arrow/loop, slice, icon, and legend item visible in the image.
- If it is a PHOTO, OBJECT, or simple ILLUSTRATION (not a chart or diagram):
  Output a concise 1-2 sentence description starting with `> **[Image]:**`.

Output ONLY the blockquote lines. Do not use code fences or add extra commentary.
"""

GAP_PATCH_PROMPT = """Format the following excerpt from a PDF page into clean GitHub-Flavored Markdown.
- Preserve bullet points, numbered items, inline code, and exact wording verbatim.
- Do NOT add any headings, titles, or commentary.
- Output ONLY the formatted Markdown text.
"""


class DegenerationError(RuntimeError):
    """Raised when the model enters a token/pipe/divider repetition loop."""


@dataclass
class VisualCrop:
    image: Image.Image
    bbox: Tuple[float, float, float, float]
    caption_hint: str = ""


@dataclass
class PageAsset:
    image: Image.Image
    ordered_blocks: list[str] = field(default_factory=list)
    full_reference_text: str = ""
    visual_crops: list[VisualCrop] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Ollama API Helpers & Vision Health Check
# ---------------------------------------------------------------------------

def get_ollama_models(base_url: str) -> list[str]:
    """Fetch installed models from local Ollama and prioritize Gemma 4 / VL models."""
    try:
        resp = requests.get(f"{base_url.rstrip('/')}/api/tags", timeout=5)
        resp.raise_for_status()
        models = [m["name"] for m in resp.json().get("models", [])]

        def sort_key(name: str) -> Tuple[int, str]:
            low = name.lower()
            if "gemma4:12b" in low or "gemma4:26b" in low or "gemma4:31b" in low:
                return (0, name)
            if "gemma4" in low:
                return (1, name)
            if "vl" in low or "vision" in low:
                return (2, name)
            return (3, name)

        return sorted(models, key=sort_key)
    except Exception:
        return []


def get_model_capabilities(base_url: str, model: str) -> set[str]:
    """Query Ollama /api/show for model capabilities (e.g. 'vision', 'thinking')."""
    try:
        resp = requests.post(
            f"{base_url.rstrip('/')}/api/show",
            json={"name": model},
            timeout=5,
        )
        resp.raise_for_status()
        caps = resp.json().get("capabilities", [])
        return {str(c).lower() for c in caps}
    except Exception:
        return set()


def pil_to_base64_png(img: Image.Image, max_side: int = 1600) -> str:
    """Resize preserving aspect ratio and encode as lossless PNG base64."""
    if img.mode != "RGB":
        img = img.convert("RGB")
    w, h = img.size
    if max(w, h) > max_side:
        scale = max_side / max(w, h)
        img = img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)

    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def run_vision_health_check(
    base_url: str,
    model: str,
    supports_thinking: bool,
) -> Tuple[bool, str]:
    """
    Send a synthetic 512x512 test image (red circle + 'OK 742') to verify
    the model's vision projector is actually reading pixels and not hallucinating grids.
    """
    img = Image.new("RGB", (512, 512), "white")
    draw = ImageDraw.Draw(img)
    draw.ellipse((106, 80, 406, 380), fill=(220, 30, 30), outline="black", width=6)
    try:
        font = ImageFont.load_default(size=54)
    except TypeError:
        font = ImageFont.load_default()
    draw.text((155, 200), "OK 742", fill="white", font=font)

    b64 = pil_to_base64_png(img, max_side=512)
    payload: dict = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": "State the shape, its main color, and the exact text inside it in one short sentence.",
                "images": [b64],
            }
        ],
        "stream": False,
        "options": {"temperature": 0.2, "num_predict": 120},
    }
    if supports_thinking:
        payload["think"] = False

    try:
        resp = requests.post(f"{base_url.rstrip('/')}/api/chat", json=payload, timeout=90)
        resp.raise_for_status()
        reply = clean_model_output(resp.json().get("message", {}).get("content", ""))
        low = reply.lower()
        saw_shape_or_color = any(k in low for k in ("red", "circle", "round", "oval"))
        saw_text = ("742" in low) or ("ok" in low)
        grid_bug = any(k in low for k in ("grid", "spreadsheet", "matrix", "empty cells", "placeholder"))

        if grid_bug and not saw_shape_or_color:
            return False, f"Vision projector bug detected! Model replied: {reply}"
        if saw_shape_or_color or saw_text:
            return True, f"Vision OK — model replied: {reply}"
        return False, f"Unexpected vision reply: {reply}"
    except Exception as exc:
        return False, f"Health check failed: {exc}"


# ---------------------------------------------------------------------------
# PDF Layout Analysis: Unwrapping, Table Detection & Visual Cropping
# ---------------------------------------------------------------------------

def _rect_overlap_ratio(a: pymupdf.Rect, b: pymupdf.Rect) -> float:
    inter = a & b
    if inter.is_empty or a.get_area() <= 0:
        return 0.0
    return inter.get_area() / a.get_area()


def _merge_nearby_rects(rects: list[pymupdf.Rect], gap: float = 34.0) -> list[pymupdf.Rect]:
    if not rects:
        return []
    merged = [pymupdf.Rect(r) for r in rects]
    changed = True
    while changed:
        changed = False
        result: list[pymupdf.Rect] = []
        while merged:
            curr = merged.pop(0)
            expanded = pymupdf.Rect(curr.x0 - gap, curr.y0 - gap, curr.x1 + gap, curr.y1 + gap)
            i = 0
            while i < len(merged):
                if expanded.intersects(merged[i]):
                    curr |= merged.pop(i)
                    expanded = pymupdf.Rect(curr.x0 - gap, curr.y0 - gap, curr.x1 + gap, curr.y1 + gap)
                    changed = True
                else:
                    i += 1
            result.append(curr)
        merged = result
    return merged


def _dehyphenate_join(left: str, right: str) -> str:
    """Rejoin a line-break hyphenated word, preserving genuine compound prefixes."""
    word_match = re.search(r"([A-Za-z]+)-$", left)
    if not word_match:
        return left + " " + right
    prefix = word_match.group(1)
    if right and right[0].isupper():
        return left + right  # e.g., Tree-Sitter
    if prefix.lower() in HYPHEN_KEEP_PREFIXES:
        return left + right  # e.g., file-watching, multi-phase
    return left[:-1] + right  # e.g., maxi-mizing -> maximizing


def _unwrap_pdf_block(text: str) -> str:
    """Unwrap hard column line breaks inside a PDF text block while preserving list items."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) <= 1:
        return lines[0] if lines else ""

    out: list[str] = [lines[0]]
    for ln in lines[1:]:
        is_list_start = bool(re.match(r"^(?:[•▪◦\-*]\s+|\d+[.)]\s+|\[\d+\]\s+)", ln))
        prev = out[-1]

        if is_list_start:
            out.append(ln)
        elif prev.endswith("-") and ln and ln[0].isalpha():
            out[-1] = _dehyphenate_join(prev, ln)
        else:
            out[-1] = prev + " " + ln

    return "\n".join(out)


def _rows_to_clean_markdown_table(rows: list[list[Optional[str]]]) -> Optional[str]:
    """
    Convert a PyMuPDF table grid to Markdown ONLY if it is a genuinely gridded table.
    Rejects borderless booktabs tables where PyMuPDF squashes multiple rows into single cells.
    """
    raw_non_empty_rows = [r for r in rows if any(str(c or "").strip() for c in r)]
    if len(raw_non_empty_rows) < 2:
        return None

    col_count = max(len(r) for r in raw_non_empty_rows)
    if col_count < 2:
        return None

    # Booktabs multi-row squash guard: count internal line breaks inside body cells
    body_rows = raw_non_empty_rows[1:]
    non_empty_body_cells = 0
    multiline_body_cells = 0
    max_lines_in_cell = 1

    for row in body_rows:
        for cell in row:
            s = str(cell or "").strip()
            if not s:
                continue
            non_empty_body_cells += 1
            n_lines = len([x for x in s.splitlines() if x.strip()])
            max_lines_in_cell = max(max_lines_in_cell, n_lines)
            if n_lines >= 2:
                multiline_body_cells += 1

    # If cells have >= 3 stacked lines or >35% of body cells are multi-line,
    # PyMuPDF likely merged multiple borderless rows -> let the VLM read the table visually instead.
    if max_lines_in_cell >= 3:
        return None
    if non_empty_body_cells > 0 and (multiline_body_cells / non_empty_body_cells) > 0.35:
        return None

    cleaned_rows: list[list[str]] = []
    for row in raw_non_empty_rows:
        cells = [re.sub(r"\s+", " ", str(c or "")).strip().replace("|", "\\|") for c in row]
        cleaned_rows.append(cells + [""] * (col_count - len(cells)))

    header = cleaned_rows[0]
    if sum(1 for h in header if h) < max(2, col_count // 2):
        return None

    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] * col_count) + " |",
    ]
    for row in cleaned_rows[1:]:
        lines.append("| " + " | ".join(row[:col_count]) + " |")
    return "\n".join(lines)


def _detect_real_tables(
    page: pymupdf.Page,
    large_raster_rects: list[pymupdf.Rect],
) -> list[Tuple[pymupdf.Rect, Optional[str]]]:
    """Detect gridded data tables while rejecting page-wide HTML wrappers and chart boxes."""
    page_area = max(page.rect.get_area(), 1.0)
    tables: list[Tuple[pymupdf.Rect, Optional[str]]] = []
    try:
        finder = page.find_tables()
        for tab in finder.tables:
            bbox = pymupdf.Rect(tab.bbox) & page.rect
            if bbox.is_empty or bbox.width < 45 or bbox.height < 22:
                continue
            if (bbox.get_area() / page_area) > 0.55:
                continue
            if any(_rect_overlap_ratio(r, bbox) > 0.50 for r in large_raster_rects):
                continue
            md_grid = _rows_to_clean_markdown_table(tab.extract() or [])
            tables.append((bbox, md_grid))
    except Exception:
        pass
    return tables


def _extract_visual_crops(
    page: pymupdf.Page,
    crop_dpi: int = 240,
    max_crops: int = 3,
) -> Tuple[list[VisualCrop], list[Tuple[pymupdf.Rect, Optional[str]]]]:
    """
    Detect raster charts/images and 2D vector diagrams while ignoring thin booktabs rules
    and gridded data tables.
    """
    page_rect = page.rect
    page_area = max(page_rect.get_area(), 1.0)

    # 1. Raster images (pie charts, photos, embedded figures)
    raster_candidates: list[pymupdf.Rect] = []
    try:
        for info in page.get_image_info(hashes=False, xrefs=False):
            bbox = pymupdf.Rect(info["bbox"]) & page_rect
            if bbox.is_empty:
                continue
            area_ratio = bbox.get_area() / page_area
            if area_ratio > 0.82 or bbox.width < 75 or bbox.height < 75:
                continue
            raster_candidates.append(bbox)
    except Exception:
        pass

    # 2. Detect real tables
    detected_tables = _detect_real_tables(page, raster_candidates)
    table_rects = [t[0] for t in detected_tables]

    # 3. 2D vector drawing primitives only (ignores thin horizontal booktabs table rules)
    vector_primitives: list[pymupdf.Rect] = []
    try:
        for d in page.get_drawings():
            r = d.get("rect")
            if r is None:
                continue
            bbox = pymupdf.Rect(r) & page_rect
            if bbox.is_empty or (bbox.get_area() / page_area) > 0.80:
                continue

            items = d.get("items", [])
            has_curve = any(it[0] == "c" for it in items)
            has_fill = d.get("fill") is not None
            is_2d_box = bbox.width >= 4.0 and bbox.height >= 4.0
            if not (is_2d_box or (has_curve and (bbox.width >= 4.0 or bbox.height >= 4.0))):
                continue
            if not has_curve and not has_fill and min(bbox.width, bbox.height) < 3.5:
                continue
            if any(_rect_overlap_ratio(bbox, tr) > 0.60 for tr in table_rects):
                continue
            vector_primitives.append(bbox)
    except Exception:
        pass

    vector_clusters = _merge_nearby_rects(vector_primitives, gap=38.0)
    valid_vector_boxes: list[pymupdf.Rect] = []
    for box in vector_clusters:
        area_ratio = box.get_area() / page_area
        if area_ratio > 0.82 or box.width < 80 or box.height < 70:
            continue
        aspect = max(box.width / max(box.height, 1.0), box.height / max(box.width, 1.0))
        if aspect > 7.5:
            continue
        prim_count = sum(1 for p in vector_primitives if box.intersects(p))
        if prim_count < 3:
            continue
        if any(_rect_overlap_ratio(box, tr) > 0.45 for tr in table_rects):
            continue
        valid_vector_boxes.append(box)

    combined = _merge_nearby_rects(raster_candidates + valid_vector_boxes, gap=32.0)
    combined.sort(key=lambda r: (r.y0, r.x0))

    crops: list[VisualCrop] = []
    for rect in combined[:max_crops]:
        if (rect.get_area() / page_area) > 0.85:
            continue

        padded = pymupdf.Rect(
            max(page_rect.x0, rect.x0 - 18),
            max(page_rect.y0, rect.y0 - 30),
            min(page_rect.x1, rect.x1 + 65),
            min(page_rect.y1, rect.y1 + 28),
        )
        caption_zone = pymupdf.Rect(
            max(page_rect.x0, rect.x0 - 20),
            max(page_rect.y0, rect.y0 - 36),
            min(page_rect.x1, rect.x1 + 65),
            min(page_rect.y1, rect.y1 + 60),
        )
        nearby_text = page.get_text("text", clip=caption_zone).strip()
        caption_match = re.search(
            r"(?:Figure|Fig\.?|Chart|Diagram)\s*\d+[^\n]{0,160}",
            nearby_text,
            flags=re.IGNORECASE,
        )
        caption_hint = caption_match.group(0).strip() if caption_match else ""

        pix = page.get_pixmap(dpi=crop_dpi, clip=padded, alpha=False)
        crop_img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        crops.append(
            VisualCrop(
                image=crop_img,
                bbox=(rect.x0, rect.y0, rect.x1, rect.y1),
                caption_hint=caption_hint,
            )
        )

    return crops, detected_tables


def _sort_blocks_reading_order(
    raw_blocks: list[Tuple[float, float, float, float, str]],
    page_width: float,
) -> list[str]:
    """Sort blocks in visual reading order (single-column or two-column with spanning titles)."""
    if not raw_blocks:
        return []

    mid_x = page_width * 0.5
    left_blocks = [b for b in raw_blocks if b[2] <= mid_x + 18]
    right_blocks = [b for b in raw_blocks if b[0] >= mid_x - 18]
    is_two_column = len(left_blocks) >= 2 and len(right_blocks) >= 2

    if not is_two_column:
        ordered = sorted(raw_blocks, key=lambda b: (round(b[1] / 6.0), b[0]))
        return [b[4] for b in ordered]

    wide_spans = sorted(
        [b for b in raw_blocks if (b[2] - b[0]) > page_width * 0.62 and b[0] < mid_x - 18 and b[2] > mid_x + 18],
        key=lambda b: b[1],
    )
    non_spans = [b for b in raw_blocks if b not in wide_spans]

    result: list[str] = []
    prev_y = -1e9
    for span in wide_spans:
        band = [b for b in non_spans if prev_y <= b[1] < span[1]]
        b_left = sorted([b for b in band if (b[0] + b[2]) / 2.0 < mid_x], key=lambda b: (b[1], b[0]))
        b_right = sorted([b for b in band if (b[0] + b[2]) / 2.0 >= mid_x], key=lambda b: (b[1], b[0]))
        result.extend(b[4] for b in b_left)
        result.extend(b[4] for b in b_right)
        result.append(span[4])
        prev_y = span[1]

    tail_band = [b for b in non_spans if b[1] >= prev_y]
    t_left = sorted([b for b in tail_band if (b[0] + b[2]) / 2.0 < mid_x], key=lambda b: (b[1], b[0]))
    t_right = sorted([b for b in tail_band if (b[0] + b[2]) / 2.0 >= mid_x], key=lambda b: (b[1], b[0]))
    result.extend(b[4] for b in t_left)
    result.extend(b[4] for b in t_right)
    return result


def _extract_full_ordered_text(
    page: pymupdf.Page,
    detected_tables: list[Tuple[pymupdf.Rect, Optional[str]]],
) -> Tuple[list[str], str]:
    """
    Build a visually sorted, unwrapped text layer:
    - Cleanly gridded tables use their exact extracted Markdown grid.
    - Borderless booktabs tables keep raw text blocks intact so rows are not squashed.
    """
    page_h = page.rect.height
    raw_items: list[Tuple[float, float, float, float, str]] = []
    valid_md_tables = [(rect, md) for rect, md in detected_tables if md]
    all_table_rects = [rect for rect, _ in detected_tables]

    for blk in page.get_text("blocks"):
        x0, y0, x1, y1, text, _bno, btype = blk
        if btype != 0:
            continue
        cleaned = text.strip()
        if not cleaned:
            continue
        if re.fullmatch(r"\d{1,4}", cleaned) and (y0 > page_h * 0.88 or y1 < page_h * 0.08):
            continue

        rect = pymupdf.Rect(x0, y0, x1, y1)
        if any(_rect_overlap_ratio(rect, tr) > 0.60 for tr, _ in valid_md_tables):
            continue

        # Keep line breaks intact inside ungridded tables; unwrap prose paragraphs cleanly
        in_ungridded_table = any(_rect_overlap_ratio(rect, tr) > 0.50 for tr in all_table_rects)
        formatted_blk = cleaned if in_ungridded_table else _unwrap_pdf_block(cleaned)
        if formatted_blk:
            raw_items.append((x0, y0, x1, y1, formatted_blk))

    for tr, md_grid in valid_md_tables:
        raw_items.append((tr.x0, tr.y0, tr.x1, tr.y1, md_grid))

    ordered = _sort_blocks_reading_order(raw_items, page.rect.width)
    return ordered, "\n\n".join(ordered)


def pdf_bytes_to_pages(
    pdf_bytes: bytes,
    dpi: int = 200,
    detect_visuals: bool = True,
) -> list[PageAsset]:
    pages: list[PageAsset] = []
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
        for page in doc:
            pix = page.get_pixmap(dpi=dpi, alpha=False)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            if detect_visuals:
                visual_crops, detected_tables = _extract_visual_crops(page)
            else:
                visual_crops, detected_tables = [], _detect_real_tables(page, [])

            ordered_blocks, full_ref = _extract_full_ordered_text(page, detected_tables)
            pages.append(
                PageAsset(
                    image=img,
                    ordered_blocks=ordered_blocks,
                    full_reference_text=full_ref,
                    visual_crops=visual_crops,
                )
            )
    return pages


def load_pages_for_item(name: str, raw_bytes: bytes, dpi: int, detect_visuals: bool) -> list[PageAsset]:
    if Path(name).suffix.lower() in SUPPORTED_PDFS:
        return pdf_bytes_to_pages(raw_bytes, dpi=dpi, detect_visuals=detect_visuals)
    return [PageAsset(image=Image.open(io.BytesIO(raw_bytes)))]


def collect_folder_files(folder_path: Path, recursive: bool) -> list[Path]:
    iterator = folder_path.rglob("*") if recursive else folder_path.glob("*")
    files = [
        p for p in iterator
        if p.is_file() and p.suffix.lower() in (SUPPORTED_PDFS | SUPPORTED_IMAGES)
    ]
    return sorted(files, key=lambda p: str(p).lower())


def clean_model_output(text: str) -> str:
    """Strip code fences, Gemma 4 thought tags, echoed XML tags, or leaked prompt headers."""
    cleaned = text.strip()
    cleaned = re.sub(r"<\|channel>thought.*?<channel\|>", "", cleaned, flags=re.DOTALL)
    cleaned = re.sub(r"^```(?:markdown|md)?\s*\n", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\n```\s*$", "", cleaned)
    cleaned = re.sub(r"</?page_text>\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(
        r"^(?:Prose spelling reference|Reference text)[^\n]*:\s*\n?",
        "",
        cleaned,
        flags=re.IGNORECASE | re.MULTILINE,
    )
    return cleaned.strip()


# ---------------------------------------------------------------------------
# Quality Guards: Loop Detection & Pre-Heading Gap Recovery
# ---------------------------------------------------------------------------

EMPTY_PIPE_LOOP_RE = re.compile(r"(?:\|\s*){14,}")
RUNAWAY_SEP_COL_RE = re.compile(r"(?:\|\s*:?-{2,}:?\s*){25,}")
REPEATED_HR_RE = re.compile(r"(?:^|\n)(?:\s*[-*_]{3,}\s*\n){4,}")
NGRAM_LOOP_RE = re.compile(r"([^\s\-=_].{1,50}?)\1{12,}", flags=re.DOTALL)


def detect_degeneration(text: str, final_check: bool = False) -> Optional[str]:
    tail = text[-1200:]
    if EMPTY_PIPE_LOOP_RE.search(tail):
        return "runaway empty table pipes (| | | ...)"
    if RUNAWAY_SEP_COL_RE.search(tail):
        return "runaway table separator columns (|---|---|...)"
    if REPEATED_HR_RE.search(tail):
        return "repeated horizontal rule loop (---)"

    border_collapsed = re.sub(r"[-=_]{4,}", "---", tail)
    if NGRAM_LOOP_RE.search(border_collapsed):
        return "token repetition loop"

    if final_check:
        stripped = text.strip()
        if not stripped:
            return "empty model response"
        alnum_chars = sum(1 for ch in stripped if ch.isalnum())
        if len(stripped) > 80 and alnum_chars < 10:
            return "output contains only punctuation/pipes with almost no text"

    return None


def _tokenize_words(text: str, min_len: int = 4) -> list[str]:
    joined = re.sub(r"-\s*\n\s*", "", text)
    return re.findall(rf"[a-zA-Z]{{{min_len},}}", joined.lower())


def find_pre_heading_gaps(ordered_blocks: list[str], output_md: str) -> Tuple[Optional[str], Optional[int]]:
    """
    Scan all source blocks before the first Markdown heading in `output_md` to recover
    dropped continuation sentences or bullet lists (e.g. contributions list at top of Page 2).
    """
    if len(ordered_blocks) < 2 or not output_md.strip():
        return None, None

    out_lines = output_md.splitlines()
    first_heading_line_idx: Optional[int] = None
    first_heading_tokens: list[str] = []

    for i, ln in enumerate(out_lines):
        m = re.match(r"^\s*#{1,6}\s+(.+)$", ln)
        if m:
            toks = _tokenize_words(m.group(1), min_len=3)
            if len(toks) >= 2:
                first_heading_line_idx = i
                first_heading_tokens = toks
                break

    if not first_heading_tokens:
        return None, None

    stop_block_idx: Optional[int] = None
    for idx, blk in enumerate(ordered_blocks[:12]):
        blk_vocab = set(_tokenize_words(blk, min_len=3))
        if not blk_vocab:
            continue
        overlap = sum(1 for t in first_heading_tokens if t in blk_vocab) / len(first_heading_tokens)
        if overlap >= 0.70:
            stop_block_idx = idx
            break

    if stop_block_idx is None or stop_block_idx == 0:
        return None, None

    out_vocab = set(_tokenize_words(output_md, min_len=4))
    missed_blocks: list[str] = []
    block0_missed = False

    for idx, blk in enumerate(ordered_blocks[:stop_block_idx]):
        if blk.lstrip().startswith("|"):
            continue
        if re.match(r"^arXiv:\d+", blk.strip(), flags=re.IGNORECASE):
            continue
        blk_words = _tokenize_words(blk, min_len=4)
        if len(blk_words) < 6:
            continue
        recall = sum(1 for w in blk_words if w in out_vocab) / len(blk_words)
        if recall < 0.45:
            missed_blocks.append(blk)
            if idx == 0:
                block0_missed = True

    if not missed_blocks:
        return None, None

    missed_text = "\n\n".join(missed_blocks).strip()
    if len(_tokenize_words(missed_text, min_len=3)) < 10:
        return None, None

    insert_at = 0 if block0_missed else first_heading_line_idx
    return missed_text, insert_at


def apply_gap_patch(output_md: str, patched_text: str, insert_line_idx: Optional[int]) -> str:
    if not patched_text.strip():
        return output_md
    if insert_line_idx is None or insert_line_idx <= 0:
        return patched_text.strip() + "\n\n" + output_md.lstrip()
    lines = output_md.splitlines()
    before = "\n".join(lines[:insert_line_idx]).rstrip()
    after = "\n".join(lines[insert_line_idx:]).lstrip()
    parts = [p for p in (before, patched_text.strip(), after) if p]
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Ollama Inference Calls
# ---------------------------------------------------------------------------

def stream_ollama_vision(
    base_url: str,
    model: str,
    img_b64: str,
    page_num: int,
    total_pages: int,
    reference_text: str,
    num_ctx: int,
    num_predict: int,
    temperature: float,
    repeat_penalty: float,
    disable_thinking: bool,
    supports_thinking: bool,
    seed: Optional[int] = None,
) -> Iterator[str]:
    """Stream Markdown extraction from Ollama /api/chat with live loop abort."""
    parts = [f"Convert page {page_num} of {total_pages} into clean GitHub-Flavored Markdown."]

    if reference_text and len(reference_text) >= 40:
        parts.append(f"<page_text>\n{reference_text[:13000]}\n</page_text>")

    options: dict = {
        "temperature": temperature,
        "top_p": 0.95,
        "top_k": 64,
        "repeat_penalty": repeat_penalty,
        "num_ctx": num_ctx,
        "num_predict": num_predict,
    }
    if seed is not None:
        options["seed"] = seed

    payload: dict = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "\n\n".join(parts), "images": [img_b64]},
        ],
        "stream": True,
        "options": options,
    }
    if supports_thinking:
        payload["think"] = not disable_thinking

    accumulated = ""
    with requests.post(
        f"{base_url.rstrip('/')}/api/chat",
        json=payload,
        stream=True,
        timeout=300,
    ) as resp:
        resp.raise_for_status()
        for raw_line in resp.iter_lines(decode_unicode=True):
            if not raw_line:
                continue
            chunk = json.loads(raw_line)
            content = chunk.get("message", {}).get("content", "")
            if content:
                accumulated += content
                reason = detect_degeneration(accumulated, final_check=False)
                if reason:
                    raise DegenerationError(reason)
                yield content


def format_missing_gap_patch(
    base_url: str,
    model: str,
    missing_text: str,
    disable_thinking: bool,
    supports_thinking: bool,
) -> str:
    payload: dict = {
        "model": model,
        "messages": [
            {"role": "system", "content": GAP_PATCH_PROMPT},
            {"role": "user", "content": missing_text[:4000]},
        ],
        "stream": False,
        "options": {
            "temperature": 0.2,
            "repeat_penalty": 1.1,
            "num_ctx": 4096,
            "num_predict": 1024,
        },
    }
    if supports_thinking:
        payload["think"] = not disable_thinking

    try:
        resp = requests.post(f"{base_url.rstrip('/')}/api/chat", json=payload, timeout=120)
        resp.raise_for_status()
        formatted = clean_model_output(resp.json().get("message", {}).get("content", ""))
        formatted = re.sub(r"^\s*#{1,6}\s+[^\n]+\n+", "", formatted)
        if formatted and detect_degeneration(formatted, final_check=True) is None:
            return formatted
    except Exception:
        pass

    return missing_text.strip()


def explain_visual_crop(
    base_url: str,
    model: str,
    crop: VisualCrop,
    num_ctx: int,
    disable_thinking: bool,
    supports_thinking: bool,
) -> Optional[str]:
    """Run a dedicated 240 DPI vision-only pass on a cropped chart/diagram/image."""
    img_b64 = pil_to_base64_png(crop.image, max_side=1280)
    user_msg = "Explain this cropped diagram, chart, or image in Markdown blockquote format."
    if crop.caption_hint:
        user_msg += f"\nCaption context: {crop.caption_hint}"

    payload: dict = {
        "model": model,
        "messages": [
            {"role": "system", "content": VISUAL_EXPLAINER_PROMPT},
            {"role": "user", "content": user_msg, "images": [img_b64]},
        ],
        "stream": False,
        "options": {
            "temperature": 0.45,
            "top_p": 0.95,
            "top_k": 64,
            "repeat_penalty": 1.15,
            "num_ctx": min(num_ctx, 8192),
            "num_predict": 1024,
        },
    }
    if supports_thinking:
        payload["think"] = not disable_thinking

    try:
        resp = requests.post(f"{base_url.rstrip('/')}/api/chat", json=payload, timeout=180)
        resp.raise_for_status()
        raw = clean_model_output(resp.json().get("message", {}).get("content", ""))
        bare = re.sub(r"^[>\s*_`]+", "", raw).strip()
        if not bare or bare.upper().startswith("NONE") or len(bare) < 15:
            return None
        if detect_degeneration(raw, final_check=True) is not None:
            return None

        lines = [ln if ln.lstrip().startswith(">") else f"> {ln}" for ln in raw.splitlines() if ln.strip()]
        if not re.search(r"\*\*\[(?:Diagram Explanation|Image)\]:\*\*", lines[0]):
            lines.insert(0, "> **[Diagram Explanation]:**")
        return "\n".join(lines)
    except Exception:
        return None


def inject_visual_block(page_md: str, visual_md: str, caption_hint: str) -> str:
    """Insert a diagram/image explanation right after its figure reference if present."""
    fig_match = re.search(r"(?:Figure|Fig\.?)\s*\d+", caption_hint, flags=re.IGNORECASE)
    if fig_match:
        fig_token = re.escape(fig_match.group(0))
        paragraphs = page_md.split("\n\n")
        for i, para in enumerate(paragraphs):
            if re.search(fig_token, para, flags=re.IGNORECASE):
                paragraphs.insert(i + 1, visual_md)
                return "\n\n".join(paragraphs)

    return page_md.rstrip() + "\n\n" + visual_md


# ---------------------------------------------------------------------------
# Per-Page Checkpointing Helpers
# ---------------------------------------------------------------------------

def compute_doc_hash(
    raw_chunks: list[bytes],
    model_name: str,
    use_hybrid_text: bool,
    enable_visual_pass: bool,
) -> str:
    hasher = hashlib.sha256()
    hasher.update(
        f"{CACHE_SCHEMA_VERSION}|{model_name}|hybrid={use_hybrid_text}|vis={enable_visual_pass}".encode("utf-8")
    )
    for chunk in raw_chunks:
        hasher.update(chunk)
    return hasher.hexdigest()[:16]


def get_page_cache_path(cache_root: Path, doc_hash: str, page_idx: int) -> Path:
    return cache_root / doc_hash / f"page_{page_idx:04d}.md"


def save_cache_metadata(cache_root: Path, doc_hash: str, doc_stem: str, model_name: str, total_pages: int) -> None:
    doc_cache_dir = cache_root / doc_hash
    doc_cache_dir.mkdir(parents=True, exist_ok=True)
    meta_file = doc_cache_dir / "meta.json"
    meta_file.write_text(
        json.dumps(
            {
                "schema": CACHE_SCHEMA_VERSION,
                "doc_name": doc_stem,
                "model": model_name,
                "total_pages": total_pages,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# Post-Processing: Split-Table Merging, De-hyphenation & Heading Normalization
# ---------------------------------------------------------------------------

TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)+\|?\s*$")
SINGLE_COL_SEP_RE = re.compile(r"^\s*\|\s*:?-{2,}:?\s*\|\s*$")
HEADING_RE = re.compile(r"^(\s{0,3})(#{1,6})\s+(.*)$")
FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
FAKE_PAGE_HEADING_RE = re.compile(r"^\s*#{1,6}\s+Page\s+\d+\s*$", flags=re.IGNORECASE)
CAPTION_HEADING_RE = re.compile(r"^(?:Table|Figure|Fig\.?)\s+\d+\b", flags=re.IGNORECASE)
NUM_PREFIX_RE = re.compile(r"^(\d+(?:\.\d+)*)\.?\s+([A-Z].*)$")
BOLD_NUM_HEADING_RE = re.compile(r"^\*\*(\d+(?:\.\d+)*\.?\s+[A-Z][^*\n]{1,85})\*\*\s*$")
PLAIN_NUM_HEADING_RE = re.compile(r"^(\d+(?:\.\d+)*)\s+([A-Z][^\n]{1,75})$")
STANDARD_SECTION_NAMES = {
    "abstract",
    "introduction",
    "background",
    "related work",
    "methodology",
    "methods",
    "system design",
    "architecture",
    "implementation",
    "evaluation",
    "experiments",
    "results",
    "discussion",
    "limitations",
    "future work",
    "conclusion",
    "conclusions",
    "acknowledgments",
    "acknowledgements",
    "data availability statement",
    "references",
    "appendix",
}


def _is_separator_row(line: str) -> bool:
    return bool(TABLE_SEP_RE.match(line) or SINGLE_COL_SEP_RE.match(line))


def _is_table_row(line: str) -> bool:
    stripped = line.strip()
    if "|" not in stripped:
        return False
    return stripped.startswith("|") or stripped.endswith("|") or stripped.count("|") >= 2


def _split_cells(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [c.strip() for c in re.split(r"(?<!\\)\|", stripped)]


def _normalize_cell(cell: str) -> str:
    cleaned = re.sub(r"[*_`~]", "", cell).strip().lower()
    return re.sub(r"\s+", " ", cleaned)


def _get_trailing_table_state(page_md: str) -> Tuple[int, Optional[list[str]]]:
    lines = page_md.splitlines()
    while lines and not lines[-1].strip():
        lines.pop()
    if not lines or not _is_table_row(lines[-1]):
        return 0, None

    block: list[str] = []
    for ln in reversed(lines):
        if _is_table_row(ln):
            block.append(ln)
        else:
            break
    block.reverse()

    if len(block) >= 2 and _is_separator_row(block[1]):
        header_cells = [_normalize_cell(c) for c in _split_cells(block[0])]
        return len(header_cells), header_cells

    col_count = len(_split_cells(block[-1]))
    return (col_count, None) if col_count > 0 else (0, None)


def _try_merge_leading_table(
    next_page_md: str,
    prev_col_count: int,
    prev_header: Optional[list[str]],
) -> Tuple[bool, str]:
    lines = next_page_md.splitlines()
    start = 0
    while start < len(lines) and not lines[start].strip():
        start += 1

    if start >= len(lines) or not _is_table_row(lines[start]):
        return False, next_page_md

    first_cells = _split_cells(lines[start])
    if len(first_cells) != prev_col_count:
        return False, next_page_md

    has_separator = (start + 1 < len(lines)) and _is_separator_row(lines[start + 1])
    if has_separator:
        next_header = [_normalize_cell(c) for c in first_cells]
        if prev_header is not None and next_header == prev_header:
            remaining = "\n".join(lines[start + 2 :]).lstrip("\n")
            return True, remaining
        return False, next_page_md

    remaining = "\n".join(lines[start:])
    return True, remaining


def stitch_pages(
    pages_md: list[str],
    merge_tables: bool = True,
    add_page_dividers: bool = False,
) -> str:
    if not pages_md:
        return ""

    stitched_chunks: list[str] = []
    active_col_count = 0
    active_header: Optional[list[str]] = None

    for idx, raw_page in enumerate(pages_md, start=1):
        page_text = raw_page.strip()
        if not page_text:
            continue

        if merge_tables and stitched_chunks and active_col_count > 0:
            merged, adjusted_text = _try_merge_leading_table(page_text, active_col_count, active_header)
            if merged:
                if adjusted_text:
                    stitched_chunks[-1] = stitched_chunks[-1].rstrip() + "\n" + adjusted_text
                new_cols, new_hdr = _get_trailing_table_state(stitched_chunks[-1])
                active_col_count = new_cols
                if new_hdr is not None:
                    active_header = new_hdr
                continue

        if add_page_dividers:
            stitched_chunks.append(f"<!-- Page {idx} -->\n\n{page_text}")
        else:
            stitched_chunks.append(page_text)

        cols, hdr = _get_trailing_table_state(page_text)
        active_col_count = cols
        active_header = hdr

    separator = "\n\n---\n\n" if add_page_dividers else "\n\n"
    return separator.join(stitched_chunks)


def _promote_unmarked_headings(lines: list[str]) -> list[str]:
    """Promote standalone bold/plain numbered headings and standard document section titles."""
    promoted: list[str] = []
    in_fence = False
    fence_char = ""
    fence_len = 0

    for i, line in enumerate(lines):
        f_match = FENCE_RE.match(line)
        if f_match:
            marker = f_match.group(1)
            if not in_fence:
                in_fence = True
                fence_char, fence_len = marker[0], len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_len:
                in_fence = False
            promoted.append(line)
            continue

        if in_fence:
            promoted.append(line)
            continue

        stripped = line.strip()
        prev_blank = (i == 0) or (not lines[i - 1].strip())

        # 1. Standalone bold numbered headings: **4.4 Community Adoption** or **5 Discussion**
        b_match = BOLD_NUM_HEADING_RE.match(stripped)
        if b_match and not CAPTION_HEADING_RE.match(b_match.group(1)):
            inner = b_match.group(1).strip()
            num_m = NUM_PREFIX_RE.match(inner)
            if num_m:
                depth = len(num_m.group(1).split("."))
                lvl = min(6, 1 + depth)
                promoted.append(f"{'#' * lvl} {inner}")
                continue

        # 2. Standalone plain numbered headings: "4 Evaluation", "4.1 Head-to-Head Benchmark"
        # (Excludes numbered lists like "1. Item:" and sentences ending in periods)
        p_match = PLAIN_NUM_HEADING_RE.match(stripped)
        if (
            prev_blank
            and p_match
            and not _is_table_row(stripped)
            and not CAPTION_HEADING_RE.match(stripped)
            and not stripped.endswith((".", ",", ";", ":"))
            and ": " not in stripped
            and len(stripped.split()) <= 10
        ):
            depth = len(p_match.group(1).split("."))
            lvl = min(6, 1 + depth)
            promoted.append(f"{'#' * lvl} {stripped}")
            continue

        # 3. Standalone standard section titles (e.g., Abstract, References, Evaluation)
        plain_sec = re.sub(r"^\*\*|\*\*$", "", stripped).strip()
        if prev_blank and plain_sec.lower() in STANDARD_SECTION_NAMES and not stripped.startswith("#"):
            promoted.append(f"## {plain_sec}")
            continue

        promoted.append(line)

    return promoted


def normalize_headings(markdown_text: str) -> str:
    """Clean and normalize Markdown heading hierarchy across pages."""
    lines = _promote_unmarked_headings(markdown_text.splitlines())
    out_lines: list[str] = []
    heading_stack: list[Tuple[int, int]] = []
    seen_title_h1 = False
    seen_abstract = False
    in_fence = False
    fence_char = ""
    fence_len = 0

    for line in lines:
        fence_match = FENCE_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if not in_fence:
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_len:
                in_fence = False
            out_lines.append(line)
            continue

        if in_fence:
            out_lines.append(line)
            continue

        if FAKE_PAGE_HEADING_RE.match(line):
            continue

        if re.fullmatch(r"\s*>?\s*NONE\s*", line, flags=re.IGNORECASE):
            continue

        h_match = HEADING_RE.match(line)
        if not h_match:
            out_lines.append(line)
            continue

        indent, hashes, title_text = h_match.groups()
        title_clean = title_text.strip()

        if title_clean.lower() == "abstract":
            if seen_abstract:
                continue
            seen_abstract = True

        if CAPTION_HEADING_RE.match(title_clean):
            out_lines.append(f"**{title_clean}**")
            continue

        orig_level = len(hashes)

        num_match = NUM_PREFIX_RE.match(title_clean)
        if num_match and seen_title_h1:
            depth = len(num_match.group(1).split("."))
            desired_level = min(6, 1 + depth)
            while heading_stack and heading_stack[-1][1] >= desired_level:
                heading_stack.pop()
            heading_stack.append((desired_level, desired_level))
            out_lines.append(f"{indent}{'#' * desired_level} {title_clean}")
            continue

        if not seen_title_h1:
            seen_title_h1 = True
            heading_stack = [(orig_level, 1)]
            out_lines.append(f"{indent}# {title_clean}")
            continue

        effective_orig = max(orig_level, 2)
        while heading_stack and heading_stack[-1][0] >= effective_orig:
            heading_stack.pop()

        norm_level = 2 if not heading_stack else max(2, min(6, heading_stack[-1][1] + 1))
        heading_stack.append((effective_orig, norm_level))
        out_lines.append(f"{indent}{'#' * norm_level} {title_clean}")

    return re.sub(r"\n{3,}", "\n\n", "\n".join(out_lines)).strip()


def clean_stray_line_hyphens(markdown_text: str) -> str:
    """Fix any stray hyphenated word breaks left across prose lines outside code fences."""
    out: list[str] = []
    in_fence = False
    fence_char = ""
    fence_len = 0

    for line in markdown_text.splitlines():
        f_match = FENCE_RE.match(line)
        if f_match:
            marker = f_match.group(1)
            if not in_fence:
                in_fence = True
                fence_char, fence_len = marker[0], len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_len:
                in_fence = False
            out.append(line)
            continue

        if (
            not in_fence
            and out
            and out[-1].endswith("-")
            and not out[-1].lstrip().startswith(("#", "|", ">", "```"))
            and line
            and line[0].isalpha()
            and not _is_table_row(line)
        ):
            out[-1] = _dehyphenate_join(out[-1], line.strip())
        else:
            out.append(line)

    return "\n".join(out)


def build_final_markdown(
    pages_md: list[str],
    merge_tables: bool,
    fix_headings: bool,
    add_page_dividers: bool,
) -> str:
    stitched = stitch_pages(
        pages_md,
        merge_tables=merge_tables,
        add_page_dividers=add_page_dividers,
    )
    stitched = clean_stray_line_hyphens(stitched)
    if fix_headings:
        stitched = normalize_headings(stitched)
    return stitched


# ---------------------------------------------------------------------------
# Streamlit Application
# ---------------------------------------------------------------------------

def main() -> None:
    st.set_page_config(page_title="Doc2MD (Local Ollama Vision)", layout="wide")
    st.title("Doc2MD — Local Multimodal Document to Markdown")
    st.caption(
        "Convert PDFs, images, or entire folders into structured Markdown via local Ollama "
        "(vision health check, hybrid column-sorted extraction, smart table & 240 DPI diagram handling, "
        "per-page checkpointing, split-table merging, and heading normalization)."
    )

    # --- Sidebar Configuration ---
    with st.sidebar:
        st.header("Ollama Settings")
        ollama_url = st.text_input("Ollama Base URL", value="http://localhost:11434")

        available_models = get_ollama_models(ollama_url)
        if available_models:
            model_name = st.selectbox("Vision Model", options=available_models, index=0)
        else:
            st.warning("Could not fetch models from Ollama. Make sure `ollama serve` is running.")
            model_name = st.text_input("Vision Model (manual)", value="gemma4:12b")

        caps = get_model_capabilities(ollama_url, model_name)
        supports_vision = ("vision" in caps) or ("gemma4" in model_name.lower()) or ("vl" in model_name.lower())
        supports_thinking = ("thinking" in caps) or ("gemma4" in model_name.lower())

        if caps:
            st.caption(f"Capabilities: `{', '.join(sorted(caps))}`")
            if "vision" not in caps:
                st.error(f"`{model_name}` does not report vision support. Pick a multimodal model.")

        if st.button("Test Model Vision", help="Sends a synthetic red circle + 'OK 742' image to verify vision works."):
            with st.spinner(f"Testing `{model_name}` vision..."):
                ok, msg = run_vision_health_check(ollama_url, model_name, supports_thinking)
            if ok:
                st.success(msg)
            else:
                st.error(msg)
                st.caption("Tip: Try `gemma4:12b`, `qwen3-vl:8b`, or re-pull the model (`ollama rm` + `ollama pull`).")

        disable_thinking = st.checkbox(
            "Disable thinking mode (recommended)",
            value=True,
            help="Sends think=false on thinking-capable models like Gemma 4 to avoid empty outputs and loops.",
        )

        st.header("Extraction Settings")
        use_hybrid_text = st.checkbox(
            "Hybrid text + vision (digital PDFs)",
            value=True,
            help="Passes column-sorted, unwrapped PDF text alongside the page image. Uncheck for pure vision-only OCR.",
        )
        enable_visual_pass = st.checkbox(
            "Auto-crop & explain diagrams/charts (240 DPI)",
            value=True,
            help="Detects 2D vector diagrams and raster figures, previews crops, and runs a dedicated vision-only explainer.",
        )
        enable_gap_patch = st.checkbox(
            "Recover skipped top/pre-heading text",
            value=True,
            help="Patches continuation prose or bullets skipped before the first heading on a page.",
        )
        dpi = st.slider("PDF Render DPI", min_value=140, max_value=300, value=200, step=10)
        max_side = st.slider("Max Image Dimension (px)", min_value=1024, max_value=2400, value=1600, step=64)
        num_ctx = st.select_slider("Context Window (num_ctx)", options=[4096, 8192, 16384, 32768], value=16384)
        num_predict = st.select_slider("Max Output Tokens / Page", options=[2048, 4096, 6144, 8192], value=4096)
        temperature = st.slider("Temperature", min_value=0.0, max_value=1.2, value=0.6, step=0.05)
        repeat_penalty = st.slider("Repeat Penalty", min_value=1.0, max_value=1.5, value=1.15, step=0.05)

        st.header("Checkpointing & Post-Processing")
        cache_dir_str = st.text_input("Checkpoint Cache Folder", value="./.cache")
        use_checkpoint_cache = st.checkbox("Resume from per-page checkpoints", value=True)
        force_reprocess = st.checkbox("Force re-run (overwrite cached pages)", value=False)
        enable_table_merge = st.checkbox("Merge split tables across pages", value=True)
        enable_heading_norm = st.checkbox("Normalize heading hierarchy", value=True)
        add_page_dividers = st.checkbox("Add page comments/dividers", value=False)

        st.header("Output Settings")
        output_dir_str = st.text_input("Save Markdown Folder", value="./markdown_output")
        merge_folder_images = st.checkbox("Merge standalone images into one .md file", value=False)

    # --- Input Selection ---
    input_mode = st.radio(
        "Input Source",
        options=["Upload File(s) (PDF / Images)", "Local Folder Path"],
        horizontal=True,
    )

    jobs: list[Tuple[str, bytes]] = []

    if input_mode == "Upload File(s) (PDF / Images)":
        uploaded_files = st.file_uploader(
            "Upload PDFs or Images",
            type=["pdf", "png", "jpg", "jpeg", "webp", "bmp", "tiff"],
            accept_multiple_files=True,
        )
        if uploaded_files:
            jobs = [(uf.name, uf.read()) for uf in uploaded_files]
    else:
        col_path, col_rec = st.columns([4, 1])
        with col_path:
            folder_str = st.text_input("Enter local folder path", placeholder=r"C:\docs\manuals or /home/user/docs")
        with col_rec:
            recursive = st.checkbox("Recursive", value=False)

        if folder_str:
            folder_path = Path(folder_str).expanduser()
            if folder_path.is_dir():
                found = collect_folder_files(folder_path, recursive=recursive)
                st.info(f"Found **{len(found)}** supported file(s) in `{folder_path}`.")
                if found:
                    with st.expander("Preview discovered files"):
                        for f in found:
                            st.text(str(f.relative_to(folder_path)))
                    jobs = [(f.name, f.read_bytes()) for f in found]
            else:
                st.error("Folder path does not exist or is not a directory.")

    # --- Run Conversion ---
    if st.button("Convert to Markdown", type="primary", disabled=(not jobs or not supports_vision)):
        out_dir = Path(output_dir_str).expanduser()
        out_dir.mkdir(parents=True, exist_ok=True)
        cache_root = Path(cache_dir_str).expanduser()
        cache_root.mkdir(parents=True, exist_ok=True)

        grouped_jobs: list[Tuple[str, list[PageAsset], str]] = []
        standalone_pages: list[PageAsset] = []
        standalone_raw: list[bytes] = []

        with st.spinner("Rendering PDFs, analyzing tables, and detecting figures/diagrams..."):
            for name, raw_bytes in jobs:
                suffix = Path(name).suffix.lower()
                pages = load_pages_for_item(name, raw_bytes, dpi=dpi, detect_visuals=enable_visual_pass)
                if merge_folder_images and suffix in SUPPORTED_IMAGES:
                    standalone_pages.extend(pages)
                    standalone_raw.append(raw_bytes)
                else:
                    doc_hash = compute_doc_hash([raw_bytes], model_name, use_hybrid_text, enable_visual_pass)
                    grouped_jobs.append((Path(name).stem, pages, doc_hash))

            if standalone_pages:
                merged_hash = compute_doc_hash(standalone_raw, model_name, use_hybrid_text, enable_visual_pass)
                grouped_jobs.append(("merged_images", standalone_pages, merged_hash))

        total_pages_all = sum(len(pages) for _, pages, _ in grouped_jobs)
        overall_progress = st.progress(0.0)
        done_pages = 0
        saved_outputs: list[Tuple[str, Path, str]] = []

        for doc_stem, pages, doc_hash in grouped_jobs:
            st.subheader(f"Processing: `{doc_stem}` ({len(pages)} page(s)) — Cache ID: `{doc_hash}`")
            save_cache_metadata(cache_root, doc_hash, doc_stem, model_name, len(pages))

            out_file = out_dir / f"{doc_stem}.md"
            doc_md_pages: list[str] = []

            for idx, asset in enumerate(pages, start=1):
                page_cache_file = get_page_cache_path(cache_root, doc_hash, idx)
                col_img, col_md = st.columns([1, 2])

                with col_img:
                    st.image(asset.image, caption=f"{doc_stem} — Page {idx}/{len(pages)}", width=360)
                    if asset.visual_crops:
                        with st.expander(f"Detected Visual Crops ({len(asset.visual_crops)})", expanded=True):
                            for v_i, crop in enumerate(asset.visual_crops, start=1):
                                st.image(
                                    crop.image,
                                    caption=f"Crop {v_i}: {crop.caption_hint or 'Figure/Chart'}",
                                    width=300,
                                )

                with col_md:
                    status_box = st.empty()
                    stream_box = st.empty()

                    cached_valid = False
                    if use_checkpoint_cache and not force_reprocess and page_cache_file.exists():
                        cached_text = page_cache_file.read_text(encoding="utf-8")
                        if detect_degeneration(cached_text, final_check=True) is None:
                            stream_box.markdown(cached_text)
                            status_box.success(
                                f"Page {idx}/{len(pages)} restored from checkpoint (`{page_cache_file.name}`)."
                            )
                            doc_md_pages.append(cached_text)
                            cached_valid = True

                    if not cached_valid:
                        img_b64 = pil_to_base64_png(asset.image, max_side=max_side)
                        ref_text = asset.full_reference_text if use_hybrid_text else ""
                        cleaned_page: Optional[str] = None
                        last_err = ""

                        for attempt in range(1, 3):
                            attempt_temp = temperature if attempt == 1 else max(temperature, 0.8)
                            attempt_rp = repeat_penalty if attempt == 1 else max(repeat_penalty, 1.2)
                            attempt_seed = None if attempt == 1 else (4000 + idx * 23 + attempt)
                            mode_label = "hybrid text+vision" if ref_text else "pure vision-only"

                            status_box.info(
                                f"Page {idx}/{len(pages)} — attempt {attempt}/2 "
                                f"(`{model_name}`, {mode_label}, temp={attempt_temp:.2f})..."
                            )

                            accumulated = ""
                            try:
                                for token in stream_ollama_vision(
                                    base_url=ollama_url,
                                    model=model_name,
                                    img_b64=img_b64,
                                    page_num=idx,
                                    total_pages=len(pages),
                                    reference_text=ref_text,
                                    num_ctx=num_ctx,
                                    num_predict=num_predict,
                                    temperature=attempt_temp,
                                    repeat_penalty=attempt_rp,
                                    disable_thinking=disable_thinking,
                                    supports_thinking=supports_thinking,
                                    seed=attempt_seed,
                                ):
                                    accumulated += token
                                    stream_box.markdown(accumulated + "▌")

                                candidate = clean_model_output(accumulated)
                                final_issue = detect_degeneration(candidate, final_check=True)
                                if final_issue:
                                    raise DegenerationError(final_issue)

                                cleaned_page = candidate
                                break
                            except DegenerationError as exc:
                                last_err = f"Degeneration detected ({exc})"
                                status_box.warning(f"Page {idx}: {last_err} on attempt {attempt}/2 — retrying...")
                                stream_box.empty()
                            except requests.RequestException as exc:
                                last_err = f"Ollama request error: {exc}"
                                break

                        if cleaned_page is not None:
                            # 1) Patch skipped top/pre-heading continuation prose or bullets
                            if enable_gap_patch and asset.ordered_blocks:
                                missed_text, insert_idx = find_pre_heading_gaps(asset.ordered_blocks, cleaned_page)
                                if missed_text:
                                    status_box.info(
                                        f"Page {idx}/{len(pages)} — recovering skipped pre-heading text..."
                                    )
                                    patched = format_missing_gap_patch(
                                        base_url=ollama_url,
                                        model=model_name,
                                        missing_text=missed_text,
                                        disable_thinking=disable_thinking,
                                        supports_thinking=supports_thinking,
                                    )
                                    cleaned_page = apply_gap_patch(cleaned_page, patched, insert_idx)

                            # 2) Dedicated 240 DPI vision-only pass for detected charts/diagrams
                            if enable_visual_pass and asset.visual_crops:
                                existing_visuals = len(
                                    re.findall(r"\*\*\[(?:Diagram Explanation|Image)\]:\*\*", cleaned_page)
                                )
                                if existing_visuals < len(asset.visual_crops):
                                    for v_idx, crop in enumerate(asset.visual_crops, start=1):
                                        status_box.info(
                                            f"Page {idx}/{len(pages)} — explaining visual crop {v_idx}/{len(asset.visual_crops)}..."
                                        )
                                        visual_md = explain_visual_crop(
                                            base_url=ollama_url,
                                            model=model_name,
                                            crop=crop,
                                            num_ctx=num_ctx,
                                            disable_thinking=disable_thinking,
                                            supports_thinking=supports_thinking,
                                        )
                                        if visual_md:
                                            cleaned_page = inject_visual_block(cleaned_page, visual_md, crop.caption_hint)

                            stream_box.markdown(cleaned_page)
                            page_cache_file.parent.mkdir(parents=True, exist_ok=True)
                            page_cache_file.write_text(cleaned_page, encoding="utf-8")
                            doc_md_pages.append(cleaned_page)
                            status_box.success(f"Page {idx}/{len(pages)} saved to checkpoint & `.md`.")
                        else:
                            status_box.error(f"Page {idx}/{len(pages)} failed after retries: {last_err}")
                            doc_md_pages.append(f"<!-- Page {idx} failed: {last_err} -->")

                # Progressively stitch, post-process, and flush the .md file after every page
                progressive_md = build_final_markdown(
                    doc_md_pages,
                    merge_tables=enable_table_merge,
                    fix_headings=enable_heading_norm,
                    add_page_dividers=add_page_dividers,
                )
                out_file.write_text(progressive_md, encoding="utf-8")

                done_pages += 1
                overall_progress.progress(done_pages / max(total_pages_all, 1))

            final_md = build_final_markdown(
                doc_md_pages,
                merge_tables=enable_table_merge,
                fix_headings=enable_heading_norm,
                add_page_dividers=add_page_dividers,
            )
            out_file.write_text(final_md, encoding="utf-8")
            saved_outputs.append((doc_stem, out_file, final_md))

        st.success(f"Finished! Saved {len(saved_outputs)} Markdown file(s) to `{out_dir.resolve()}`.")

        for doc_stem, out_file, final_md in saved_outputs:
            with st.expander(f"Final Output: {out_file.name}", expanded=(len(saved_outputs) == 1)):
                tab_preview, tab_raw = st.tabs(["Rendered Markdown", "Raw Markdown"])
                with tab_preview:
                    st.markdown(final_md)
                with tab_raw:
                    st.code(final_md, language="markdown")
                st.download_button(
                    label=f"Download {out_file.name}",
                    data=final_md.encode("utf-8"),
                    file_name=out_file.name,
                    mime="text/markdown",
                    key=f"dl_{doc_stem}",
                )


if __name__ == "__main__":
    main()