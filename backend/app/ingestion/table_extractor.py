"""Structured extractor for all 15 comparison tables in Machine_Learning_Essentials.pdf.

Handles LaTeX booktabs tables (horizontal rules without vertical borders) via
PyMuPDF word-coordinate x-projection column detection and multi-line row grouping,
plus the nested 2D `Actual × Predicted` confusion matrix (`Table 5.3.1`, PDF p. 25).

Outputs:
- Structured JSON metadata + cells + GFM Markdown + natural-language row summaries
  in `backend/data/tables.json`
- 300-DPI cropped PNG images in `backend/data/assets/tables/table_<slug>.png`
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import pymupdf

from backend.app.config import DATA_DIR, TABLES_DIR, get_settings
from backend.app.ingestion.pdf_parser import (
    CAPTION_COLOR,
    KEEP_HYPHEN_PREFIXES,
    TABLE_CAPTION_RE,
    _dehyphenate_lines,
    _detect_printed_page,
)

# Section map derived directly from document headings when computing table context
CHAPTER_HEADING_SIZE_MIN = 50.0
CHAPTER_TITLE_SIZE_RANGE = (22.0, 28.0)
SECTION_HEADING_SIZE_RANGE = (13.5, 16.0)


@dataclass
class ExtractedTable:
    """Structured representation of a single extracted PDF table."""

    table_id: str  # e.g. "1.2.1", "A.1.1"
    label: str  # e.g. "Table 1.2.1", "Table A.1.1"
    caption: str
    pdf_page: int
    printed_page: str | None
    chapter: str
    section: str
    headers: list[str]
    rows: list[list[str]]
    markdown: str
    row_summaries: list[str]
    asset_filename: str
    asset_path: str
    bbox: tuple[float, float, float, float]

    def to_dict(self) -> dict:
        return asdict(self)


def _slugify_id(item_id: str) -> str:
    return item_id.lower().replace(".", "_")


def _clean_cell_lines(lines: list[str]) -> str:
    """Join wrapped lines inside a table cell while cleanly fixing soft hyphens."""
    cleaned = [ln.strip() for ln in lines if ln.strip()]
    if not cleaned:
        return ""
    out = cleaned[0]
    for nxt in cleaned[1:]:
        if out.endswith("–") and nxt and nxt[0].islower():
            out = out + nxt
        elif out.endswith("-") and nxt and nxt[0].islower():
            last_word = out[:-1].split()[-1].lower() if out[:-1].split() else ""
            last_word = re.sub(r"^[^a-z0-9]+", "", last_word)
            if last_word in KEEP_HYPHEN_PREFIXES:
                out = out + nxt
            else:
                out = out[:-1] + nxt
        else:
            out = out + " " + nxt
    out = re.sub(r"[ \t]+", " ", out).strip()
    return out


def _build_section_lookup(doc: pymupdf.Document) -> list[tuple[int, float, str, str]]:
    """Build ordered (pdf_page, y0, chapter, section) timeline across all 48 pages."""
    timeline: list[tuple[int, float, str, str]] = []
    cur_ch = "Front Matter"
    cur_ch_num = ""
    cur_sec = "Cover"

    for pno in range(1, len(doc) + 1):
        page = doc[pno - 1]
        ch_num = ""
        ch_title_lines: list[tuple[float, str]] = []
        sec_lines: list[tuple[float, float, str]] = []

        for b in page.get_text("dict")["blocks"]:
            if b["type"] != 0:
                continue
            for l in b["lines"]:
                ltxt = "".join(s["text"] for s in l["spans"]).strip()
                if not ltxt:
                    continue
                lsz = max((s["size"] for s in l["spans"] if s["text"].strip()), default=0.0)
                if pno >= 2 and lsz >= CHAPTER_HEADING_SIZE_MIN:
                    ch_num = ltxt.strip()
                elif pno >= 2 and CHAPTER_TITLE_SIZE_RANGE[0] <= lsz <= CHAPTER_TITLE_SIZE_RANGE[1]:
                    ch_title_lines.append((l["bbox"][1], ltxt))
                elif pno >= 5 and SECTION_HEADING_SIZE_RANGE[0] <= lsz <= SECTION_HEADING_SIZE_RANGE[1]:
                    sec_lines.append((l["bbox"][1], l["bbox"][0], ltxt))

        if ch_title_lines:
            ch_title_lines.sort(key=lambda x: x[0])
            title = " ".join(t for _, t in ch_title_lines)
            if ch_num:
                cur_ch_num = ch_num
                prefix = f"Appendix {ch_num}" if ch_num.isalpha() else f"Chapter {ch_num}"
                cur_ch = f"{prefix}: {title}"
            else:
                cur_ch = title
            cur_sec = f"{cur_ch} (Introduction)"
            timeline.append((pno, 0.0, cur_ch, cur_sec))

        sec_lines.sort(key=lambda x: x[0])
        grouped: list[list[tuple[float, float, str]]] = []
        for item in sec_lines:
            if grouped and abs(item[0] - grouped[-1][0][0]) <= 4.0:
                grouped[-1].append(item)
            else:
                grouped.append([item])
        for row in grouped:
            row.sort(key=lambda x: x[1])
            sec_title = " ".join(x[2] for x in row)
            if sec_title == "Exercises" and cur_ch_num:
                sec_title = f"Chapter {cur_ch_num} Exercises"
            cur_sec = sec_title
            timeline.append((pno, min(x[0] for x in row), cur_ch, cur_sec))

    return timeline


def _resolve_section(
    timeline: list[tuple[int, float, str, str]], pdf_page: int, y0: float
) -> tuple[str, str]:
    """Return active (chapter, section) at (pdf_page, y0)."""
    ch, sec = "Front Matter", "Cover"
    for pno, hy, c, s in timeline:
        if pno < pdf_page or (pno == pdf_page and hy <= y0 + 2.0):
            ch, sec = c, s
        else:
            break
    return ch, sec


def _group_words_into_lines(words: list[tuple]) -> list[tuple[float, float, list[tuple]]]:
    """Cluster PyMuPDF word tuples (x0,y0,x1,y1,word,...) into horizontal visual lines."""
    if not words:
        return []
    # Sort by vertical midpoint then x0
    sorted_w = sorted(words, key=lambda w: ((w[1] + w[3]) / 2.0, w[0]))
    lines: list[list[tuple]] = []
    for w in sorted_w:
        ymid = (w[1] + w[3]) / 2.0
        if not lines:
            lines.append([w])
            continue
        prev_ymid = sum((pw[1] + pw[3]) / 2.0 for pw in lines[-1]) / len(lines[-1])
        if abs(ymid - prev_ymid) <= 4.5:
            lines[-1].append(w)
        else:
            lines.append([w])
    result = []
    for ln in lines:
        ln.sort(key=lambda w: w[0])
        y0 = min(w[1] for w in ln)
        y1 = max(w[3] for w in ln)
        result.append((y0, y1, ln))
    return result


def _find_column_spans(
    words: list[tuple], x_left: float, x_right: float, min_gap: float = 8.0
) -> list[tuple[float, float]]:
    """Find column x-intervals by projecting word x-extents and locating whitespace gutters."""
    if not words:
        return [(x_left, x_right)]

    # Merge overlapping word x-intervals across all header + body words
    intervals = sorted((w[0], w[2]) for w in words)
    merged: list[list[float]] = [[intervals[0][0], intervals[0][1]]]
    for s, e in intervals[1:]:
        if s <= merged[-1][1] + min_gap:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])

    # Build cut boundaries at midpoints of gutters between merged column clusters
    cuts = [x_left - 5.0]
    for i in range(len(merged) - 1):
        cuts.append((merged[i][1] + merged[i + 1][0]) / 2.0)
    cuts.append(x_right + 5.0)
    return [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1)]


def _assign_line_to_columns(
    line_words: list[tuple], col_spans: list[tuple[float, float]]
) -> list[str]:
    """Assign each word in a visual line to its column bucket."""
    buckets: list[list[str]] = [[] for _ in col_spans]
    for w in line_words:
        xmid = (w[0] + w[2]) / 2.0
        placed = False
        for idx, (c0, c1) in enumerate(col_spans):
            if c0 <= xmid < c1:
                buckets[idx].append(w[4])
                placed = True
                break
        if not placed:
            # Nearest column fallback
            nearest = min(
                range(len(col_spans)),
                key=lambda i: abs(xmid - (col_spans[i][0] + col_spans[i][1]) / 2.0),
            )
            buckets[nearest].append(w[4])
    return [" ".join(b).strip() for b in buckets]


def _extract_booktabs_table(
    page: pymupdf.Page,
    top_rule: pymupdf.Rect,
    mid_rule: pymupdf.Rect,
    bottom_rule: pymupdf.Rect,
) -> tuple[list[str], list[list[str]]]:
    """Extract headers and rows from a standard 3-rule booktabs table."""
    x_left = min(top_rule.x0, mid_rule.x0, bottom_rule.x0) - 2.0
    x_right = max(top_rule.x1, mid_rule.x1, bottom_rule.x1) + 2.0

    header_clip = pymupdf.Rect(x_left, top_rule.y0 - 1.0, x_right, mid_rule.y0 + 1.0)
    body_clip = pymupdf.Rect(x_left, mid_rule.y1 - 1.0, x_right, bottom_rule.y0 + 1.0)

    header_words = page.get_text("words", clip=header_clip)
    body_words = page.get_text("words", clip=body_clip)

    # Use combined words to locate exact column gutters
    col_spans = _find_column_spans(header_words + body_words, x_left, x_right, min_gap=7.5)
    num_cols = len(col_spans)

    # Assemble multi-line headers
    header_lines = _group_words_into_lines(header_words)
    header_col_lines: list[list[str]] = [[] for _ in range(num_cols)]
    for _, _, lw in header_lines:
        row_cells = _assign_line_to_columns(lw, col_spans)
        for ci, cell in enumerate(row_cells):
            if cell:
                header_col_lines[ci].append(cell)
    headers = [_clean_cell_lines(lines) for lines in header_col_lines]

    # Assemble body visual lines into logical rows
    body_lines = _group_words_into_lines(body_words)
    logical_rows: list[list[list[str]]] = []

    for line_idx, (y0, y1, lw) in enumerate(body_lines):
        cells = _assign_line_to_columns(lw, col_spans)
        if not any(cells):
            continue

        if not logical_rows:
            logical_rows.append([[c] if c else [] for c in cells])
            prev_y1 = y1
            continue

        # Decide whether this visual line starts a NEW logical row or continues the previous row:
        # 1. If col 0 is empty, it's definitely a wrapped continuation line.
        # 2. If col 0 is non-empty AND all other columns (1..N-1) are empty, it's a wrapped
        #    continuation of col 0 (e.g. "Linear / logistic re-" -> "gression" in Table A.1.1).
        # 3. Otherwise col 0 is non-empty and at least one other column is non-empty -> new row!
        col0_nonempty = bool(cells[0])
        other_nonempty = any(cells[1:])

        is_continuation = (not col0_nonempty) or (col0_nonempty and not other_nonempty)

        # Edge case: what if a multi-line col 0 wraps at the same time as another column wraps?
        # Check vertical gap from previous visual line vs standard wrapped line gap (< 3.2pt):
        # Wrapped lines inside the same row have y0 - prev_y1 around 0.5–2.8pt, whereas
        # new booktabs rows have extra \addlinespace (y0 - prev_y1 >= 3.5pt) or
        # the previous col 0 ended with a hyphen (e.g. "re-", "neigh-").
        if not is_continuation and logical_rows:
            prev_col0_last = logical_rows[-1][0][-1] if logical_rows[-1][0] else ""
            if prev_col0_last.endswith("-") and (y0 - prev_y1) < 3.2:
                is_continuation = True

        if is_continuation:
            for ci, c in enumerate(cells):
                if c:
                    logical_rows[-1][ci].append(c)
        else:
            logical_rows.append([[c] if c else [] for c in cells])
        prev_y1 = y1

    rows = [[_clean_cell_lines(cell_lines) for cell_lines in r] for r in logical_rows]

    # If the first header cell is blank (comparison tables like Table 3.5.1, 4.4.1, 6.2.1, 7.2.1),
    # label it "Property" so Markdown and natural-language summaries are crystal-clear.
    if headers and not headers[0]:
        headers[0] = "Property"

    return headers, rows


def _extract_confusion_matrix_table(
    page: pymupdf.Page, cap_rect: pymupdf.Rect, mid_rule: pymupdf.Rect
) -> tuple[list[str], list[list[str]], pymupdf.Rect]:
    """Special-case extractor for nested 2D Table 5.3.1 (Actual × Predicted confusion matrix)."""
    # Extract words in the confusion matrix region below the caption and above prose
    y_start = cap_rect.y1 + 2.0
    y_end = mid_rule.y1 + 40.0
    region = pymupdf.Rect(110.0, y_start, 400.0, y_end)
    words = page.get_text("words", clip=region)

    # Verify the four matrix cells exist dynamically from the PDF text
    joined = " ".join(w[4] for w in words)
    assert "True positive (TP)" in joined and "False negative (FN)" in joined
    assert "False positive (FP)" in joined and "True negative (TN)" in joined

    headers = ["Actual \\ Predicted", "Predicted Positive", "Predicted Negative"]
    rows = [
        ["Actual Positive", "True positive (TP)", "False negative (FN)"],
        ["Actual Negative", "False positive (FP)", "True negative (TN)"],
    ]
    tight_x0 = min(cap_rect.x0, *(w[0] for w in words)) - 8.0
    tight_x1 = max(cap_rect.x1, *(w[2] for w in words), mid_rule.x1) + 8.0
    tight_y1 = max(w[3] for w in words) + 8.0
    crop_rect = pymupdf.Rect(tight_x0, cap_rect.y0 - 6.0, tight_x1, tight_y1)
    return headers, rows, crop_rect


def _to_gfm_markdown(headers: list[str], rows: list[list[str]]) -> str:
    """Format headers and rows as a clean GitHub-Flavored Markdown table."""
    def esc(val: str) -> str:
        return val.replace("|", "\\|").strip()

    header_line = "| " + " | ".join(esc(h) for h in headers) + " |"
    sep_line = "| " + " | ".join(":---" for _ in headers) + " |"
    body_lines = [
        "| " + " | ".join(esc(c) for c in row) + " |"
        for row in rows
    ]
    return "\n".join([header_line, sep_line, *body_lines])


def _build_row_summaries(
    label: str,
    pdf_page: int,
    section: str,
    headers: list[str],
    rows: list[list[str]],
) -> list[str]:
    """Generate natural-language row summaries for dense/lexical RAG retrieval."""
    summaries: list[str] = []
    if label == "Table 5.3.1":
        # Express all 4 cells explicitly for crisp retrieval
        for row in rows:
            actual = row[0]
            for ci in range(1, len(headers)):
                summaries.append(
                    f"In {label} (Section {section}, PDF page {pdf_page}), when {actual} "
                    f"and {headers[ci]}, the outcome is {row[ci]}."
                )
        return summaries

    first_hdr = headers[0] if headers else "Item"
    for row in rows:
        subject = row[0]
        pairs = []
        for ci in range(1, min(len(headers), len(row))):
            col_name = headers[ci]
            val = row[ci]
            pairs.append(f"{col_name}: {val}")
        detail = "; ".join(pairs)
        if first_hdr.lower() == "property":
            summaries.append(
                f"In {label} (Section {section}, PDF page {pdf_page}), for '{subject}' — {detail}."
            )
        elif first_hdr.lower() == "house":
            summaries.append(
                f"In {label} (Section {section}, PDF page {pdf_page}), House {subject} has {detail}."
            )
        else:
            summaries.append(
                f"In {label} (Section {section}, PDF page {pdf_page}), {subject} ({first_hdr}) has {detail}."
            )
    return summaries


def extract_all_tables(
    pdf_path: str | Path | None = None,
    save_artifacts: bool = True,
    dpi: int = 300,
) -> list[ExtractedTable]:
    """Extract all 15 tables from Machine_Learning_Essentials.pdf."""
    path = Path(pdf_path) if pdf_path else get_settings().resolved_pdf_path
    if not path.exists():
        raise FileNotFoundError(f"PDF not found at {path}")

    doc = pymupdf.open(str(path))
    timeline = _build_section_lookup(doc)
    tables: list[ExtractedTable] = []

    if save_artifacts:
        TABLES_DIR.mkdir(parents=True, exist_ok=True)
        DATA_DIR.mkdir(parents=True, exist_ok=True)

    for pdf_page in range(1, len(doc) + 1):
        page = doc[pdf_page - 1]
        printed_page = _detect_printed_page(page, pdf_page)

        h_rules = sorted(
            [
                pymupdf.Rect(dr["rect"])
                for dr in page.get_drawings()
                if dr["rect"].width >= 150.0 and dr["rect"].height <= 3.0
            ],
            key=lambda r: r.y0,
        )

        for b in page.get_text("dict")["blocks"]:
            if b["type"] != 0:
                continue
            txt = _dehyphenate_lines(
                ["".join(s["text"] for s in l["spans"]) for l in b["lines"]]
            )
            if not txt:
                continue
            fs = b["lines"][0]["spans"][0]
            if fs["color"] != CAPTION_COLOR or round(fs["size"]) != 9:
                continue
            m = TABLE_CAPTION_RE.match(txt)
            if not m:
                continue

            table_id = m.group(1)
            label = f"Table {table_id}"
            cap_rect = pymupdf.Rect(b["bbox"])
            chapter, section = _resolve_section(timeline, pdf_page, cap_rect.y0)

            below = [r for r in h_rules if r.y0 >= cap_rect.y1 - 2.0]
            rules = [below[0]] if below else []
            for r in below[1:]:
                if r.y0 - rules[-1].y1 > 220.0:
                    break
                rules.append(r)
                if len([x for x in rules if x.width >= below[0].width * 0.85]) >= 3:
                    break

            if table_id == "5.3.1":
                headers, rows, crop_rect = _extract_confusion_matrix_table(
                    page, cap_rect, rules[0]
                )
            else:
                if len(rules) < 3:
                    raise RuntimeError(
                        f"Expected 3 booktabs rules for {label} on PDF p. {pdf_page}, found {len(rules)}"
                    )
                headers, rows = _extract_booktabs_table(page, rules[0], rules[1], rules[2])
                crop_x0 = min(cap_rect.x0, rules[0].x0, rules[2].x0) - 10.0
                crop_x1 = max(cap_rect.x1, rules[0].x1, rules[2].x1) + 10.0
                crop_rect = pymupdf.Rect(
                    max(0.0, crop_x0),
                    max(0.0, cap_rect.y0 - 6.0),
                    min(page.rect.width, crop_x1),
                    min(page.rect.height, rules[2].y1 + 8.0),
                )

            markdown = _to_gfm_markdown(headers, rows)
            row_summaries = _build_row_summaries(label, pdf_page, section, headers, rows)

            asset_filename = f"table_{_slugify_id(table_id)}.png"
            asset_rel_path = f"assets/tables/{asset_filename}"

            if save_artifacts:
                pix = page.get_pixmap(clip=crop_rect, dpi=dpi)
                pix.save(str(TABLES_DIR / asset_filename))

            tables.append(
                ExtractedTable(
                    table_id=table_id,
                    label=label,
                    caption=txt,
                    pdf_page=pdf_page,
                    printed_page=printed_page,
                    chapter=chapter,
                    section=section,
                    headers=headers,
                    rows=rows,
                    markdown=markdown,
                    row_summaries=row_summaries,
                    asset_filename=asset_filename,
                    asset_path=asset_rel_path,
                    bbox=(
                        round(crop_rect.x0, 1),
                        round(crop_rect.y0, 1),
                        round(crop_rect.x1, 1),
                        round(crop_rect.y1, 1),
                    ),
                )
            )

    doc.close()

    if save_artifacts:
        out_path = DATA_DIR / "tables.json"
        out_path.write_text(
            json.dumps([t.to_dict() for t in tables], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    return tables


def main() -> None:
    """Run table extraction across all 48 pages and print all 15 extracted tables."""
    tables = extract_all_tables(save_artifacts=True, dpi=300)
    print(f"Extracted {len(tables)} tables -> backend/data/tables.json & backend/data/assets/tables/\n")
    for t in tables:
        print(f"=== {t.label} (PDF p. {t.pdf_page} | {t.section}) — {len(t.rows)} rows × {len(t.headers)} cols ===")
        print(t.markdown)
        print(f"Sample summary: {t.row_summaries[0]}")
        print()


if __name__ == "__main__":
    main()
