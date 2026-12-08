"""Layout- and hierarchy-aware 48-page PDF parser for Machine_Learning_Essentials.pdf.

Extracts structured blocks across all 48 pages with exact 1-indexed PDF page numbers
(1..48), running (chapter, section) tracking, intact callout boxes (Definitions,
Key Ideas, Worked Examples, Chapter Summaries — including cross-page continuations),
numbered equations, and clean prose free of running headers/footers, flattened tables,
and figure canvas labels.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import pymupdf

from backend.app.config import get_settings

BlockType = Literal[
    "front_matter",
    "prose",
    "definition",
    "key_idea",
    "worked_example",
    "chapter_summary",
    "formula",
    "exercises",
]

# Genuine hyphenated word prefixes to keep hyphenated if broken across lines
KEEP_HYPHEN_PREFIXES = {
    "long",
    "two",
    "three",
    "four",
    "five",
    "seventy",
    "gradient",
    "high",
    "low",
    "k",
    "self",
    "cross",
    "non",
    "multi",
    "mini",
    "bias",
    "add",
    "log",
    "feed",
    "well",
    "real",
    "one",
    "least",
    "trade",
    "back",
    "co",
    "e",
    "over",
    "under",
    "hyper",
    "pre",
    "post",
    "sub",
    "in",
    "out-of",
}

# Colors used in Machine_Learning_Essentials.pdf (rounded RGB tuples)
BLUE_BOX_FILL = (0.12, 0.31, 0.47)  # #1f4e79 — Definitions, Worked Examples, Chapter Summary
AMBER_BOX_FILL = (0.87, 0.42, 0.13)  # #de6b20 — Key Idea
CAPTION_COLOR = 0x1F4E79

TABLE_CAPTION_RE = re.compile(r"^Table\s+([0-9A-Z]+\.\d+\.\d+)\.")
FIGURE_CAPTION_RE = re.compile(r"^Figure\s+([0-9A-Z]+\.\d+\.\d+)\.")
DEFINITION_RE = re.compile(r"^(Definition\s+[0-9A-Z]+\.\d+\.\d+)\s*(\([^)]+\))?\.?")
WORKED_EXAMPLE_RE = re.compile(r"^(Worked Example:\s*[^\n]+)")
EQUATION_NUM_RE = re.compile(r"\((\d+\.\d+\.\d+|[A-Z]\.\d+\.\d+)\)")

# Clean canonical mathematical forms for the 4 numbered display equations whose
# LaTeX fraction bars or superscripts fragment across PyMuPDF spans/blocks.
CANONICAL_EQUATIONS: dict[str, dict[str, str]] = {
    "2.2.1": {
        "label": "Equation (2.2.1)",
        "name": "Bayes' theorem",
        "formula": "P(hypothesis | evidence) = [P(evidence | hypothesis) × P(hypothesis)] / P(evidence)",
    },
    "2.3.1": {
        "label": "Equation (2.3.1)",
        "name": "Gradient descent update rule",
        "formula": "new weights = old weights − learning rate × gradient",
    },
    "3.1.1": {
        "label": "Equation (3.1.1)",
        "name": "Simple linear regression",
        "formula": "predicted value = intercept + weight × feature",
    },
    "4.1.1": {
        "label": "Equation (4.1.1)",
        "name": "Sigmoid (logistic) function",
        "formula": "sigmoid(z) = 1 / (1 + e^(-z))",
    },
}


@dataclass
class ParsedBlock:
    """A single structurally coherent block extracted from the textbook PDF."""

    pdf_page: int
    end_page: int
    printed_page: str | None
    chapter: str
    section: str
    block_type: BlockType
    label: str
    text: str
    bbox: tuple[float, float, float, float]

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ParsedDocument:
    """Full parsed representation of all 48 pages of the textbook PDF."""

    source_pdf: str
    num_pages: int
    page_sections: dict[int, list[str]] = field(default_factory=dict)
    blocks: list[ParsedBlock] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "source_pdf": self.source_pdf,
            "num_pages": self.num_pages,
            "page_sections": {str(k): v for k, v in self.page_sections.items()},
            "blocks": [b.to_dict() for b in self.blocks],
        }


def _dehyphenate_lines(lines: list[str]) -> str:
    """Join lines into clean prose while fixing LaTeX line-wrap hyphens."""
    cleaned = [ln.strip() for ln in lines if ln.strip()]
    if not cleaned:
        return ""
    out = cleaned[0]
    for nxt in cleaned[1:]:
        if out.endswith("-") and nxt and nxt[0].islower():
            # Extract trailing token before the hyphen
            last_word = out[:-1].split()[-1].lower() if out[:-1].split() else ""
            # Strip leading punctuation if any
            last_word = re.sub(r"^[^a-z0-9]+", "", last_word)
            if last_word in KEEP_HYPHEN_PREFIXES:
                out = out + nxt
            else:
                out = out[:-1] + nxt
        else:
            out = out + " " + nxt
    return _normalize_spaces(out)


def _normalize_spaces(text: str) -> str:
    """Normalize whitespace and stray spacing around minus signs / symbols."""
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\s+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Fix PyMuPDF's `−learning` or `−30` vs `−1.5` cleanly while preserving `-`
    text = re.sub(r"([A-Za-z0-9])−([A-Za-z])", r"\1 − \2", text)
    return text.strip()


def _detect_printed_page(page: pymupdf.Page, pdf_page: int) -> str | None:
    """Extract the printed page number from running header/footer if present."""
    if pdf_page == 1:
        return None
    if pdf_page == 2:
        return "ii"
    if pdf_page == 3:
        return "iii"
    if pdf_page == 4:
        return "iv"
    # Chapters 1-9 and Appendix A have an exact -4 offset (PDF p. 5 -> printed p. 1)
    return str(pdf_page - 4)


def _is_header_or_footer(bbox: tuple[float, float, float, float], max_sz: float) -> bool:
    """Identify running headers (top) and chapter-opener printed page footers (bottom)."""
    _, y0, _, y1 = bbox
    if y1 <= 40.0 and max_sz <= 10.0:
        return True
    if y0 >= 675.0 and max_sz <= 10.0:
        return True
    return False


def _detect_callout_boxes(page: pymupdf.Page, pdf_page: int) -> list[tuple[pymupdf.Rect, tuple[float, float, float]]]:
    """Find outer bounding boxes of colored tcolorbox callouts on a page."""
    if pdf_page == 1:
        # Page 1 has a full-bleed cover banner rectangle, not a callout box
        return []
    candidates: list[tuple[pymupdf.Rect, tuple[float, float, float]]] = []
    for dr in page.get_drawings():
        r = dr["rect"]
        fill = dr.get("fill")
        if not fill or r.width < 380.0 or r.height < 20.0:
            continue
        color = tuple(round(v, 2) for v in fill)
        if color in {BLUE_BOX_FILL, AMBER_BOX_FILL}:
            candidates.append((pymupdf.Rect(r), color))

    # Deduplicate nested rects by keeping outermost containers
    outer: list[tuple[pymupdf.Rect, tuple[float, float, float]]] = []
    for r, color in sorted(candidates, key=lambda x: (x[0].y0, -x[0].get_area())):
        if any(
            o[0].contains(r)
            or (abs(o[0].y0 - r.y0) < 3.0 and abs(o[0].y1 - r.y1) < 3.0)
            for o in outer
        ):
            continue
        outer.append((r, color))
    return outer


def _detect_table_regions(page: pymupdf.Page) -> list[pymupdf.Rect]:
    """Detect bounding rectangles covering Table captions + their booktabs bodies."""
    regions: list[pymupdf.Rect] = []
    # Collect horizontal booktabs rules (wide, very thin lines/rects)
    h_rules: list[pymupdf.Rect] = []
    for dr in page.get_drawings():
        r = dr["rect"]
        if r.width >= 150.0 and r.height <= 3.0:
            h_rules.append(pymupdf.Rect(r))
    h_rules.sort(key=lambda r: r.y0)

    for b in page.get_text("dict")["blocks"]:
        if b["type"] != 0:
            continue
        txt = _dehyphenate_lines(
            ["".join(s["text"] for s in l["spans"]) for l in b["lines"]]
        )
        if not txt:
            continue
        first_span = b["lines"][0]["spans"][0]
        if first_span["color"] == CAPTION_COLOR and round(first_span["size"]) == 9:
            if TABLE_CAPTION_RE.match(txt):
                cap_rect = pymupdf.Rect(b["bbox"])
                # Find booktabs horizontal rules starting below caption.
                # A standard booktabs table has 3 rules (top, mid, bottom);
                # nested Table 5.3.1 has 4 (top, cmidrule, mid, bottom).
                below = [r for r in h_rules if r.y0 >= cap_rect.y1 - 2.0]
                if not below:
                    continue
                # Stop collecting rules if there's a big gap to another section/table
                # or after the bottom rule (which is thicker ~0.8pt or the last rule
                # before non-table prose).
                table_rules = [below[0]]
                for r in below[1:]:
                    # Check if a large vertical gap or section heading intervenes
                    if r.y0 - table_rules[-1].y1 > 220.0:
                        break
                    # Check if a callout box or 14.3pt heading lies between rules
                    between_rect = pymupdf.Rect(40, table_rules[-1].y1 + 2, 465, r.y0 - 2)
                    has_heading = False
                    for tb in page.get_text("dict", clip=between_rect)["blocks"]:
                        if tb["type"] != 0:
                            continue
                        for tl in tb["lines"]:
                            for ts in tl["spans"]:
                                if ts["size"] >= 13.0 and ts["text"].strip():
                                    has_heading = True
                    if has_heading:
                        break
                    table_rules.append(r)
                    # Standard booktabs has 3 rules; Table 5.3.1 has a short cmidrule
                    # right under the top rule so it has 4 rules.
                    full_width_rules = [
                        tr for tr in table_rules if tr.width >= below[0].width * 0.85
                    ]
                    if len(full_width_rules) >= 3:
                        break

                if len(table_rules) == 1:
                    # Table 5.3.1 (nested 2D confusion matrix) uses a single divider rule
                    # rather than 3 booktabs rules; extend down to the last non-prose block
                    # before the next body paragraph or heading.
                    bottom_y = table_rules[0].y1 + 4.0
                    for tb in page.get_text("dict")["blocks"]:
                        if tb["type"] != 0:
                            continue
                        tbr = pymupdf.Rect(tb["bbox"])
                        if tbr.y0 < cap_rect.y1:
                            continue
                        # Stop at next full-width body paragraph or section heading
                        t_max_sz = max(
                            (s["size"] for tl in tb["lines"] for s in tl["spans"] if s["text"].strip()),
                            default=0.0,
                        )
                        if t_max_sz >= 13.0 or (tbr.width >= 350.0 and tbr.y0 > table_rules[0].y1 + 20.0):
                            break
                        if tbr.y1 > bottom_y:
                            bottom_y = tbr.y1 + 4.0
                else:
                    bottom_y = table_rules[-1].y1 + 4.0
                regions.append(
                    pymupdf.Rect(35.0, cap_rect.y0 - 3.0, page.rect.width - 35.0, bottom_y)
                )
    return regions


def _detect_figure_regions(
    page: pymupdf.Page,
    callout_rects: list[pymupdf.Rect],
    table_rects: list[pymupdf.Rect],
) -> list[pymupdf.Rect]:
    """Detect bounding rectangles covering Figure vector graphics + captions."""
    regions: list[pymupdf.Rect] = []
    # Find figure captions sorted top-to-bottom
    captions: list[pymupdf.Rect] = []
    for b in page.get_text("dict")["blocks"]:
        if b["type"] != 0:
            continue
        txt = _dehyphenate_lines(
            ["".join(s["text"] for s in l["spans"]) for l in b["lines"]]
        )
        if not txt:
            continue
        first_span = b["lines"][0]["spans"][0]
        if first_span["color"] == CAPTION_COLOR and round(first_span["size"]) == 9:
            if FIGURE_CAPTION_RE.match(txt):
                captions.append(pymupdf.Rect(b["bbox"]))
    captions.sort(key=lambda r: r.y0)

    if not captions:
        return regions

    # Identify all non-figure content obstacles (headings, body prose paragraphs, callouts, tables)
    obstacles: list[float] = [42.0]  # below running header
    for r in callout_rects + table_rects:
        obstacles.append(r.y1)
    for b in page.get_text("dict")["blocks"]:
        if b["type"] != 0:
            continue
        br = pymupdf.Rect(b["bbox"])
        if br.y1 <= 40.0 or br.y0 >= 675.0:
            continue
        if any(br.intersects(c) for c in captions):
            continue
        # Normal body prose (size ~9.9-10.1, wide block > 260pt) or section heading (size >= 13.5)
        max_sz = max(
            (s["size"] for l in b["lines"] for s in l["spans"] if s["text"].strip()),
            default=0.0,
        )
        if max_sz >= 13.5 or (9.5 <= max_sz <= 10.6 and br.width >= 260.0):
            obstacles.append(br.y1)

    for cap in captions:
        # Upper limit is the lowest obstacle ending above the figure's caption,
        # OR previous figure caption's bottom
        prev_obs = [y for y in obstacles if y < cap.y0 - 20.0]
        top_limit = max(prev_obs) if prev_obs else 42.0
        # Refine top_y using drawings located between top_limit and cap.y0
        fig_drawings = []
        for dr in page.get_drawings():
            r = pymupdf.Rect(dr["rect"])
            if r.y0 >= top_limit - 5.0 and r.y1 <= cap.y0 + 2.0 and r.get_area() > 0.5:
                if not any(r.intersects(cr) for cr in callout_rects):
                    fig_drawings.append(r)
        if fig_drawings:
            top_y = min(r.y0 for r in fig_drawings) - 24.0
            top_y = max(top_y, top_limit + 2.0)
        else:
            top_y = top_limit + 2.0
        regions.append(pymupdf.Rect(35.0, top_y, page.rect.width - 35.0, cap.y1 + 3.0))
        obstacles.append(cap.y1)
    return regions


def _format_callout_text(raw_lines: list[str], box_type: BlockType) -> tuple[str, str]:
    """Extract clean (label, text) from a callout box."""
    if box_type == "chapter_summary":
        # Preserve bullet structure
        bullets: list[str] = []
        current: list[str] = []
        for ln in raw_lines:
            s = ln.strip()
            if not s or s == "Chapter Summary":
                continue
            if s.startswith("•"):
                if current:
                    bullets.append(_dehyphenate_lines(current))
                current = [s]
            else:
                current.append(s)
        if current:
            bullets.append(_dehyphenate_lines(current))
        return "Chapter Summary", "\n".join(bullets)

    if box_type == "worked_example":
        # First line is the white header bar title: "Worked Example: ..."
        title = raw_lines[0].strip() if raw_lines else "Worked Example"
        body = _dehyphenate_lines(raw_lines[1:]) if len(raw_lines) > 1 else ""
        return title, f"{title}\n{body}".strip()

    if box_type == "key_idea":
        joined = _dehyphenate_lines(raw_lines)
        if joined.startswith("Key Idea"):
            joined = re.sub(r"^Key Idea\s*", "Key Idea: ", joined)
            return "Key Idea", joined
        if joined.startswith("Avoid data leakage"):
            joined = re.sub(r"^Avoid data leakage\s*", "Avoid data leakage: ", joined)
            return "Key Idea: Avoid data leakage", joined
        title = raw_lines[0].strip() if raw_lines else "Key Idea"
        body = _dehyphenate_lines(raw_lines[1:]) if len(raw_lines) > 1 else ""
        return f"Key Idea: {title}", f"{title}: {body}".strip()

    if box_type == "definition":
        joined = _dehyphenate_lines(raw_lines)
        m = DEFINITION_RE.match(joined)
        label = m.group(1) if m else "Definition"
        # Clean inline numbered equation fragments if present inside a definition box
        eq_match = EQUATION_NUM_RE.search(joined)
        if eq_match and eq_match.group(1) in CANONICAL_EQUATIONS:
            eq_id = eq_match.group(1)
            eq_info = CANONICAL_EQUATIONS[eq_id]
            # Replace garbled fraction fragment after definition prose
            if eq_id == "2.2.1":
                idx = joined.find("P(hypothesis")
                if idx != -1:
                    joined = (
                        joined[:idx].rstrip()
                        + f"\n{eq_info['formula']} ({eq_id})."
                    )
            elif eq_id == "2.3.1":
                idx = joined.find("new weights")
                if idx != -1:
                    joined = (
                        joined[:idx].rstrip()
                        + f"\n{eq_info['formula']} ({eq_id})."
                    )
        return label, joined

    return "", _dehyphenate_lines(raw_lines)


def _classify_callout(
    raw_lines: list[str], color: tuple[float, float, float]
) -> tuple[BlockType, bool]:
    """Return (block_type, is_continuation) for a colored callout box."""
    joined = " ".join(ln.strip() for ln in raw_lines if ln.strip())
    if color == AMBER_BOX_FILL or joined.startswith("Key Idea"):
        return "key_idea", False
    if joined.startswith("Definition "):
        return "definition", False
    if joined.startswith("Worked Example:"):
        return "worked_example", False
    if joined.startswith("Chapter Summary"):
        return "chapter_summary", False
    # Continuation of previous page's callout box (e.g. p.32 Summary, p.35 Definition 7.2.1)
    return "definition", True


def _extract_box_lines(page: pymupdf.Page, rect: pymupdf.Rect) -> list[str]:
    """Extract ordered text lines inside a callout rectangle."""
    lines: list[tuple[float, float, str]] = []
    for b in page.get_text("dict", clip=rect)["blocks"]:
        if b["type"] != 0:
            continue
        for l in b["lines"]:
            txt = "".join(s["text"] for s in l["spans"]).strip()
            if txt:
                lines.append((l["bbox"][1], l["bbox"][0], txt))
    lines.sort(key=lambda x: (round(x[0], 1), x[1]))
    # Merge tokens on the exact same line (dy <= 3.0)
    merged: list[str] = []
    prev_y: float | None = None
    for y, _, txt in lines:
        if prev_y is not None and abs(y - prev_y) <= 3.0 and merged:
            merged[-1] = f"{merged[-1]} {txt}"
        else:
            merged.append(txt)
            prev_y = y
    return merged


def parse_pdf(pdf_path: str | Path | None = None) -> ParsedDocument:
    """Parse all 48 pages of Machine_Learning_Essentials.pdf into structured blocks."""
    path = Path(pdf_path) if pdf_path else get_settings().resolved_pdf_path
    if not path.exists():
        raise FileNotFoundError(f"PDF not found at {path}")

    doc = pymupdf.open(str(path))
    num_pages = len(doc)

    current_chapter = "Front Matter"
    current_chapter_num = ""
    current_section = "Cover"

    blocks: list[ParsedBlock] = []
    page_sections: dict[int, list[str]] = {}

    for pdf_page in range(1, num_pages + 1):
        page = doc[pdf_page - 1]
        printed_page = _detect_printed_page(page, pdf_page)
        sections_on_page: list[str] = []

        # Track initial section continuing from previous page (for content pages)
        if pdf_page >= 5 and current_section:
            sections_on_page.append(current_section)

        # 1. Detect callouts, tables, and figures on this page
        callout_items = _detect_callout_boxes(page, pdf_page)
        callout_rects = [r for r, _ in callout_items]
        table_rects = _detect_table_regions(page)
        figure_rects = _detect_figure_regions(page, callout_rects, table_rects)

        # 2. Extract page headings and regular text blocks in top-to-bottom order
        # First collect chapter number + title on chapter opener pages
        chapter_num_text = ""
        chapter_title_lines: list[tuple[float, str]] = []
        section_heading_lines: list[tuple[float, float, str]] = []
        raw_text_blocks: list[dict] = []

        for b in page.get_text("dict")["blocks"]:
            if b["type"] != 0:
                continue
            br = pymupdf.Rect(b["bbox"])
            all_spans = [s for l in b["lines"] for s in l["spans"] if s["text"].strip()]
            if not all_spans:
                continue
            max_sz = max(s["size"] for s in all_spans)

            if _is_header_or_footer(b["bbox"], max_sz):
                continue

            # Check for chapter number (sz ~59.8) or chapter title (sz ~24.8) or section (sz ~14.3)
            # Note: PyMuPDF sometimes puts chapter number and title in the same block.
            non_heading_lines = []
            for l in b["lines"]:
                ltxt = "".join(s["text"] for s in l["spans"]).strip()
                if not ltxt:
                    continue
                lsz = max((s["size"] for s in l["spans"] if s["text"].strip()), default=0.0)
                if pdf_page >= 2 and lsz >= 50.0:
                    chapter_num_text = ltxt
                elif pdf_page >= 2 and 22.0 <= lsz <= 28.0:
                    chapter_title_lines.append((l["bbox"][1], ltxt))
                elif pdf_page >= 5 and 13.5 <= lsz <= 16.0:
                    section_heading_lines.append((l["bbox"][1], l["bbox"][0], ltxt))
                else:
                    non_heading_lines.append((l["bbox"], ltxt, lsz))

            if non_heading_lines:
                raw_text_blocks.append(
                    {
                        "bbox": br,
                        "lines": non_heading_lines,
                        "max_sz": max(x[2] for x in non_heading_lines),
                    }
                )

        # Resolve Chapter / Front Matter opener on this page
        if pdf_page == 2:
            current_chapter = "Front Matter"
            current_section = "Preface"
            sections_on_page = ["Preface"]
        elif pdf_page in (3, 4):
            current_chapter = "Front Matter"
            current_section = "Contents"
            sections_on_page = ["Contents"]
        elif chapter_title_lines:
            chapter_title_lines.sort(key=lambda x: x[0])
            ch_title = " ".join(t for _, t in chapter_title_lines)
            if chapter_num_text:
                current_chapter_num = chapter_num_text.strip()
                prefix = (
                    f"Appendix {current_chapter_num}"
                    if current_chapter_num.isalpha()
                    else f"Chapter {current_chapter_num}"
                )
                current_chapter = f"{prefix}: {ch_title}"
            else:
                current_chapter = ch_title
            current_section = f"{current_chapter} (Introduction)"
            sections_on_page = [current_section]

        # Group section heading lines that share nearly identical y-coordinates
        # (e.g. p.29 "6.1" + "k-Nearest Neighbours") and sort left-to-right within each row.
        section_heading_lines.sort(key=lambda x: x[0])
        grouped_sec_rows: list[list[tuple[float, float, str]]] = []
        for item in section_heading_lines:
            if grouped_sec_rows and abs(item[0] - grouped_sec_rows[-1][0][0]) <= 4.0:
                grouped_sec_rows[-1].append(item)
            else:
                grouped_sec_rows.append([item])
        section_headings: list[tuple[float, str]] = []
        for row in grouped_sec_rows:
            row.sort(key=lambda x: x[1])
            section_headings.append((min(x[0] for x in row), " ".join(x[2] for x in row)))

        # Build unified timeline of events on this page sorted by vertical position y0:
        # ("section", y0, title) | ("callout", y0, rect, color) | ("text", y0, blk)
        events: list[tuple[float, str, object]] = []
        for y, title in section_headings:
            events.append((y, "section", title))
        for rect, color in callout_items:
            events.append((rect.y0, "callout", (rect, color)))

        # Filter text blocks: skip any block inside a callout, table, or figure region
        for blk in raw_text_blocks:
            br: pymupdf.Rect = blk["bbox"]
            center = pymupdf.Point((br.x0 + br.x1) / 2.0, (br.y0 + br.y1) / 2.0)
            if any(cr.contains(center) or (br & cr).get_area() > br.get_area() * 0.4 for cr in callout_rects):
                continue
            if any(tr.contains(center) or (br & tr).get_area() > br.get_area() * 0.4 for tr in table_rects):
                continue
            if any(fr.contains(center) or (br & fr).get_area() > br.get_area() * 0.4 for fr in figure_rects):
                continue
            events.append((br.y0, "text", blk))

        events.sort(key=lambda e: e[0])

        # Process events in strict reading order
        for _, kind, payload in events:
            if kind == "section":
                raw_sec = str(payload).strip()
                if raw_sec == "Exercises" and current_chapter_num:
                    sec_name = f"Chapter {current_chapter_num} Exercises"
                else:
                    sec_name = raw_sec
                current_section = sec_name
                if sec_name not in sections_on_page:
                    sections_on_page.append(sec_name)
                continue

            if kind == "callout":
                rect, color = payload  # type: ignore[misc]
                box_lines = _extract_box_lines(page, rect)
                if not box_lines:
                    continue
                btype, is_cont = _classify_callout(box_lines, color)

                # Merge cross-page continuation with the last callout block
                if is_cont and blocks and blocks[-1].block_type in {
                    "definition",
                    "chapter_summary",
                    "worked_example",
                    "key_idea",
                }:
                    prev = blocks[-1]
                    if prev.block_type == "chapter_summary":
                        _, cont_text = _format_callout_text(box_lines, "chapter_summary")
                        # If continuation starts mid-sentence (no bullet), append to last bullet
                        if cont_text and not cont_text.startswith("•"):
                            first_bullet = cont_text.find("•")
                            if first_bullet != -1:
                                tail = cont_text[:first_bullet].strip()
                                rest = cont_text[first_bullet:].strip()
                                prev.text = f"{prev.text} {tail}\n{rest}".strip()
                            else:
                                prev.text = f"{prev.text} {cont_text}".strip()
                        else:
                            prev.text = f"{prev.text}\n{cont_text}".strip()
                    else:
                        cont_text = _dehyphenate_lines(box_lines)
                        prev.text = f"{prev.text} {cont_text}".strip()
                    prev.end_page = pdf_page
                    continue

                label, text = _format_callout_text(box_lines, btype)
                sec_for_box = current_section
                if btype == "chapter_summary" and current_chapter_num:
                    sec_for_box = f"Chapter {current_chapter_num} Summary"
                    label = sec_for_box
                    if sec_for_box not in sections_on_page:
                        sections_on_page.append(sec_for_box)

                blocks.append(
                    ParsedBlock(
                        pdf_page=pdf_page,
                        end_page=pdf_page,
                        printed_page=printed_page,
                        chapter=current_chapter,
                        section=sec_for_box,
                        block_type=btype,
                        label=label,
                        text=text,
                        bbox=(round(rect.x0, 1), round(rect.y0, 1), round(rect.x1, 1), round(rect.y1, 1)),
                    )
                )

                # If this callout box contains a numbered equation (2.2.1 or 2.3.1),
                # also emit an atomic formula block so equation queries match directly.
                eq_match = EQUATION_NUM_RE.search(text)
                if eq_match and eq_match.group(1) in CANONICAL_EQUATIONS:
                    eq_id = eq_match.group(1)
                    eq_info = CANONICAL_EQUATIONS[eq_id]
                    blocks.append(
                        ParsedBlock(
                            pdf_page=pdf_page,
                            end_page=pdf_page,
                            printed_page=printed_page,
                            chapter=current_chapter,
                            section=sec_for_box,
                            block_type="formula",
                            label=eq_info["label"],
                            text=f"{eq_info['label']} ({eq_info['name']}): {eq_info['formula']}\nContext: {text}",
                            bbox=(round(rect.x0, 1), round(rect.y0, 1), round(rect.x1, 1), round(rect.y1, 1)),
                        )
                    )
                continue

            if kind == "text":
                blk_dict = payload  # type: ignore[assignment]
                br = blk_dict["bbox"]
                text_lines = [t for _, t, _ in blk_dict["lines"]]
                txt = _dehyphenate_lines(text_lines)
                if not txt:
                    continue

                # Detect standalone numbered equations ((3.1.1) on p.15, (4.1.1) on p.20)
                eq_match = EQUATION_NUM_RE.search(txt)
                if eq_match and eq_match.group(1) in CANONICAL_EQUATIONS:
                    eq_id = eq_match.group(1)
                    eq_info = CANONICAL_EQUATIONS[eq_id]
                    blocks.append(
                        ParsedBlock(
                            pdf_page=pdf_page,
                            end_page=pdf_page,
                            printed_page=printed_page,
                            chapter=current_chapter,
                            section=current_section,
                            block_type="formula",
                            label=eq_info["label"],
                            text=f"{eq_info['label']} ({eq_info['name']}): {eq_info['formula']}",
                            bbox=(round(br.x0, 1), round(br.y0, 1), round(br.x1, 1), round(br.y1, 1)),
                        )
                    )
                    continue

                if pdf_page <= 4:
                    btype = "front_matter"
                elif "Exercises" in current_section:
                    btype = "exercises"
                else:
                    btype = "prose"

                blocks.append(
                    ParsedBlock(
                        pdf_page=pdf_page,
                        end_page=pdf_page,
                        printed_page=printed_page,
                        chapter=current_chapter,
                        section=current_section,
                        block_type=btype,
                        label="",
                        text=txt,
                        bbox=(round(br.x0, 1), round(br.y0, 1), round(br.x1, 1), round(br.y1, 1)),
                    )
                )

        page_sections[pdf_page] = sections_on_page

    doc.close()
    return ParsedDocument(
        source_pdf=path.name,
        num_pages=num_pages,
        page_sections=page_sections,
        blocks=blocks,
    )


def main() -> None:
    """Smoke-test the 48-page PDF parser and print summary diagnostics."""
    parsed = parse_pdf()
    from collections import Counter

    type_counts = Counter(b.block_type for b in parsed.blocks)
    pages_covered = sorted({b.pdf_page for b in parsed.blocks})
    print(f"Parsed {parsed.source_pdf}: {parsed.num_pages} pages")
    print(f"Pages with extracted blocks: {len(pages_covered)} / {parsed.num_pages} "
          f"(range {pages_covered[0]}..{pages_covered[-1]})")
    missing_pages = sorted(set(range(1, parsed.num_pages + 1)) - set(pages_covered))
    print(f"Missing pages: {missing_pages}")
    print(f"Block counts by type: {dict(type_counts)}")
    print(f"Total blocks: {len(parsed.blocks)}")

    print("\n--- Numbered Formulas ---")
    for b in parsed.blocks:
        if b.block_type == "formula":
            print(f"  p.{b.pdf_page:2d} | {b.section} | {b.label} | {b.text.splitlines()[0]}")

    print("\n--- Worked Examples ---")
    for b in parsed.blocks:
        if b.block_type == "worked_example":
            print(f"  p.{b.pdf_page:2d} | {b.section} | {b.label}")

    print("\n--- Cross-Page Merged Blocks ---")
    for b in parsed.blocks:
        if b.end_page != b.pdf_page:
            print(f"  p.{b.pdf_page}-{b.end_page} | {b.block_type} | {b.label} | len={len(b.text)}")

    print("\n--- Key Ideas ---")
    for b in parsed.blocks:
        if b.block_type == "key_idea":
            print(f"  p.{b.pdf_page:2d} | {b.section} | {b.text[:90]}...")


if __name__ == "__main__":
    main()
