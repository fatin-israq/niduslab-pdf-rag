"""Vector-figure bounding-box detector, canvas text extractor, and 300-DPI PNG cropper.

All 18 figures in Machine_Learning_Essentials.pdf are canvas-drawn vector graphics
(TikZ diagrams and matplotlib plots; `page.get_images()` returns 0 raster images).
This module detects each figure's vector drawing cluster via `page.get_drawings()`
paired with its `Figure X.Y.Z.` caption, extracts embedded canvas text labels,
and renders crisp 300-DPI cropped PNGs to `backend/data/assets/figures/`.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import pymupdf

from backend.app.config import DATA_DIR, FIGURES_DIR, get_settings
from backend.app.ingestion.pdf_parser import (
    CAPTION_COLOR,
    FIGURE_CAPTION_RE,
    _dehyphenate_lines,
    _detect_callout_boxes,
    _detect_printed_page,
    _detect_table_regions,
)
from backend.app.ingestion.table_extractor import (
    _build_section_lookup,
    _resolve_section,
    _slugify_id,
)


@dataclass
class ExtractedFigure:
    """Metadata, canvas text, and asset reference for a single extracted vector figure."""

    figure_id: str  # e.g. "7.1.1"
    label: str  # e.g. "Figure 7.1.1"
    caption: str
    pdf_page: int
    printed_page: str | None
    chapter: str
    section: str
    canvas_text: list[str]
    asset_filename: str
    asset_path: str
    bbox: tuple[float, float, float, float]

    def to_dict(self) -> dict:
        return asdict(self)


def _find_page_obstacles(
    page: pymupdf.Page,
    pdf_page: int,
    caption_rects: list[pymupdf.Rect],
) -> list[pymupdf.Rect]:
    """Identify non-figure blocks (headings, body prose, callout boxes, tables) on a page."""
    obstacles: list[pymupdf.Rect] = []
    # Top running header obstacle
    obstacles.append(pymupdf.Rect(0.0, 0.0, page.rect.width, 41.0))

    callout_items = _detect_callout_boxes(page, pdf_page)
    callout_rects = [r for r, _ in callout_items]
    table_rects = _detect_table_regions(page)
    obstacles.extend(callout_rects)
    obstacles.extend(table_rects)

    for b in page.get_text("dict")["blocks"]:
        if b["type"] != 0:
            continue
        br = pymupdf.Rect(b["bbox"])
        if br.y1 <= 41.0 or br.y0 >= 675.0:
            continue
        if any(br.intersects(cr) for cr in caption_rects):
            continue
        if any(br.intersects(or_) for or_ in callout_rects + table_rects):
            continue
        spans = [s for l in b["lines"] for s in l["spans"] if s["text"].strip()]
        if not spans:
            continue
        max_sz = max(s["size"] for s in spans)
        # Section/chapter heading or full-width body prose paragraph
        if max_sz >= 13.5 or (9.5 <= max_sz <= 10.6 and br.width >= 260.0):
            obstacles.append(br)

    return obstacles


def extract_all_figures(
    pdf_path: str | Path | None = None,
    save_crops: bool = True,
    dpi: int = 300,
) -> list[ExtractedFigure]:
    """Detect, crop at 300 DPI, and extract canvas text for all 18 vector figures."""
    path = Path(pdf_path) if pdf_path else get_settings().resolved_pdf_path
    if not path.exists():
        raise FileNotFoundError(f"PDF not found at {path}")

    doc = pymupdf.open(str(path))
    timeline = _build_section_lookup(doc)
    # Build lookup from section number prefix (e.g. "3.4", "5.3", "A.1") -> (chapter, section)
    # because LaTeX floats (e.g. Figure 3.4.1 on p.18, Figure 5.3.1 on p.27) may float
    # onto a page after the next section heading has started.
    section_by_num: dict[str, tuple[str, str]] = {}
    for _, _, ch, sec in timeline:
        parts = sec.split(" ", 1)
        if parts and "." in parts[0]:
            section_by_num[parts[0]] = (ch, sec)
    figures: list[ExtractedFigure] = []

    if save_crops:
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        DATA_DIR.mkdir(parents=True, exist_ok=True)

    for pdf_page in range(1, len(doc) + 1):
        page = doc[pdf_page - 1]
        printed_page = _detect_printed_page(page, pdf_page)

        # Find all figure captions on this page
        captions: list[tuple[str, str, pymupdf.Rect]] = []
        for b in page.get_text("dict")["blocks"]:
            if b["type"] != 0:
                continue
            txt = _dehyphenate_lines(
                ["".join(s["text"] for s in l["spans"]) for l in b["lines"]]
            )
            if not txt:
                continue
            fs = b["lines"][0]["spans"][0]
            if fs["color"] == CAPTION_COLOR and round(fs["size"]) == 9:
                m = FIGURE_CAPTION_RE.match(txt)
                if m:
                    captions.append((m.group(1), txt, pymupdf.Rect(b["bbox"])))

        if not captions:
            continue

        captions.sort(key=lambda item: item[2].y0)
        cap_rects = [c[2] for c in captions]
        obstacles = _find_page_obstacles(page, pdf_page, cap_rects)
        callout_rects = [r for r, _ in _detect_callout_boxes(page, pdf_page)]

        for fig_id, caption_text, cap_rect in captions:
            label = f"Figure {fig_id}"
            sec_prefix = ".".join(fig_id.split(".")[:2])
            if sec_prefix in section_by_num:
                chapter, section = section_by_num[sec_prefix]
            else:
                chapter, section = _resolve_section(timeline, pdf_page, cap_rect.y0)

            # Upper vertical boundary is the bottom of the lowest non-figure obstacle
            # that ends above this figure's caption.
            above_obs = [o.y1 for o in obstacles if o.y1 < cap_rect.y0 - 20.0]
            top_limit = max(above_obs) if above_obs else 41.0

            # Collect vector drawings inside (top_limit .. cap_rect.y0)
            fig_rects: list[pymupdf.Rect] = []
            for dr in page.get_drawings():
                r = pymupdf.Rect(dr["rect"])
                if r.y0 < top_limit - 2.0 or r.y1 > cap_rect.y0 + 2.0:
                    continue
                if r.width < 0.3 and r.height < 0.3:
                    continue
                if any(r.intersects(cr) for cr in callout_rects):
                    continue
                # Exclude full-page background rects if any
                if r.width > page.rect.width - 10.0 and r.height > page.rect.height - 10.0:
                    continue
                fig_rects.append(r)

            # Collect embedded figure canvas text blocks inside (top_limit .. cap_rect.y0)
            canvas_text_blocks: list[tuple[float, float, str, pymupdf.Rect]] = []
            for b in page.get_text("dict")["blocks"]:
                if b["type"] != 0:
                    continue
                br = pymupdf.Rect(b["bbox"])
                if br.y0 < top_limit - 1.0 or br.y1 > cap_rect.y0 + 1.0:
                    continue
                if any(br.intersects(o) for o in obstacles):
                    continue
                if br.intersects(cap_rect):
                    continue
                for l in b["lines"]:
                    ltxt = "".join(s["text"] for s in l["spans"]).strip()
                    if ltxt:
                        canvas_text_blocks.append(
                            (l["bbox"][1], l["bbox"][0], ltxt, pymupdf.Rect(l["bbox"]))
                        )

            canvas_text_blocks.sort(key=lambda x: (round(x[0], 1), x[1]))
            canvas_texts = [x[2] for x in canvas_text_blocks]
            all_graphic_rects = fig_rects + [x[3] for x in canvas_text_blocks] + [cap_rect]

            pad = 8.0
            crop_x0 = max(20.0, min(r.x0 for r in all_graphic_rects) - pad)
            crop_y0 = max(top_limit + 1.0, min(r.y0 for r in all_graphic_rects) - pad)
            crop_x1 = min(page.rect.width - 20.0, max(r.x1 for r in all_graphic_rects) + pad)
            crop_y1 = min(page.rect.height - 20.0, cap_rect.y1 + pad)
            crop_rect = pymupdf.Rect(crop_x0, crop_y0, crop_x1, crop_y1)

            asset_filename = f"figure_{_slugify_id(fig_id)}.png"
            asset_rel_path = f"assets/figures/{asset_filename}"

            if save_crops:
                pix = page.get_pixmap(clip=crop_rect, dpi=dpi)
                pix.save(str(FIGURES_DIR / asset_filename))

            figures.append(
                ExtractedFigure(
                    figure_id=fig_id,
                    label=label,
                    caption=caption_text,
                    pdf_page=pdf_page,
                    printed_page=printed_page,
                    chapter=chapter,
                    section=section,
                    canvas_text=canvas_texts,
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

            # Treat this figure's caption as an obstacle for any subsequent figure on the same page
            obstacles.append(cap_rect)

    doc.close()
    return figures


def main() -> None:
    """Extract and crop all 18 vector figures and print diagnostics."""
    figures = extract_all_figures(save_crops=True, dpi=300)
    print(f"Extracted and cropped {len(figures)} vector figures -> backend/data/assets/figures/\n")
    for f in figures:
        preview = " | ".join(f.canvas_text[:8])
        print(
            f"  {f.label:12s} p.{f.pdf_page:2d} | {f.section:42s} | "
            f"bbox={f.bbox} | canvas({len(f.canvas_text)}): {preview[:90]}"
        )


if __name__ == "__main__":
    main()
