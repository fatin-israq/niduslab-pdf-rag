"""Structure-aware chunker for Machine_Learning_Essentials.pdf.

Combines layout-parsed blocks (from `pdf_parser.py`), structured tables (from
`backend/data/tables.json`), and verified visual figure descriptions (from
`backend/data/figure_descriptions.json`) into retrieval-ready chunks persisted
to `backend/data/chunks.json`.

Guarantees:
1. Atomic blocks (`table`, `figure`, `formula`, `definition`, `worked_example`,
   `key_idea`, `chapter_summary`) are NEVER split in half.
2. Prose (`prose`, `exercises`, `front_matter`) is grouped strictly within
   section boundaries up to ~450 tokens (~1,800 chars) with 1-paragraph overlap.
3. Every chunk carries a contextual header:
   `[Section: <section> | PDF Page: <page> | Type: <type> | Label: <label>]`
   and exact 1-indexed PDF page metadata (`1..48`).
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

from backend.app.config import DATA_DIR, get_settings
from backend.app.ingestion.pdf_parser import ParsedBlock, ParsedDocument, parse_pdf
from backend.app.ingestion.table_extractor import extract_all_tables

SourceType = Literal["text", "table", "figure", "formula"]

ATOMIC_BLOCK_TYPES = frozenset(
    {
        "table",
        "figure",
        "formula",
        "definition",
        "worked_example",
        "key_idea",
        "chapter_summary",
    }
)

PROSE_BLOCK_TYPES = frozenset({"prose", "exercises", "front_matter"})

# ~450 tokens (~4 chars/token) stays crisp inside bge-small-en-v1.5 (512-token limit)
MAX_PROSE_CHARS = 1800
OVERLAP_PARAGRAPHS = 1

_NUMERIC_TICK_RE = re.compile(r"^[−\-+]?\d+(?:\.\d+)?$")
_TABLE_PREFIX_RE = re.compile(
    r"^In\s+Table\s+[0-9A-Z]+\.\d+\.\d+\s*\([^)]+\),\s*",
    re.IGNORECASE,
)
_TOC_DOTS_RE = re.compile(r"(?:\s*\.\s*){3,}")


@dataclass
class Chunk:
    """Single retrieval unit persisted in `backend/data/chunks.json`."""

    chunk_id: str
    section: str
    chapter: str
    page: int  # 1-indexed PDF page (1..48)
    end_page: int  # 1-indexed PDF end page (1..48)
    printed_page: str | None
    type: SourceType  # NidusLab API enum: text | table | figure | formula
    block_type: str  # Granular type: prose | table | figure | formula | definition | worked_example | ...
    label: str  # e.g. "Table A.1.1", "Figure 7.1.1", "Equation (2.2.1)", "Definition 1.1.1", or ""
    is_atomic: bool
    context_header: str
    text: str
    embedding_text: str
    char_count: int
    est_tokens: int
    asset_path: str | None = None
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")
    return slug or "chunk"


def _estimate_tokens(text: str) -> int:
    return max(1, round(len(text) / 4))


def _format_context_header(
    section: str, page: int, block_type: str, label: str
) -> str:
    display_type = "text" if block_type in {"prose", "front_matter"} else block_type
    display_label = label.strip() if label and label.strip() else "none"
    return (
        f"[Section: {section} | PDF Page: {page} | "
        f"Type: {display_type} | Label: {display_label}]"
    )


def _make_chunk(
    *,
    chunk_id: str,
    section: str,
    chapter: str,
    page: int,
    end_page: int,
    printed_page: str | None,
    source_type: SourceType,
    block_type: str,
    label: str,
    is_atomic: bool,
    text: str,
    asset_path: str | None = None,
    metadata: dict | None = None,
) -> Chunk:
    clean_text = text.strip()
    header = _format_context_header(section, page, block_type, label)
    embedding_text = f"{header}\n{clean_text}"
    return Chunk(
        chunk_id=chunk_id,
        section=section,
        chapter=chapter,
        page=page,
        end_page=end_page,
        printed_page=printed_page,
        type=source_type,
        block_type=block_type,
        label=label,
        is_atomic=is_atomic,
        context_header=header,
        text=clean_text,
        embedding_text=embedding_text,
        char_count=len(clean_text),
        est_tokens=_estimate_tokens(embedding_text),
        asset_path=asset_path,
        metadata=metadata or {},
    )


def _build_table_chunks(tables_data: list[dict]) -> list[Chunk]:
    """Create one atomic chunk per extracted table (GFM Markdown + row summaries)."""
    chunks: list[Chunk] = []
    for t in tables_data:
        table_id = str(t["table_id"])
        label = str(t["label"])
        caption = str(t["caption"]).strip()
        markdown = str(t["markdown"]).strip()
        raw_summaries = t.get("row_summaries", [])

        # Strip redundant repeated "In Table X.Y.Z (...), " prefix on individual bullets
        # so the entire table (especially Table A.1.1) fits cleanly inside the 512-token
        # dense embedding window while keeping 100% of every row's natural-language facts.
        compact_bullets: list[str] = []
        for s in raw_summaries:
            cleaned = _TABLE_PREFIX_RE.sub("", str(s).strip())
            if cleaned:
                compact_bullets.append(f"- {cleaned}")

        parts = [caption, "", markdown]
        if compact_bullets:
            parts.extend(["", "Row summaries:", *compact_bullets])
        body = "\n".join(parts)

        page = int(t["pdf_page"])
        chunks.append(
            _make_chunk(
                chunk_id=f"table_{_slugify(table_id)}",
                section=str(t["section"]),
                chapter=str(t["chapter"]),
                page=page,
                end_page=page,
                printed_page=t.get("printed_page"),
                source_type="table",
                block_type="table",
                label=label,
                is_atomic=True,
                text=body,
                asset_path=t.get("asset_path"),
                metadata={
                    "table_id": table_id,
                    "caption": caption,
                    "headers": t.get("headers", []),
                    "row_count": len(t.get("rows", [])),
                    "bbox": t.get("bbox"),
                },
            )
        )
    return chunks


def _clean_canvas_labels(canvas_text: list[str]) -> list[str]:
    """Keep informative figure canvas labels while dropping pure numeric axis ticks."""
    seen: set[str] = set()
    kept: list[str] = []
    for raw in canvas_text:
        tok = raw.strip()
        if not tok or _NUMERIC_TICK_RE.match(tok):
            continue
        # Normalize combining circumflex y (e.g. Figure 3.2.1 "̂y") into standard "ŷ"
        tok_norm = tok.replace("\u0302y", "ŷ").replace("̂y", "ŷ")
        key = tok_norm.lower()
        if key not in seen:
            seen.add(key)
            kept.append(tok_norm)
    return kept


def _build_figure_chunks(figures_data: list[dict]) -> list[Chunk]:
    """Create one atomic chunk per extracted vector figure."""
    chunks: list[Chunk] = []
    for f in figures_data:
        fig_id = str(f["figure_id"])
        label = str(f["label"])
        caption = str(f["caption"]).strip()
        visual_type = str(f.get("visual_type", "")).strip()
        description = str(f.get("description", "")).strip()
        key_facts = [str(k).strip() for k in f.get("key_facts", []) if str(k).strip()]
        canvas_labels = _clean_canvas_labels(f.get("canvas_text", []))

        parts = [caption]
        if visual_type:
            parts.append(f"Visual type: {visual_type}")
        if description:
            parts.extend(["", description])
        if key_facts:
            parts.extend(["", "Key visual facts:", *(f"- {fact}" for fact in key_facts)])
        if canvas_labels:
            parts.extend(["", f"Diagram labels: {', '.join(canvas_labels)}"])

        body = "\n".join(parts)
        page = int(f["pdf_page"])
        chunks.append(
            _make_chunk(
                chunk_id=f"figure_{_slugify(fig_id)}",
                section=str(f["section"]),
                chapter=str(f["chapter"]),
                page=page,
                end_page=page,
                printed_page=f.get("printed_page"),
                source_type="figure",
                block_type="figure",
                label=label,
                is_atomic=True,
                text=body,
                asset_path=f.get("asset_path"),
                metadata={
                    "figure_id": fig_id,
                    "caption": caption,
                    "visual_type": visual_type,
                    "description_source": f.get("description_source", ""),
                    "bbox": f.get("bbox"),
                },
            )
        )
    return chunks


def _build_atomic_text_chunks(blocks: list[ParsedBlock]) -> list[Chunk]:
    """Convert non-prose parsed blocks (formula, definition, worked_example, key_idea, chapter_summary) into atomic chunks."""
    chunks: list[Chunk] = []
    seen_ids: dict[str, int] = defaultdict(int)

    for b in blocks:
        if b.block_type not in ATOMIC_BLOCK_TYPES:
            continue

        source_type: SourceType = "formula" if b.block_type == "formula" else "text"
        if b.label:
            label_slug = _slugify(b.label)
            if label_slug.startswith(f"{b.block_type}_") or label_slug == b.block_type:
                base_id = label_slug
            else:
                base_id = f"{b.block_type}_{label_slug}"
        else:
            base_id = f"{b.block_type}_p{b.pdf_page}_{_slugify(b.section)}"
        seen_ids[base_id] += 1
        chunk_id = (
            base_id if seen_ids[base_id] == 1 else f"{base_id}_{seen_ids[base_id]}"
        )

        chunks.append(
            _make_chunk(
                chunk_id=chunk_id,
                section=b.section,
                chapter=b.chapter,
                page=b.pdf_page,
                end_page=b.end_page,
                printed_page=b.printed_page,
                source_type=source_type,
                block_type=b.block_type,
                label=b.label,
                is_atomic=True,
                text=b.text,
                asset_path=None,
                metadata={
                    "bbox": list(b.bbox),
                },
            )
        )
    return chunks


def _clean_prose_block_text(block: ParsedBlock) -> str:
    """Clean minor formatting artifacts in prose/front_matter (e.g., TOC dot leaders)."""
    text = block.text.strip()
    if block.block_type == "front_matter" and block.section == "Contents":
        text = _TOC_DOTS_RE.sub(" — ", text)
    return text


def _chunk_paragraph_group(
    group_blocks: list[ParsedBlock],
    *,
    max_chars: int = MAX_PROSE_CHARS,
    overlap_paragraphs: int = OVERLAP_PARAGRAPHS,
    id_suffix: str = "",
) -> list[Chunk]:
    """Chunk paragraphs belonging to a single (block_type, chapter, section) with overlap.

    Never crosses a section boundary. Keeps individual paragraphs intact and carries
    1-paragraph overlap whenever a section splits into multiple chunks.
    """
    if not group_blocks:
        return []

    first = group_blocks[0]
    block_type = first.block_type
    chapter = first.chapter
    section = first.section

    paragraphs: list[tuple[ParsedBlock, str]] = []
    for blk in group_blocks:
        cleaned = _clean_prose_block_text(blk)
        if cleaned:
            paragraphs.append((blk, cleaned))

    if not paragraphs:
        return []

    chunks: list[Chunk] = []
    idx = 0
    chunk_num = 0
    n = len(paragraphs)

    while idx < n:
        selected: list[tuple[ParsedBlock, str]] = []
        cur_len = 0
        start_idx = idx

        while idx < n:
            blk, ptxt = paragraphs[idx]
            added_len = len(ptxt) + (2 if selected else 0)
            if selected and (cur_len + added_len) > max_chars:
                break
            selected.append((blk, ptxt))
            cur_len += added_len
            idx += 1

        joined_text = "\n\n".join(ptxt for _, ptxt in selected)
        if block_type == "front_matter" and section == "Contents":
            joined_text = (
                "Table of Contents (note: numbers listed below are printed book page "
                "numbers, which are 4 less than the 1-indexed PDF page number):\n"
                + joined_text
            )

        pages = sorted({blk.pdf_page for blk, _ in selected})
        start_page = pages[0]
        end_page = max(blk.end_page for blk, _ in selected)
        printed_page = selected[0][0].printed_page
        sec_slug = _slugify(section)
        suffix_part = f"_{id_suffix}" if id_suffix else ""
        chunk_id = f"{block_type}_{sec_slug}{suffix_part}_{chunk_num}"

        chunks.append(
            _make_chunk(
                chunk_id=chunk_id,
                section=section,
                chapter=chapter,
                page=start_page,
                end_page=end_page,
                printed_page=printed_page,
                source_type="text",
                block_type=block_type,
                label="",
                is_atomic=False,
                text=joined_text,
                asset_path=None,
                metadata={
                    "pages": pages,
                    "paragraph_count": len(selected),
                    "overlap_from_prev": chunk_num > 0 and overlap_paragraphs > 0,
                },
            )
        )
        chunk_num += 1

        # Apply 1-paragraph overlap if more paragraphs remain and we advanced past overlap
        if idx < n and overlap_paragraphs > 0 and len(selected) > overlap_paragraphs:
            next_idx = idx - overlap_paragraphs
            if next_idx > start_idx:
                idx = next_idx

    return chunks


def _build_prose_chunks(
    blocks: list[ParsedBlock],
    *,
    max_chars: int = MAX_PROSE_CHARS,
    overlap_paragraphs: int = OVERLAP_PARAGRAPHS,
) -> list[Chunk]:
    """Group prose/exercises/front_matter strictly within section boundaries and chunk."""
    # Preserve first-seen document order of groups
    ordered_keys: list[tuple[str, str, str, int | None]] = []
    grouped: dict[tuple[str, str, str, int | None], list[ParsedBlock]] = defaultdict(list)

    for b in blocks:
        if b.block_type not in PROSE_BLOCK_TYPES:
            continue
        # Keep Contents split by PDF page (p. 3 vs p. 4) so page metadata stays exact
        page_key = b.pdf_page if (b.block_type == "front_matter" and b.section == "Contents") else None
        key = (b.block_type, b.chapter, b.section, page_key)
        if key not in grouped:
            ordered_keys.append(key)
        grouped[key].append(b)

    chunks: list[Chunk] = []
    for key in ordered_keys:
        page_key = key[3]
        chunks.extend(
            _chunk_paragraph_group(
                grouped[key],
                max_chars=max_chars,
                overlap_paragraphs=overlap_paragraphs,
                id_suffix=f"p{page_key}" if page_key is not None else "",
            )
        )
    return chunks


def build_chunks(
    *,
    pdf_path: str | Path | None = None,
    tables_json_path: str | Path | None = None,
    figures_json_path: str | Path | None = None,
    output_path: str | Path | None = None,
    save: bool = True,
    max_prose_chars: int = MAX_PROSE_CHARS,
    overlap_paragraphs: int = OVERLAP_PARAGRAPHS,
) -> list[Chunk]:
    """Run full structure-aware chunking and optionally persist `backend/data/chunks.json`."""
    resolved_pdf = Path(pdf_path) if pdf_path else get_settings().resolved_pdf_path
    resolved_tables = Path(tables_json_path) if tables_json_path else (DATA_DIR / "tables.json")
    resolved_figures = (
        Path(figures_json_path) if figures_json_path else (DATA_DIR / "figure_descriptions.json")
    )
    resolved_out = Path(output_path) if output_path else (DATA_DIR / "chunks.json")

    parsed_doc: ParsedDocument = parse_pdf(resolved_pdf)

    if resolved_tables.exists():
        tables_data = json.loads(resolved_tables.read_text(encoding="utf-8"))
    else:
        tables_data = [t.to_dict() for t in extract_all_tables(resolved_pdf, save_artifacts=True)]

    if not resolved_figures.exists():
        raise FileNotFoundError(
            f"Missing verified figure descriptions at {resolved_figures}. "
            "Run backend/scripts/describe_figures.py first."
        )
    figures_data = json.loads(resolved_figures.read_text(encoding="utf-8"))

    prose_chunks = _build_prose_chunks(
        parsed_doc.blocks,
        max_chars=max_prose_chars,
        overlap_paragraphs=overlap_paragraphs,
    )
    atomic_text_chunks = _build_atomic_text_chunks(parsed_doc.blocks)
    table_chunks = _build_table_chunks(tables_data)
    figure_chunks = _build_figure_chunks(figures_data)

    all_chunks = prose_chunks + atomic_text_chunks + table_chunks + figure_chunks

    # Stable document-order sort: by PDF page, then structural priority, then chunk_id
    type_priority = {
        "front_matter": 0,
        "prose": 1,
        "definition": 2,
        "formula": 3,
        "key_idea": 4,
        "worked_example": 5,
        "table": 6,
        "figure": 7,
        "chapter_summary": 8,
        "exercises": 9,
    }
    all_chunks.sort(
        key=lambda c: (c.page, type_priority.get(c.block_type, 99), c.chunk_id)
    )

    validate_chunks(all_chunks)

    if save:
        resolved_out.parent.mkdir(parents=True, exist_ok=True)
        resolved_out.write_text(
            json.dumps([c.to_dict() for c in all_chunks], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    return all_chunks


def validate_chunks(chunks: list[Chunk]) -> None:
    """Assert strict structural invariants on the generated chunk corpus."""
    if not chunks:
        raise ValueError("Chunk list is empty.")

    seen_ids: set[str] = set()
    table_labels: list[str] = []
    figure_labels: list[str] = []
    worked_labels: list[str] = []
    formula_labels: list[str] = []
    definition_labels: list[str] = []

    for c in chunks:
        if c.chunk_id in seen_ids:
            raise ValueError(f"Duplicate chunk_id detected: {c.chunk_id}")
        seen_ids.add(c.chunk_id)

        if not (1 <= c.page <= 48) or not (c.page <= c.end_page <= 48):
            raise ValueError(
                f"Chunk {c.chunk_id} has invalid PDF page range: {c.page}..{c.end_page}"
            )
        if c.type not in {"text", "table", "figure", "formula"}:
            raise ValueError(f"Chunk {c.chunk_id} has invalid API source type: {c.type}")
        if not c.section.strip():
            raise ValueError(f"Chunk {c.chunk_id} is missing section metadata.")
        if not c.context_header.startswith("[Section: ") or not c.embedding_text.startswith(
            c.context_header
        ):
            raise ValueError(f"Chunk {c.chunk_id} is missing valid contextual header.")
        if not c.text.strip():
            raise ValueError(f"Chunk {c.chunk_id} has empty text.")

        if c.block_type in ATOMIC_BLOCK_TYPES and not c.is_atomic:
            raise ValueError(f"Atomic block {c.chunk_id} ({c.block_type}) marked non-atomic.")

        if c.block_type == "table":
            table_labels.append(c.label)
        elif c.block_type == "figure":
            figure_labels.append(c.label)
        elif c.block_type == "worked_example":
            worked_labels.append(c.label)
        elif c.block_type == "formula":
            formula_labels.append(c.label)
        elif c.block_type == "definition":
            definition_labels.append(c.label)

    # Zero split tables, figures, worked examples, formulas, or definitions
    if len(table_labels) != 15 or len(set(table_labels)) != 15:
        raise ValueError(
            f"Expected 15 atomic tables with zero splits, got {len(table_labels)} "
            f"({len(set(table_labels))} unique)."
        )
    if len(figure_labels) != 18 or len(set(figure_labels)) != 18:
        raise ValueError(
            f"Expected 18 atomic figures with zero splits, got {len(figure_labels)} "
            f"({len(set(figure_labels))} unique)."
        )
    if len(worked_labels) != 10 or len(set(worked_labels)) != 10:
        raise ValueError(
            f"Expected 10 atomic worked examples with zero splits, got {len(worked_labels)} "
            f"({len(set(worked_labels))} unique)."
        )
    if len(formula_labels) != 4 or len(set(formula_labels)) != 4:
        raise ValueError(
            f"Expected 4 atomic formulas with zero splits, got {len(formula_labels)} "
            f"({len(set(formula_labels))} unique)."
        )
    if len(definition_labels) != 49 or len(set(definition_labels)) != 49:
        raise ValueError(
            f"Expected 49 atomic definitions with zero splits, got {len(definition_labels)} "
            f"({len(set(definition_labels))} unique)."
        )


def load_chunks(path: str | Path | None = None) -> list[Chunk]:
    """Load persisted chunks from `backend/data/chunks.json`."""
    resolved = Path(path) if path else (DATA_DIR / "chunks.json")
    raw = json.loads(resolved.read_text(encoding="utf-8"))
    return [Chunk(**item) for item in raw]


def main() -> None:
    """Build chunks.json and print structural verification diagnostics."""
    from collections import Counter

    chunks = build_chunks(save=True)
    by_block_type = Counter(c.block_type for c in chunks)
    by_api_type = Counter(c.type for c in chunks)
    pages_covered = sorted({p for c in chunks for p in range(c.page, c.end_page + 1)})
    prose_chunks = [c for c in chunks if c.block_type == "prose"]
    overlapped = [c for c in prose_chunks if c.metadata.get("overlap_from_prev")]

    print(f"Generated {len(chunks)} chunks -> backend/data/chunks.json")
    print(f"PDF pages covered: {len(pages_covered)}/48 (range {pages_covered[0]}..{pages_covered[-1]})")
    print(f"By API type:   {dict(by_api_type)}")
    print(f"By block type: {dict(by_block_type)}")
    print(
        f"Prose chunks: {len(prose_chunks)} "
        f"(min={min(c.char_count for c in prose_chunks)} chars, "
        f"max={max(c.char_count for c in prose_chunks)} chars, "
        f"overlapped={len(overlapped)})"
    )
    print("Atomic integrity verified: 15 tables, 18 figures, 10 worked examples, 49 definitions, 4 formulas — 0 splits.")


if __name__ == "__main__":
    main()
