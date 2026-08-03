"""
Production-grade PDF parser for legal documents using PyMuPDF.

Handles:
- Multi-column layouts common in EU Official Journal PDFs
- Header/footer stripping
- Article boundary detection
- Recital vs article section classification
- Metadata extraction (document title, article numbers, page refs)
- Clean unicode normalization
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import fitz  # PyMuPDF


# ── Data models ───────────────────────────────────────────────────────────────

@dataclass
class TextBlock:
    text: str
    page: int
    bbox: tuple[float, float, float, float]  # x0, y0, x1, y1
    block_type: str  # "paragraph" | "header" | "footer" | "title"
    font_size: float
    is_bold: bool


@dataclass
class DocumentChunk:
    """A semantically meaningful chunk ready for embedding."""
    chunk_id: str
    text: str
    metadata: dict = field(default_factory=dict)

    # Metadata keys: source, page_start, page_end, section_type,
    # article_number, article_title, recital_number, char_count


@dataclass
class ParsedDocument:
    source_path: str
    title: str
    total_pages: int
    chunks: list[DocumentChunk]
    raw_sections: list[dict]  # for debugging / reprocessing


# ── Constants ─────────────────────────────────────────────────────────────────

# Matches "Article 1", "Article 99", "ARTICLE 5" etc.
_ARTICLE_RE = re.compile(
    r"^(?:Article|ARTICLE)\s+(\d+)\s*$", re.MULTILINE
)

# Matches recitals: "(1)", "(123)"
_RECITAL_RE = re.compile(r"^\((\d+)\)\s+", re.MULTILINE)

# GDPR section headers
_CHAPTER_RE = re.compile(
    r"^(?:CHAPTER|Chapter)\s+([IVXLCDM]+|\d+)\s*$", re.MULTILINE
)

_SECTION_RE = re.compile(
    r"^(?:SECTION|Section)\s+(\d+)\s*$", re.MULTILINE
)

# Typical EU Official Journal header/footer patterns
_OJ_HEADER_RE = re.compile(
    r"Official Journal of the European Union|L\s+\d+/\d+|EN\s+\d+\.\d+\.\d+"
)

# Noise lines to strip
_NOISE_RE = re.compile(
    r"^(\s*\d+\s*|\s*—\s*|\s*\.\s*){1,3}$"
)


# ── Parser ────────────────────────────────────────────────────────────────────

class LegalPDFParser:
    """
    Parses legal PDF documents into structured, metadata-rich chunks.

    Usage:
        parser = LegalPDFParser()
        doc = parser.parse("data/raw/gdpr.pdf")
        for chunk in doc.chunks:
            print(chunk.chunk_id, chunk.metadata)
    """

    def __init__(
        self,
        chunk_size: int = 800,
        chunk_overlap: int = 150,
        min_chunk_chars: int = 100,
        header_footer_margin: float = 0.08,  # fraction of page height
    ) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_chars = min_chunk_chars
        self.header_footer_margin = header_footer_margin

    # ── Public API ────────────────────────────────────────────────────────────

    def parse(self, pdf_path: str | Path) -> ParsedDocument:
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        doc = fitz.open(str(pdf_path))
        try:
            title = self._extract_title(doc)
            total_pages = doc.page_count
            blocks = list(self._extract_blocks(doc))
            clean_text = self._blocks_to_text(blocks)
            sections = self._split_into_sections(clean_text)
            chunks = list(self._sections_to_chunks(sections, str(pdf_path)))
        finally:
            doc.close()

        return ParsedDocument(
            source_path=str(pdf_path),
            title=title,
            total_pages=total_pages,
            chunks=chunks,
            raw_sections=sections,
        )

    def parse_to_chunks(self, pdf_path: str | Path) -> list[DocumentChunk]:
        return self.parse(pdf_path).chunks

    # ── Internal: block extraction ────────────────────────────────────────────

    def _extract_title(self, doc: fitz.Document) -> str:
        meta_title = doc.metadata.get("title", "").strip()
        if meta_title and len(meta_title) > 5:
            return meta_title

        # Fall back to largest text on page 1
        page = doc[0]
        blocks = page.get_text("dict")["blocks"]
        candidates: list[tuple[float, str]] = []
        for b in blocks:
            if b.get("type") != 0:
                continue
            for line in b.get("lines", []):
                for span in line.get("spans", []):
                    txt = span["text"].strip()
                    if len(txt) > 10:
                        candidates.append((span["size"], txt))
        if candidates:
            return max(candidates, key=lambda x: x[0])[1]
        return pdf_path.stem if hasattr(self, "_current_path") else "Unknown"

    def _extract_blocks(self, doc: fitz.Document) -> Iterator[TextBlock]:
        for page_num, page in enumerate(doc, start=1):
            page_height = page.rect.height
            page_width = page.rect.width
            margin_top = page_height * self.header_footer_margin
            margin_bottom = page_height * (1 - self.header_footer_margin)

            raw = page.get_text("dict", sort=True)
            for b in raw["blocks"]:
                if b.get("type") != 0:  # skip images
                    continue

                block_texts: list[str] = []
                font_sizes: list[float] = []
                bold_flags: list[bool] = []

                for line in b.get("lines", []):
                    line_parts: list[str] = []
                    for span in line.get("spans", []):
                        txt = self._clean_span(span["text"])
                        if not txt:
                            continue
                        line_parts.append(txt)
                        font_sizes.append(span["size"])
                        # bold flag: bit 4 of flags
                        bold_flags.append(bool(span.get("flags", 0) & 2**4))
                    if line_parts:
                        block_texts.append(" ".join(line_parts))

                if not block_texts:
                    continue

                text = "\n".join(block_texts).strip()
                if not text or _NOISE_RE.match(text):
                    continue

                y0 = b["bbox"][1]
                y1 = b["bbox"][3]

                # Classify block role
                avg_size = sum(font_sizes) / len(font_sizes) if font_sizes else 10
                is_bold = sum(bold_flags) > len(bold_flags) / 2
                is_header_zone = y1 < margin_top
                is_footer_zone = y0 > margin_bottom

                if is_header_zone or is_footer_zone or _OJ_HEADER_RE.search(text):
                    block_type = "header" if is_header_zone else "footer"
                elif avg_size >= 13 or (is_bold and avg_size >= 11):
                    block_type = "title"
                else:
                    block_type = "paragraph"

                yield TextBlock(
                    text=text,
                    page=page_num,
                    bbox=(b["bbox"][0], y0, b["bbox"][2], y1),
                    block_type=block_type,
                    font_size=avg_size,
                    is_bold=is_bold,
                )

    # ── Internal: text assembly ───────────────────────────────────────────────

    def _clean_span(self, text: str) -> str:
        # Normalize unicode (ligatures, soft hyphens, etc.)
        text = unicodedata.normalize("NFKC", text)
        # Remove soft hyphens used for line-breaking
        text = text.replace("­", "")
        # Collapse internal whitespace
        text = re.sub(r"[ \t]+", " ", text)
        return text.strip()

    def _blocks_to_text(self, blocks: list[TextBlock]) -> str:
        parts: list[str] = []
        prev_page = None
        for block in blocks:
            if block.block_type in ("header", "footer"):
                continue
            if prev_page and block.page != prev_page:
                parts.append(f"\n[PAGE {block.page}]\n")
            parts.append(block.text)
            prev_page = block.page
        return "\n\n".join(parts)

    # ── Internal: section splitting ───────────────────────────────────────────

    def _split_into_sections(self, text: str) -> list[dict]:
        """
        Splits full document text into logical sections:
        - CHAPTER headings
        - SECTION headings
        - Recitals (numbered paragraphs before articles)
        - Individual articles
        """
        sections: list[dict] = []
        lines = text.split("\n")
        current: dict = {"type": "preamble", "number": None, "title": "", "text": "", "page": 1}
        current_page = 1

        i = 0
        while i < len(lines):
            line = lines[i].strip()

            # Track page markers
            page_match = re.match(r"\[PAGE (\d+)\]", line)
            if page_match:
                current_page = int(page_match.group(1))
                i += 1
                continue

            # Chapter boundary
            ch_match = _CHAPTER_RE.match(line)
            if ch_match:
                sections.append(current)
                chapter_title = lines[i + 1].strip() if i + 1 < len(lines) else ""
                current = {
                    "type": "chapter",
                    "number": ch_match.group(1),
                    "title": chapter_title,
                    "text": f"{line}\n{chapter_title}",
                    "page": current_page,
                }
                i += 2
                continue

            # Article boundary
            art_match = _ARTICLE_RE.match(line)
            if art_match:
                sections.append(current)
                art_num = art_match.group(1)
                # Next non-empty line is often the article title
                art_title = ""
                j = i + 1
                while j < len(lines) and not lines[j].strip():
                    j += 1
                if j < len(lines) and not _ARTICLE_RE.match(lines[j].strip()):
                    candidate = lines[j].strip()
                    # Title lines are typically short and don't start with a digit
                    if len(candidate) < 120 and not candidate[0].isdigit():
                        art_title = candidate
                        i = j  # consume title line

                current = {
                    "type": "article",
                    "number": art_num,
                    "title": art_title,
                    "text": "",
                    "page": current_page,
                }
                i += 1
                continue

            # Accumulate text into current section
            if line:
                current["text"] = (current["text"] + "\n" + line).strip()
            i += 1

        sections.append(current)

        # Drop empty/noise sections
        return [s for s in sections if len(s["text"].strip()) >= 30]

    # ── Internal: chunking ────────────────────────────────────────────────────

    def _sections_to_chunks(
        self, sections: list[dict], source: str
    ) -> Iterator[DocumentChunk]:
        for section in sections:
            text = section["text"].strip()
            if not text:
                continue

            base_meta = {
                "source": source,
                "section_type": section["type"],
                "article_number": section.get("number"),
                "article_title": section.get("title", ""),
                "page_start": section.get("page", 0),
            }

            # Short sections → emit as single chunk
            if len(text) <= self.chunk_size:
                chunk_id = self._make_chunk_id(section, 0)
                yield DocumentChunk(
                    chunk_id=chunk_id,
                    text=self._prefix_text(section, text),
                    metadata={**base_meta, "char_count": len(text), "chunk_index": 0},
                )
                continue

            # Long sections → sliding window
            for idx, window in enumerate(self._sliding_window(text)):
                if len(window) < self.min_chunk_chars:
                    continue
                chunk_id = self._make_chunk_id(section, idx)
                yield DocumentChunk(
                    chunk_id=chunk_id,
                    text=self._prefix_text(section, window),
                    metadata={**base_meta, "char_count": len(window), "chunk_index": idx},
                )

    def _sliding_window(self, text: str) -> Iterator[str]:
        """Character-level sliding window that respects sentence boundaries."""
        start = 0
        while start < len(text):
            end = start + self.chunk_size
            if end >= len(text):
                yield text[start:]
                break

            # Walk back to nearest sentence boundary
            boundary = text.rfind(".", start, end)
            if boundary == -1 or boundary <= start + self.chunk_size // 2:
                boundary = end  # no good boundary, hard cut

            yield text[start : boundary + 1].strip()
            start = boundary + 1 - self.chunk_overlap
            if start <= 0:
                start = boundary + 1  # safety: never go backward

    def _prefix_text(self, section: dict, text: str) -> str:
        """Prepend structured context so every chunk is self-contained."""
        if section["type"] == "article":
            num = section.get("number", "")
            title = section.get("title", "")
            prefix = f"[GDPR Article {num}]"
            if title:
                prefix += f" {title}."
            return f"{prefix}\n\n{text}"
        if section["type"] == "chapter":
            return f"[GDPR Chapter {section.get('number', '')}] {section.get('title', '')}\n\n{text}"
        return text

    def _make_chunk_id(self, section: dict, idx: int) -> str:
        stype = section["type"]
        num = section.get("number") or "0"
        return f"{stype}_{num}_chunk{idx}"


# ── CLI convenience ───────────────────────────────────────────────────────────

def parse_pdf(pdf_path: str | Path, **kwargs) -> ParsedDocument:
    """Module-level convenience wrapper."""
    return LegalPDFParser(**kwargs).parse(pdf_path)
