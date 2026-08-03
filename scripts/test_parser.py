"""Quick smoke-test for the PDF parser."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ingestion.pdf_parser import LegalPDFParser

PDF = Path("data/raw/gdpr.pdf")

parser = LegalPDFParser(chunk_size=800, chunk_overlap=150)
doc = parser.parse(PDF)

print(f"\n{'='*60}")
print(f"Document : {doc.title}")
print(f"Pages    : {doc.total_pages}")
print(f"Sections : {len(doc.raw_sections)}")
print(f"Chunks   : {len(doc.chunks)}")
print(f"{'='*60}\n")

# Section type breakdown
from collections import Counter
type_counts = Counter(s["type"] for s in doc.raw_sections)
print("Section types:")
for k, v in sorted(type_counts.items()):
    print(f"  {k:<15} {v}")

# Sample chunks
print(f"\n{'─'*60}")
print("Sample chunks:\n")
articles = [c for c in doc.chunks if c.metadata.get("section_type") == "article"]
for chunk in articles[:3]:
    art = chunk.metadata.get("article_number", "?")
    title = chunk.metadata.get("article_title", "")
    chars = chunk.metadata.get("char_count", 0)
    print(f"  [{chunk.chunk_id}]  Article {art} — {title}")
    print(f"  chars={chars}  page={chunk.metadata.get('page_start')}")
    print(f"  preview: {chunk.text[:180].replace(chr(10), ' ')!r}")
    print()

print("Parser OK.")
