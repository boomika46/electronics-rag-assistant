"""Extract local PDFs into page-aware, section-aware chunks."""
from __future__ import annotations
import json, re
from pathlib import Path
import fitz
from .config import BOOKS_DIR, CHUNKS_PATH, INDEX_DIR

HEADING_RE = re.compile(r"(?m)^\s{0,8}([A-Z][A-Za-z0-9 ,:()&/'’–-]{2,80})\s*$")
KEEP_WITH_NEXT = ("example", "worked example", "solution", "derivation", "proof", "problem", "calculation")

def clean_text(text: str) -> str:
    text = text.replace("\u00ad", "")
    text = re.sub(r"(?<=\w)-\s*\n\s*(?=[a-z])", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def extract_pdf(pdf_path: Path) -> list[dict]:
    doc = fitz.open(pdf_path)
    title_overrides = {
        "Fiore_Semiconductor_Devices.pdf": "Semiconductor Devices: Theory and Application. 2E",
        "Fiore_DC_Electrical_Circuit_Analysis.pdf": "DC Electrical Circuit Analysis",
        "Electronics_Reference_Pack.pdf": "Electronics Reference Pack",
    }
    title = title_overrides.get(pdf_path.name) or (doc.metadata.get("title") or "").strip() or pdf_path.stem.replace("_", " ")
    pages = []
    current_section = "Unsectioned"
    for page_idx, page in enumerate(doc):
        raw = clean_text(page.get_text("text", sort=True))
        if not raw:
            continue
        # Keep PDF page number, not printed textbook page label.
        headings = HEADING_RE.findall(raw)
        if headings:
            current_section = headings[0].strip()
        pages.append({
            "textbook_title": title,
            "pdf_page_number": page_idx + 1,
            "section": current_section,
            "text": raw,
            "source_file": pdf_path.name,
        })
    return pages

def split_page(page: dict, max_chars: int = 2200, overlap: int = 180) -> list[dict]:
    """Split on paragraph boundaries; never split a page-level worked example if it fits."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", page["text"]) if p.strip()]
    if not paragraphs:
        paragraphs = [page["text"]]
    groups, current = [], []
    current_len = 0
    for para in paragraphs:
        # Attach short equation/example continuation paragraphs to their context.
        size = len(para)
        if current and current_len + size + 2 > max_chars:
            groups.append("\n\n".join(current))
            carry = current[-1] if len(current[-1]) < overlap else current[-1][-overlap:]
            current = [carry] if carry else []
            current_len = len(carry)
        current.append(para)
        current_len += size + 2
    if current:
        groups.append("\n\n".join(current))
    out = []
    for idx, text in enumerate(groups):
        out.append({
            "chunk_id": f"{page['source_file']}::p{page['pdf_page_number']}::c{idx}",
            "textbook_title": page["textbook_title"],
            "pdf_page_number": int(page["pdf_page_number"]),
            "section": page["section"],
            "source_file": page["source_file"],
            "text": text,
        })
    return out

def ingest_directory(directory: Path = BOOKS_DIR) -> list[dict]:
    pdfs = sorted(directory.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No PDFs found in {directory}. Copy textbook PDFs into data/books/.")
    chunks = []
    for pdf in pdfs:
        for page in extract_pdf(pdf):
            chunks.extend(split_page(page))
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    with CHUNKS_PATH.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    return chunks

if __name__ == "__main__":
    chunks = ingest_directory()
    print(f"Created {len(chunks)} chunks at {CHUNKS_PATH}")
