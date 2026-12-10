"""Phase 3: PDF text extraction, cleaning, and overlapping chunk generation."""

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List

from pypdf import PdfReader

from src.config import CHUNK_OVERLAP, CHUNK_SIZE, CHUNKS_FILE, SOURCES_DIR

CATEGORY_KEYWORDS = {
    "deposit": ["deposit", "savings", "fdr", "dps", "account", "scheme"],
    "loan": ["loan", "credit", "sme", "personal_loan", "home_loan", "agri"],
    "services": ["sheba", "esheba", "e-sheba", "wallet", "ewallet", "e-wallet", "service", "card", "remittance"],
}


def infer_category(file_path: Path) -> str:
    """Infer document category from parent folder name or filename."""
    parts = [p.lower() for p in file_path.parts]
    name = file_path.stem.lower()
    for category, keywords in CATEGORY_KEYWORDS.items():
        if any(kw in parts or kw in name for kw in keywords):
            return category
    return "general"


def clean_extracted_text(text: str) -> str:
    """Clean extraction noise while preserving numbers, rates, and eligibility terms."""
    if not text:
        return ""
    lines = []
    for raw_line in text.splitlines():
        line = re.sub(r"[ \t]+", " ", raw_line).strip()
        if not line:
            continue
        if re.fullmatch(r"(page\s*\d+(\s*of\s*\d+)?|-\s*\d+\s*-|\d+)", line, re.IGNORECASE):
            continue
        lines.append(line)
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """Split text into overlapping chunks without cutting words abruptly."""
    if not text:
        return []
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks: List[str] = []
    start = 0
    length = len(text)

    while start < length:
        end = min(start + chunk_size, length)
        if end < length:
            split_pos = max(text.rfind("\n", start + chunk_size // 2, end), text.rfind(" ", start + chunk_size // 2, end))
            if split_pos > start:
                end = split_pos
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= length:
            break
        start = max(end - overlap, start + 1)

    return chunks


def extract_pdf_chunks(pdf_path: Path, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[Dict]:
    """Extract and chunk text from a single PDF file with page and source metadata."""
    reader = PdfReader(str(pdf_path))
    category = infer_category(pdf_path)
    records: List[Dict] = []

    for page_idx, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        cleaned = clean_extracted_text(raw_text)
        if not cleaned:
            continue
        for chunk_idx, chunk in enumerate(chunk_text(cleaned, chunk_size, overlap)):
            records.append(
                {
                    "id": f"{pdf_path.stem}_p{page_idx}_c{chunk_idx}",
                    "text": chunk,
                    "source_file": pdf_path.name,
                    "category": category,
                    "page_number": page_idx,
                    "chunk_index": chunk_idx,
                }
            )
    return records


def extract_text_file_chunks(txt_path: Path, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[Dict]:
    """Extract and chunk text from a .txt or .md file (useful for verified text sources)."""
    raw_text = txt_path.read_text(encoding="utf-8", errors="replace")
    cleaned = clean_extracted_text(raw_text)
    category = infer_category(txt_path)
    records: List[Dict] = []
    for chunk_idx, chunk in enumerate(chunk_text(cleaned, chunk_size, overlap)):
        records.append(
            {
                "id": f"{txt_path.stem}_p1_c{chunk_idx}",
                "text": chunk,
                "source_file": txt_path.name,
                "category": category,
                "page_number": 1,
                "chunk_index": chunk_idx,
            }
        )
    return records


def run_ingestion(
    sources_dir: Path = SOURCES_DIR,
    output_file: Path = CHUNKS_FILE,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> int:
    """Process all approved PDF/TXT/MD files in sources_dir and write JSONL chunks."""
    if not sources_dir.exists():
        raise FileNotFoundError(f"Sources directory not found: {sources_dir}")

    output_file.parent.mkdir(parents=True, exist_ok=True)
    all_records: List[Dict] = []

    for path in sorted(sources_dir.rglob("*")):
        if not path.is_file():
            continue
        ext = path.suffix.lower()
        if ext == ".pdf":
            all_records.extend(extract_pdf_chunks(path, chunk_size, overlap))
        elif ext in {".txt", ".md"} and path.name.lower() != "readme.md":
            all_records.extend(extract_text_file_chunks(path, chunk_size, overlap))

    with output_file.open("w", encoding="utf-8") as f:
        for rec in all_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return len(all_records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest Sonali Bank source documents into chunks.")
    parser.add_argument("--sources", type=Path, default=SOURCES_DIR)
    parser.add_argument("--output", type=Path, default=CHUNKS_FILE)
    args = parser.parse_args()

    count = run_ingestion(args.sources, args.output)
    print(f"Ingestion complete: wrote {count} chunks to {args.output}")
