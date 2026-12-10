from pathlib import Path
from src.ingestion import chunk_text, clean_extracted_text, extract_text_file_chunks


def test_clean_extracted_text_removes_page_numbers():
    raw = "Sonali Bank FDR Scheme\nPage 1 of 4\nMinimum deposit BDT 10,000.\n- 2 -"
    cleaned = clean_extracted_text(raw)
    assert "Page 1 of 4" not in cleaned
    assert "- 2 -" not in cleaned
    assert "Minimum deposit BDT 10,000." in cleaned


def test_chunk_text_overlap_preserves_content():
    text = " ".join(f"word{i}" for i in range(120))
    chunks = chunk_text(text, chunk_size=120, overlap=30)
    assert len(chunks) > 1
    assert all(len(c) <= 120 for c in chunks)


def test_extract_text_file_chunks(tmp_path: Path):
    sample = tmp_path / "deposit_info.txt"
    sample.write_text("Sonali Bank Savings Account offers general banking.", encoding="utf-8")
    records = extract_text_file_chunks(sample)
    assert len(records) == 1
    assert records[0]["category"] == "deposit"
    assert records[0]["source_file"] == "deposit_info.txt"
