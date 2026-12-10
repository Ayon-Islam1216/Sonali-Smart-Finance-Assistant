from pathlib import Path
from src.cache import cache_count, clear_cache, get_cached_response, save_cached_response


def test_exact_and_similar_cache_hits(tmp_path: Path):
    db = tmp_path / "cache.db"
    res = {
        "answer": "FDR requires minimum 3 months tenure.",
        "intent": "rag",
        "sources": [{"source_file": "deposit_schemes.pdf", "page_number": 1, "category": "deposit"}],
        "locations": [],
        "status": "ok",
    }
    save_cached_response("What is the FDR tenure?", "all", 10, res, db_path=db)
    assert cache_count(db_path=db) == 1

    exact = get_cached_response("What is the FDR tenure?", "all", 10, db_path=db)
    assert exact is not None and exact["cached"] is True

    similar = get_cached_response("Tell me about FDR tenure", "all", 10, similarity_threshold=0.5, db_path=db)
    assert similar is not None and "3 months" in similar["answer"]

    # Rebuilding KB (kb_count changes) invalidates old cache automatically
    stale = get_cached_response("What is the FDR tenure?", "all", 15, db_path=db)
    assert stale is None

    clear_cache(db_path=db)
    assert cache_count(db_path=db) == 0
