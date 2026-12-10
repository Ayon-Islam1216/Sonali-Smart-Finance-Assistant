# Testing & Verification Guide

## Automated Unit & Integration Tests
Run all automated tests from the project root with `.venv` active:
```powershell
python -m pytest -v
```
Covers:
- `tests/test_ingestion.py`: PDF/text cleaning, overlapping chunking, category inference.
- `tests/test_locations.py`: SQLite schema, CSV import, district/type filtering, empty matches.
- `tests/test_safety.py`: Empty-input checks, out-of-scope blocking, intent routing.
- `tests/test_chatbot.py`: End-to-end RAG, safety refusal, and low-relevance fallback.
- `tests/test_cache.py`: Exact/similar cache hits and KB-rebuild invalidation.

## Retrieval & Location Smoke Checks
```powershell
python -m src.retrieval --query "What documents are required for a personal loan?"
python -m src.locations --search "Dhaka"
```
