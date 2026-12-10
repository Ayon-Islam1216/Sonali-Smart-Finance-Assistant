# End-to-End & Team Workflow

## Build-Time Knowledge Preparation
1. Collect approved public Sonali Bank PLC documents and record them in `docs/source_register.csv`.
2. Save PDFs into `data/sources/` and run `python -m src.ingestion` to generate `data/processed/chunks.jsonl`.
3. Run `python -m src.retrieval --rebuild` to populate ChromaDB.
4. Import verified branch/ATM records via `python -m src.locations --import-csv data/locations/branches_atms.csv`.

## Runtime Request Flow
1. User enters a question (or uploads a PDF/image) in Streamlit (`app.py`).
2. `src/chatbot.py` runs input validation and out-of-scope safety checks.
3. If no file is uploaded, `src/cache.py` checks for an exact or similar cached answer.
4. Location queries search SQLite; banking-information queries retrieve ChromaDB chunks and call Ollama.
5. The UI displays the grounded answer, source citations, and cache indicator.
