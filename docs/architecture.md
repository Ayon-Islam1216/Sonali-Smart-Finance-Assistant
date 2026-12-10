# System Architecture — Sonali Bank PLC AI Chatbot

## Overview
The prototype is a local, privacy-preserving informational assistant built in Python and Streamlit. It routes incoming user questions across two grounded data paths and a local response cache:

1. **Safety & Intent Router (`src/safety.py`):**
   - Validates non-empty input.
   - Blocks out-of-scope requests (personal account balances, transactions, PINs/OTPs, loan approvals).
   - Routes location queries (`branch`, `atm`, `district`, `address`) to SQLite and informational queries to ChromaDB + Ollama.
2. **Response Cache (`src/cache.py`):**
   - Stores verified answers in `storage/cache.db`.
   - Returns instant responses for exact or high-similarity repeat queries and invalidates automatically when `kb_count` changes.
3. **Document RAG Pipeline (`src/ingestion.py`, `src/embeddings.py`, `src/retrieval.py`, `src/llm.py`):**
   - Extracts and cleans text from approved PDFs in `data/sources/` using `pypdf`.
   - Indexes overlapping chunks with source/page metadata into ChromaDB (`storage/chroma/`).
   - Retrieves top-k passages and prompts a local Ollama model (`qwen2.5:3b` or `qwen2.5:7b`) with strict anti-hallucination rules.
4. **Uploaded Document / Image Handler (`src/uploads.py`):**
   - Extracts text from user-uploaded PDFs in memory or reads uploaded screenshots/images via Ollama vision (`moondream`).
5. **Branch & ATM Locator (`src/locations.py`):**
   - Queries structured branch and ATM records stored in SQLite (`storage/locations.db`).
