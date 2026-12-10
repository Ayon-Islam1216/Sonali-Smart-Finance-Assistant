# Sonali Bank PLC — AI Chatbot Prototype

Informational AI chatbot prototype answering general questions about Sonali Bank PLC deposits, loans, banking services (e-Sheba, e-Wallet), and branch/ATM locations—with local SQLite response caching and PDF/image upload support.

## Setup (Windows PowerShell)

1. Activate your virtual environment:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
2. Install dependencies:
   ```powershell
   python -m pip install -r requirements.txt
   ```
3. Copy `.env.example` to `.env` and set your model (`qwen2.5:3b` for fast CPU responses on 16 GB RAM, or `qwen2.5:7b` for higher accuracy):
   ```powershell
   copy .env.example .env
   ```
4. Install and start [Ollama](https://ollama.com/), then pull your text model (and `moondream` if using image uploads):
   ```powershell
   ollama pull qwen2.5:3b
   ollama pull moondream
   ```

## Build Knowledge Base & Locations DB

1. Place approved Sonali Bank PDFs in `data\sources\`.
2. Run document ingestion (Phase 3):
   ```powershell
   python -m src.ingestion
   ```
3. Build ChromaDB vector store (Phase 4):
   ```powershell
   python -m src.retrieval --rebuild
   ```
4. Import verified Branch & ATM CSV into SQLite (Phase 8):
   ```powershell
   python -m src.locations --import-csv data\locations\branches_atms.csv
   ```

## Run the Chatbot & Tests

Run automated tests (Phase 9):
```powershell
python -m pytest -v
```

Launch Streamlit (Phase 7):
```powershell
python -m streamlit run app.py
```
