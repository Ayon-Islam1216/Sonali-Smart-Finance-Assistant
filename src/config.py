"""Centralized configuration for the Sonali Bank PLC AI Chatbot."""

import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data"
SOURCES_DIR = DATA_DIR / "sources"
PROCESSED_DIR = DATA_DIR / "processed"
LOCATIONS_DATA_DIR = DATA_DIR / "locations"

STORAGE_DIR = ROOT_DIR / "storage"
CHROMA_DIR = Path(os.getenv("CHROMA_DIR", str(STORAGE_DIR / "chroma")))
SQLITE_DB_PATH = Path(os.getenv("SQLITE_DB_PATH", str(STORAGE_DIR / "locations.db")))
CACHE_DB_PATH = Path(os.getenv("CACHE_DB_PATH", str(STORAGE_DIR / "cache.db")))

CHUNKS_FILE = PROCESSED_DIR / "chunks.jsonl"
CHROMA_COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "sonali_bank_docs")

# Local LLM settings (Ollama)
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
OLLAMA_VISION_MODEL = os.getenv("OLLAMA_VISION_MODEL", "moondream")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")

# Embedding settings ("default" uses ChromaDB's built-in embedder; "ollama" uses Ollama embeddings)
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "default").lower()
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")

# Ingestion, retrieval & cache parameters
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
TOP_K = int(os.getenv("TOP_K", "3"))
MAX_DISTANCE = float(os.getenv("MAX_DISTANCE", "1.35"))
CACHE_SIMILARITY_THRESHOLD = float(os.getenv("CACHE_SIMILARITY_THRESHOLD", "0.80"))
