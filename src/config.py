"""Centralized configuration for local (Ollama) and live cloud (Groq/Gemini) modes."""

import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


def _get_setting(key: str, default: str = "") -> str:
    val = os.getenv(key)
    if val:
        return val
    try:
        import streamlit as st
        if key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass
    return default


ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data"
SOURCES_DIR = DATA_DIR / "sources"
PROCESSED_DIR = DATA_DIR / "processed"
LOCATIONS_DATA_DIR = DATA_DIR / "locations"

STORAGE_DIR = ROOT_DIR / "storage"
CHROMA_DIR = Path(_get_setting("CHROMA_DIR", str(STORAGE_DIR / "chroma")))
SQLITE_DB_PATH = Path(_get_setting("SQLITE_DB_PATH", str(STORAGE_DIR / "locations.db")))
CACHE_DB_PATH = Path(_get_setting("CACHE_DB_PATH", str(STORAGE_DIR / "cache.db")))
CHATS_DB_PATH = Path(_get_setting("CHATS_DB_PATH", str(STORAGE_DIR / "chats.db")))

CHUNKS_FILE = PROCESSED_DIR / "chunks.jsonl"
CHROMA_COLLECTION_NAME = _get_setting("CHROMA_COLLECTION_NAME", "sonali_bank_docs")

# Provider selection: "ollama" | "groq" | "gemini"
LLM_PROVIDER = _get_setting("LLM_PROVIDER", "ollama").lower()

# Local Ollama settings
OLLAMA_MODEL = _get_setting("OLLAMA_MODEL", "qwen2.5:3b")
OLLAMA_VISION_MODEL = _get_setting("OLLAMA_VISION_MODEL", "moondream")
OLLAMA_BASE_URL = _get_setting("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")

# Cloud LLM settings (for fast live deployment)
GROQ_API_KEY = _get_setting("GROQ_API_KEY", "")
GROQ_MODEL = _get_setting("GROQ_MODEL", "openai/gpt-oss-20b")
GROQ_VISION_MODEL = _get_setting("GROQ_VISION_MODEL", "meta-llama/llama-4-scout-17b-16e-instruct")
GEMINI_API_KEY = _get_setting("GEMINI_API_KEY", "")
GEMINI_MODEL = _get_setting("GEMINI_MODEL", "gemini-2.5-flash")

# Embedding & RAG parameters
EMBEDDING_PROVIDER = _get_setting("EMBEDDING_PROVIDER", "default").lower()
EMBEDDING_MODEL = _get_setting("EMBEDDING_MODEL", "nomic-embed-text")
CHUNK_SIZE = int(_get_setting("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(_get_setting("CHUNK_OVERLAP", "150"))
TOP_K = int(_get_setting("TOP_K", "3"))
MAX_DISTANCE = float(_get_setting("MAX_DISTANCE", "1.35"))
CACHE_SIMILARITY_THRESHOLD = float(_get_setting("CACHE_SIMILARITY_THRESHOLD", "0.80"))
