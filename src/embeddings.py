"""Phase 4: Embedding configuration for ChromaDB."""

from chromadb.utils import embedding_functions

from src.config import EMBEDDING_MODEL, EMBEDDING_PROVIDER, OLLAMA_BASE_URL


def get_embedding_function():
    """Return the configured ChromaDB embedding function."""
    if EMBEDDING_PROVIDER == "ollama":
        return embedding_functions.OllamaEmbeddingFunction(
            url=f"{OLLAMA_BASE_URL}/api/embeddings",
            model_name=EMBEDDING_MODEL,
        )
    return embedding_functions.DefaultEmbeddingFunction()
