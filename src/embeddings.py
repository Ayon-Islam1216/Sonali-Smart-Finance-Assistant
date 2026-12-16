"""Phase 4: Embedding configuration for ChromaDB with resilient pure-Python fallback."""

import hashlib
import math
import re
from typing import List

try:
    from chromadb.api.types import Documents, EmbeddingFunction, Embeddings
except Exception:
    Documents = List[str]
    Embeddings = List[List[float]]

    class EmbeddingFunction:
        pass

from chromadb.utils import embedding_functions

from src.config import EMBEDDING_MODEL, EMBEDDING_PROVIDER, OLLAMA_BASE_URL


class HashingTextEmbeddingFunction(EmbeddingFunction):
    """Zero-dependency 384-dim L2-normalized word + bigram embedding fallback."""

    def __init__(self, dim: int = 384):
        self.dim = dim

    def _embed_one(self, text: str) -> List[float]:
        vec = [0.0] * self.dim
        tokens = re.findall(r"[\w\u0980-\u09FF]+", (text or "").lower())
        if not tokens:
            vec[0] = 1.0
            return vec

        features = list(tokens)
        for i in range(len(tokens) - 1):
            features.append(f"{tokens[i]}_{tokens[i + 1]}")

        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            h = int.from_bytes(digest, "little")
            idx = h % self.dim
            sign = 1.0 if ((h >> 1) & 1) == 0 else -1.0
            vec[idx] += sign

        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def __call__(self, input: Documents) -> Embeddings:
        return [self._embed_one(doc) for doc in input]


_CACHED_EMBED_FN = None


def get_embedding_function():
    """Return the configured ChromaDB embedding function, falling back safely if ONNX/tokenizers fails."""
    global _CACHED_EMBED_FN
    if _CACHED_EMBED_FN is not None:
        return _CACHED_EMBED_FN

    if EMBEDDING_PROVIDER == "ollama":
        _CACHED_EMBED_FN = embedding_functions.OllamaEmbeddingFunction(
            url=f"{OLLAMA_BASE_URL}/api/embeddings",
            model_name=EMBEDDING_MODEL,
        )
        return _CACHED_EMBED_FN

    try:
        fn = embedding_functions.DefaultEmbeddingFunction()
        # Probe once to catch tokenizers/onnxruntime incompatibilities immediately
        fn(["sonali bank probe"])
        _CACHED_EMBED_FN = fn
    except Exception:
        _CACHED_EMBED_FN = HashingTextEmbeddingFunction(dim=384)

    return _CACHED_EMBED_FN
