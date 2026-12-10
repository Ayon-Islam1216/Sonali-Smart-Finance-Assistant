"""Phase 5: Local Ollama LLM connection and grounded prompt execution."""

import json
import urllib.error
import urllib.request
from typing import Dict, List, Optional, Tuple

from src.config import OLLAMA_BASE_URL, OLLAMA_MODEL

SYSTEM_PROMPT = """You are a helpful informational AI assistant for Sonali Bank PLC (prototype).
Follow these rules strictly:
1. Answer ONLY using the provided Context passages below.
2. Do NOT invent or guess interest rates, fees, eligibility rules, required documents, branch hours, or contact numbers.
3. If the Context does not contain enough information to answer the question, state clearly that the information is not available in the approved prototype documents and recommend contacting an official Sonali Bank PLC branch or website.
4. Never promise loan approval, make financial decisions, or claim to access personal customer accounts.
5. Keep your answer clear, concise, and cite the source document name(s) when relevant."""


def check_ollama_health(model: str = OLLAMA_MODEL, base_url: str = OLLAMA_BASE_URL) -> Tuple[bool, str]:
    """Check if Ollama is running and the configured model is pulled."""
    try:
        req = urllib.request.Request(f"{base_url}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=3) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models = [m.get("name", "") for m in data.get("models", [])]
        if any(m == model or m.startswith(f"{model}:") or model.split(":")[0] in m for m in models):
            return True, f"Ollama ready ({model})"
        return False, f"Ollama is running, but model '{model}' is not pulled. Run: ollama pull {model}"
    except (urllib.error.URLError, TimeoutError, OSError):
        return False, f"Ollama server is not reachable at {base_url}. Start Ollama and try again."


def format_context(chunks: List[Dict]) -> str:
    """Format retrieved ChromaDB chunks for the LLM prompt."""
    parts = []
    for i, c in enumerate(chunks, start=1):
        parts.append(
            f"[Source {i}: {c['source_file']} | Page {c['page_number']} | Category: {c['category']}]\n{c['text']}"
        )
    return "\n\n".join(parts)


def generate_grounded_answer(
    question: str,
    context_chunks: List[Dict],
    chat_history: Optional[List[Dict]] = None,
    model: str = OLLAMA_MODEL,
    base_url: str = OLLAMA_BASE_URL,
) -> str:
    """Generate a grounded answer from Ollama using retrieved context chunks."""
    context_block = format_context(context_chunks)
    messages: List[Dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]

    if chat_history:
        for msg in chat_history[-4:]:
            if msg.get("role") in {"user", "assistant"} and msg.get("content"):
                messages.append({"role": msg["role"], "content": msg["content"]})

    user_prompt = (
        f"Context:\n{context_block}\n\n"
        f"User Question: {question}\n\n"
        "Answer based strictly on the Context above:"
    )
    messages.append({"role": "user", "content": user_prompt})

    payload = json.dumps(
        {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": 0.2,
                "num_ctx": 2048,
                "num_predict": 300,
            },
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        f"{base_url}/api/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        result = json.loads(resp.read().decode("utf-8"))

    return result.get("message", {}).get("content", "").strip()
