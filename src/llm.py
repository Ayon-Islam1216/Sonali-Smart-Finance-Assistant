"""LLM integration supporting local Ollama and fast cloud APIs (Groq/Gemini) with true streaming."""

import json
import urllib.error
import urllib.request
from typing import Dict, Iterator, List, Optional, Tuple

from src.config import (
    GEMINI_API_KEY,
    GEMINI_MODEL,
    GROQ_API_KEY,
    GROQ_MODEL,
    LLM_PROVIDER,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
)

SYSTEM_PROMPT = """You are a helpful informational AI assistant for Sonali Bank PLC (prototype).
Follow these rules strictly:
1. Answer ONLY using the provided Context passages below.
2. Do NOT invent or guess interest rates, fees, eligibility rules, required documents, branch hours, or contact numbers.
3. If the Context covers only part of the question (e.g., e-Wallet but not e-Sheba), answer the covered part clearly first using the Context, then note which part is missing and recommend contacting an official Sonali Bank PLC branch or website.
4. Never promise loan approval, make financial decisions, or claim to access personal customer accounts.
5. Keep your answer clear, concise, and cite the source document name(s) when relevant.
6. Reply in the same language as the user's question (English or Bangla / বাংলা), using only the verified facts from the Context."""


def check_ollama_health(model: str = OLLAMA_MODEL, base_url: str = OLLAMA_BASE_URL) -> Tuple[bool, str]:
    """Check readiness for the active LLM provider."""
    if LLM_PROVIDER == "groq":
        if GROQ_API_KEY:
            return True, f"Groq Cloud ready ({GROQ_MODEL})"
        return False, "GROQ_API_KEY is missing in .env or Streamlit Secrets."
    if LLM_PROVIDER == "gemini":
        if GEMINI_API_KEY:
            return True, f"Gemini Cloud ready ({GEMINI_MODEL})"
        return False, "GEMINI_API_KEY is missing in .env or Streamlit Secrets."

    try:
        req = urllib.request.Request(f"{base_url}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=3) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models = [m.get("name", "") for m in data.get("models", [])]
        if any(m == model or m.startswith(f"{model}:") or model.split(":")[0] in m for m in models):
            return True, f"Ollama ready ({model})"
        return False, f"Ollama running, but '{model}' not pulled. Run: ollama pull {model}"
    except (urllib.error.URLError, TimeoutError, OSError):
        return False, f"Ollama server not reachable at {base_url}."


def format_context(chunks: List[Dict]) -> str:
    parts = []
    for i, c in enumerate(chunks, start=1):
        parts.append(
            f"[Source {i}: {c['source_file']} | Page {c['page_number']} | Category: {c['category']}]\n{c['text']}"
        )
    return "\n\n".join(parts)


def _build_messages(question: str, context_chunks: List[Dict], chat_history: Optional[List[Dict]]) -> List[Dict[str, str]]:
    context_block = format_context(context_chunks)
    messages: List[Dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    if chat_history:
        for msg in chat_history[-4:]:
            if msg.get("role") in {"user", "assistant"} and msg.get("content"):
                messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append(
        {
            "role": "user",
            "content": f"Context:\n{context_block}\n\nUser Question: {question}\n\nAnswer based strictly on the Context above:",
        }
    )
    return messages


def generate_grounded_answer(
    question: str,
    context_chunks: List[Dict],
    chat_history: Optional[List[Dict]] = None,
    model: str = OLLAMA_MODEL,
    base_url: str = OLLAMA_BASE_URL,
) -> str:
    """Generate a grounded answer using the configured LLM provider."""
    messages = _build_messages(question, context_chunks, chat_history)

    if LLM_PROVIDER == "groq":
        payload = json.dumps(
            {"model": GROQ_MODEL, "messages": messages, "temperature": 0.2, "max_tokens": 512}
        ).encode("utf-8")
        req = urllib.request.Request(
            "https://api.groq.com/openai/v1/chat/completions",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {GROQ_API_KEY}",
                "User-Agent": "SonaliSmartFinanceAssistant/1.0",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"].strip()

    if LLM_PROVIDER == "gemini":
        prompt_text = "\n\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages)
        payload = json.dumps({"contents": [{"parts": [{"text": prompt_text}]}]}).encode("utf-8")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent?key={GEMINI_API_KEY}"
        req = urllib.request.Request(
            url, data=payload, headers={"Content-Type": "application/json"}, method="POST"
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["candidates"][0]["content"]["parts"][0]["text"].strip()

    payload = json.dumps(
        {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0.2, "num_ctx": 2048, "num_predict": 300},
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


def stream_grounded_answer(
    question: str,
    context_chunks: List[Dict],
    chat_history: Optional[List[Dict]] = None,
    model: str = OLLAMA_MODEL,
    base_url: str = OLLAMA_BASE_URL,
) -> Iterator[str]:
    """Stream tokens live for Groq, Gemini, and Ollama."""
    messages = _build_messages(question, context_chunks, chat_history)

    if LLM_PROVIDER == "groq":
        payload = json.dumps(
            {"model": GROQ_MODEL, "messages": messages, "temperature": 0.2, "max_tokens": 512, "stream": True}
        ).encode("utf-8")
        req = urllib.request.Request(
            "https://api.groq.com/openai/v1/chat/completions",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {GROQ_API_KEY}",
                "User-Agent": "SonaliSmartFinanceAssistant/1.0",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                    delta = chunk["choices"][0].get("delta", {}).get("content", "")
                    if delta:
                        yield delta
                except Exception:
                    continue
        return

    if LLM_PROVIDER == "gemini":
        prompt_text = "\n\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages)
        payload = json.dumps({"contents": [{"parts": [{"text": prompt_text}]}]}).encode("utf-8")
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{GEMINI_MODEL}:streamGenerateContent?alt=sse&key={GEMINI_API_KEY}"
        )
        req = urllib.request.Request(
            url, data=payload, headers={"Content-Type": "application/json"}, method="POST"
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                try:
                    chunk = json.loads(data_str)
                    parts = chunk.get("candidates", [{}])[0].get("content", {}).get("parts", [])
                    for p in parts:
                        if p.get("text"):
                            yield p["text"]
                except Exception:
                    continue
        return

    payload = json.dumps(
        {
            "model": model,
            "messages": messages,
            "stream": True,
            "options": {"temperature": 0.2, "num_ctx": 2048, "num_predict": 300},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/api/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8").strip()
            if not line:
                continue
            chunk = json.loads(line)
            token = chunk.get("message", {}).get("content", "")
            if token:
                yield token
            if chunk.get("done"):
                break
