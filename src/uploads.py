"""Handle user-uploaded PDFs and images in both local (Ollama) and cloud (Groq/Gemini) modes."""

import base64
import io
import json
import mimetypes
import urllib.error
import urllib.request
from typing import Dict, List

from pypdf import PdfReader

from src.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    GEMINI_API_KEY,
    GEMINI_MODEL,
    GROQ_API_KEY,
    GROQ_VISION_MODEL,
    LLM_PROVIDER,
    OLLAMA_BASE_URL,
    OLLAMA_VISION_MODEL,
)
from src.ingestion import chunk_text, clean_extracted_text


def extract_uploaded_pdf_chunks(
    file_bytes: bytes,
    filename: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
    max_chunks: int = 6,
) -> List[Dict]:
    """Extract text chunks from an uploaded PDF in memory."""
    reader = PdfReader(io.BytesIO(file_bytes))
    chunks: List[Dict] = []
    for page_idx, page in enumerate(reader.pages, start=1):
        cleaned = clean_extracted_text(page.extract_text() or "")
        if not cleaned:
            continue
        for chunk in chunk_text(cleaned, chunk_size, overlap):
            chunks.append(
                {
                    "text": chunk,
                    "source_file": f"{filename} (Uploaded)",
                    "category": "uploaded",
                    "page_number": page_idx,
                    "distance": 0.0,
                }
            )
            if len(chunks) >= max_chunks:
                return chunks
    return chunks


def _guess_mime(filename: str) -> str:
    mime, _ = mimetypes.guess_type(filename)
    return mime or "image/png"


def analyze_uploaded_image(
    file_bytes: bytes,
    filename: str,
    question: str,
    bank_context_chunks: List[Dict],
    model: str = OLLAMA_VISION_MODEL,
    base_url: str = OLLAMA_BASE_URL,
) -> str:
    """Read an uploaded bank image/screenshot using Cloud Vision (Groq/Gemini) or local Ollama."""
    b64_img = base64.b64encode(file_bytes).decode("ascii")
    mime_type = _guess_mime(filename)

    context_text = ""
    if bank_context_chunks:
        snippets = [
            f"[{c['source_file']} p.{c['page_number']}]: {c['text']}"
            for c in bank_context_chunks[:2]
        ]
        context_text = "\n\nApproved Sonali Bank Context:\n" + "\n".join(snippets)

    prompt = (
        f"You are an informational assistant for Sonali Bank PLC. "
        f"Examine the uploaded image ({filename}) and answer the user's question clearly in the "
        f"same language as the question (English or Bangla). "
        f"Use only visible details from the image and any approved Sonali Bank context below; "
        f"do not invent rates or policies.{context_text}\n\nUser Question: {question}"
    )

    if LLM_PROVIDER == "gemini" and GEMINI_API_KEY:
        payload = json.dumps(
            {
                "contents": [
                    {
                        "parts": [
                            {"text": prompt},
                            {"inline_data": {"mime_type": mime_type, "data": b64_img}},
                        ]
                    }
                ]
            }
        ).encode("utf-8")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent?key={GEMINI_API_KEY}"
        req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return data["candidates"][0]["content"]["parts"][0]["text"].strip()
        except Exception as exc:
            return f"Could not analyze image with Gemini Vision: {exc}"

    if LLM_PROVIDER == "groq" and GROQ_API_KEY:
        payload = json.dumps(
            {
                "model": GROQ_VISION_MODEL,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{b64_img}"}},
                        ],
                    }
                ],
                "temperature": 0.2,
                "max_tokens": 512,
            }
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
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return data["choices"][0]["message"]["content"].strip()
        except Exception as exc:
            return f"Could not analyze image with Groq Vision: {exc}"

    payload = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt, "images": [b64_img]}],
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
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            result = json.loads(resp.read().decode("utf-8"))
        return result.get("message", {}).get("content", "").strip()
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return (
                f"Vision model `{model}` is not installed in Ollama yet. "
                f"Run `ollama pull {model}` in PowerShell to enable image reading."
            )
        return f"Vision model error ({exc.code}): {exc.reason}"
    except Exception as exc:
        return f"Could not analyze image with Ollama: {exc}"
