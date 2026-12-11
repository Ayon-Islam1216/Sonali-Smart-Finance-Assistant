"""Phase 6: Main chatbot orchestrator with streaming prep, cache, uploads, SQLite locations, and RAG."""

from pathlib import Path
from typing import Dict, List, Optional

from src.cache import get_cached_response, save_cached_response
from src.config import MAX_DISTANCE, TOP_K
from src.llm import check_ollama_health, generate_grounded_answer
from src.locations import locations_count, search_locations
from src.retrieval import collection_count, retrieve_chunks
from src.safety import check_out_of_scope, classify_intent, match_small_talk, validate_input
from src.uploads import analyze_uploaded_image, extract_uploaded_pdf_chunks


def format_location_answer(records: List[Dict], query: str) -> str:
    """Format verified SQLite branch/ATM records without inventing extra fields."""
    if not records:
        return (
            "No matching Sonali Bank branch or ATM records were found in the current prototype dataset. "
            "Try searching by district name (e.g., Dhaka, Chattogram) or check official Sonali Bank channels."
        )

    lines = [f"Found **{len(records)}** matching location record(s):"]
    has_sample = any(r.get("is_sample") for r in records)
    for r in records:
        tag = "Branch" if r["location_type"] == "branch" else "ATM"
        parts = [f"**{r['name']}** ({tag}) — {r['address']}, {r['district']}"]
        if r.get("routing_number"):
            parts.append(f"Routing: `{r['routing_number']}`")
        if r.get("service_hours"):
            parts.append(f"Hours: {r['service_hours']}")
        lines.append("- " + " | ".join(parts))

    if has_sample:
        lines.append("\n*Note: Records marked from the sample dataset are for prototype testing only; replace with verified Sonali Bank CSV data before final demo.*")
    return "\n".join(lines)


def suggest_followups(question: str, intent: str) -> List[str]:
    """Return 3 relevant clickable follow-up prompts based on topic."""
    q = question.lower()
    if intent == "location" or any(w in q for w in ("branch", "atm", "dhaka", "chattogram", "routing")):
        return [
            "Show ATMs in Dhaka",
            "Find branches in Chattogram",
            "What is Sonali e-Sheba?",
        ]
    if any(w in q for w in ("loan", "nano", "sme", "credit", "লোন", "ঋণ")):
        return [
            "What documents are required for a personal loan?",
            "Tell me about Digital Nano Loan",
            "What are the SME loan limits?",
        ]
    if any(w in q for w in ("deposit", "savings", "fdr", "dps", "account", "ডিপোজিট", "সেভিংস")):
        return [
            "What documents are needed to open a savings account?",
            "Tell me about FDR and DPS schemes",
            "Can I open an account using Sonali e-Sheba?",
        ]
    if any(w in q for w in ("esheba", "e-sheba", "ewallet", "e-wallet", "digital")):
        return [
            "How do I open an account on Sonali e-Sheba?",
            "What services are on Sonali e-Wallet?",
            "Find Sonali Bank branches in Dhaka",
        ]
    return [
        "What documents are needed to open a savings account?",
        "What documents are required for a personal loan?",
        "Find Sonali Bank branches in Dhaka",
    ]


def prepare_turn(
    question: str,
    category_filter: Optional[str] = None,
    uploaded_file_bytes: Optional[bytes] = None,
    uploaded_filename: Optional[str] = None,
) -> Dict:
    """Resolve fast paths (validation, guardrails, small talk, cache, locations, uploads) or return RAG chunks for streaming."""
    valid, err_msg = validate_input(question)
    if not valid:
        return {"mode": "final", "result": {"answer": err_msg, "intent": "validation", "sources": [], "locations": [], "status": "invalid", "cached": False}}

    blocked_msg = check_out_of_scope(question)
    if blocked_msg:
        return {"mode": "final", "result": {"answer": blocked_msg, "intent": "out_of_scope", "sources": [], "locations": [], "status": "out_of_scope", "cached": False}}

    if not uploaded_file_bytes:
        small_talk_reply = match_small_talk(question)
        if small_talk_reply:
            return {"mode": "final", "result": {"answer": small_talk_reply, "intent": "small_talk", "sources": [], "locations": [], "status": "ok", "cached": False}}

    kb_count = collection_count()

    if uploaded_file_bytes and uploaded_filename:
        ext = Path(uploaded_filename).suffix.lower()
        bank_chunks = retrieve_chunks(question, top_k=2, category=category_filter) if kb_count > 0 else []
        relevant_bank = [c for c in bank_chunks if c["distance"] <= MAX_DISTANCE]

        if ext in {".png", ".jpg", ".jpeg", ".webp"}:
            answer = analyze_uploaded_image(uploaded_file_bytes, uploaded_filename, question, relevant_bank)
            return {
                "mode": "final",
                "result": {
                    "answer": answer,
                    "intent": "upload_image",
                    "sources": relevant_bank,
                    "locations": [],
                    "status": "ok",
                    "cached": False,
                },
            }

        if ext == ".pdf":
            pdf_chunks = extract_uploaded_pdf_chunks(uploaded_file_bytes, uploaded_filename)
            if not pdf_chunks:
                return {
                    "mode": "final",
                    "result": {
                        "answer": f"Could not extract readable text from `{uploaded_filename}`. If it is a scanned image, upload it as a PNG/JPG instead.",
                        "intent": "upload_pdf",
                        "sources": [],
                        "locations": [],
                        "status": "no_context",
                        "cached": False,
                    },
                }
            combined = pdf_chunks + relevant_bank
            ok, health_msg = check_ollama_health()
            if not ok:
                return {"mode": "final", "result": {"answer": f"Language model unavailable: {health_msg}", "intent": "upload_pdf", "sources": combined, "locations": [], "status": "llm_error", "cached": False}}
            return {"mode": "stream", "chunks": combined, "intent": "upload_pdf", "kb_count": kb_count, "cacheable": False}

    cached = get_cached_response(question, category_filter, kb_count)
    if cached:
        return {"mode": "final", "result": cached}

    intent = classify_intent(question, category_filter=category_filter)
    if intent == "location":
        if locations_count() == 0:
            return {
                "mode": "final",
                "result": {
                    "answer": "The Branch & ATM database is currently empty. Import a CSV first (`python -m src.locations --import-csv data/locations/sample_branches_atms.csv`).",
                    "intent": "location",
                    "sources": [],
                    "locations": [],
                    "status": "no_data",
                    "cached": False,
                },
            }
        records = search_locations(question)
        result = {
            "answer": format_location_answer(records, question),
            "intent": "location",
            "sources": [],
            "locations": records,
            "status": "ok" if records else "no_match",
            "cached": False,
        }
        if records:
            save_cached_response(question, category_filter, kb_count, result)
        return {"mode": "final", "result": result}

    if kb_count == 0:
        return {
            "mode": "final",
            "result": {
                "answer": "The document knowledge base is not built yet. Add approved PDFs to `data/sources/` and run `python -m src.ingestion` followed by `python -m src.retrieval --rebuild`.",
                "intent": "rag",
                "sources": [],
                "locations": [],
                "status": "no_data",
                "cached": False,
            },
        }

    chunks = retrieve_chunks(question, top_k=TOP_K, category=category_filter)
    relevant_chunks = [c for c in chunks if c["distance"] <= MAX_DISTANCE]
    if not relevant_chunks:
        return {
            "mode": "final",
            "result": {
                "answer": (
                    "I could not find relevant information in the approved Sonali Bank prototype documents to answer that question. "
                    "Please rephrase or consult an official Sonali Bank PLC branch or website."
                ),
                "intent": "rag",
                "sources": [],
                "locations": [],
                "status": "no_context",
                "cached": False,
            },
        }

    ok, health_msg = check_ollama_health()
    if not ok:
        return {
            "mode": "final",
            "result": {
                "answer": f"Language model unavailable: {health_msg}",
                "intent": "rag",
                "sources": relevant_chunks,
                "locations": [],
                "status": "llm_error",
                "cached": False,
            },
        }

    return {"mode": "stream", "chunks": relevant_chunks, "intent": "rag", "kb_count": kb_count, "cacheable": True}


def answer_question(
    question: str,
    category_filter: Optional[str] = None,
    chat_history: Optional[List[Dict]] = None,
    uploaded_file_bytes: Optional[bytes] = None,
    uploaded_filename: Optional[str] = None,
) -> Dict:
    """Process a user question end-to-end (non-streaming helper for CLI & tests)."""
    prep = prepare_turn(
        question=question,
        category_filter=category_filter,
        uploaded_file_bytes=uploaded_file_bytes,
        uploaded_filename=uploaded_filename,
    )
    if prep["mode"] == "final":
        return prep["result"]

    chunks = prep["chunks"]
    intent = prep["intent"]
    try:
        answer = generate_grounded_answer(question, chunks, chat_history=chat_history)
        if not answer:
            answer = "The model returned an empty response. Please try again."
        result = {
            "answer": answer,
            "intent": intent,
            "sources": chunks,
            "locations": [],
            "status": "ok",
            "cached": False,
        }
        if prep.get("cacheable"):
            save_cached_response(question, category_filter, prep["kb_count"], result)
        return result
    except Exception as exc:
        return {
            "answer": f"Error generating response from LLM: {exc}",
            "intent": intent,
            "sources": chunks,
            "locations": [],
            "status": "llm_error",
            "cached": False,
        }
