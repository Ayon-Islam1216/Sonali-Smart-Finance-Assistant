"""Phase 6: Scope guardrails, input validation, and intent routing."""

import re
from typing import Optional, Tuple

OUT_OF_SCOPE_PATTERNS = [
    r"\b(my|check|show|what is)\s+(account\s+)?balance\b",
    r"\b(my\s+)?(transaction|transactions|statement|mini\s*statement)\b",
    r"\b(pin|password|otp|cvv|card\s*number|account\s*number)\b",
    r"\b(transfer|send\s+money|withdraw|deposit\s+money|pay\s+bill)\b",
    r"\b(approve|am\s+i\s+eligible|guarantee)\b.*\bloan\b",
]

LOCATION_KEYWORDS = [
    "branch",
    "branches",
    "atm",
    "atms",
    "location",
    "locations",
    "address",
    "district",
    "routing number",
    "where is",
    "near ",
]


def validate_input(query: str) -> Tuple[bool, Optional[str]]:
    """Ensure the user query is non-empty and meaningful."""
    if not query or not query.strip():
        return False, "Please enter a question about Sonali Bank deposits, loans, services, or branch/ATM locations."
    if len(query.strip()) < 2:
        return False, "Your question is too short. Please provide a few more details."
    return True, None


def check_out_of_scope(query: str) -> Optional[str]:
    """Return a safe boundary message if the request asks for private account actions or decisions."""
    lowered = query.lower()
    for pattern in OUT_OF_SCOPE_PATTERNS:
        if re.search(pattern, lowered):
            return (
                "I cannot access personal customer accounts, check balances or transactions, "
                "process payments, or make loan approval decisions. This prototype provides general "
                "information only. For account-specific help, please use official Sonali Bank PLC "
                "channels or visit a branch."
            )
    return None


def classify_intent(query: str, category_filter: Optional[str] = None) -> str:
    """Route query to either 'location' (SQLite) or 'rag' (ChromaDB + LLM)."""
    if category_filter == "locations":
        return "location"
    lowered = query.lower()
    if any(kw in lowered for kw in LOCATION_KEYWORDS):
        return "location"
    return "rag"
