"""Phase 6: Scope guardrails, input validation, small-talk, and intent routing."""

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

BANKING_TERMS = {
    "loan", "loans", "deposit", "deposits", "account", "accounts", "savings",
    "fdr", "dps", "sme", "nano", "esheba", "ewallet", "branch", "branches",
    "atm", "atms", "interest", "rate", "rates", "document", "documents",
    "routing", "fee", "fees", "charge", "charges", "eligible", "eligibility",
    "micro", "credit", "nrb", "probashi", "school",
}

GREETING_PATTERNS = [
    r"^(hi+|hello+|hey+|helo+|yo|greetings|salam|assalamu\s*alaikum|walaikum\s*assalam)\b",
    r"^(good\s+(morning|afternoon|evening|day))\b",
    r"^(how\s+are\s+you|whats\s+up|what\s+is\s+up|how\s+do\s+you\s+do)\b",
]

PRAISE_THANKS_PATTERNS = [
    r"\b(thank\s*you|thanks+|thx|ty|appreciated|appreciate\s+it)\b",
    r"^(great|awesome|nice|good\s+job|well\s+done|helpful|amazing|perfect|cool|super|excellent|brilliant|wonderful|love\s+it|you\s+are\s+great|good\s+bot|smart\s+bot)\b",
]

GOODBYE_PATTERNS = [
    r"\b(bye+|goodbye|good\s*bye|see\s+you|see\s+ya|cya|take\s+care|allah\s+hafez|khoda\s+hafez)\b",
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


def match_small_talk(query: str) -> Optional[str]:
    """Handle greetings, thanks/praise, and goodbyes without triggering RAG fallback."""
    cleaned = re.sub(r"[^\w\s]", "", query.lower()).strip()
    if not cleaned:
        return None

    words = set(cleaned.split())
    if words & BANKING_TERMS:
        return None

    if len(words) <= 6:
        for pattern in GOODBYE_PATTERNS:
            if re.search(pattern, cleaned):
                return (
                    "Goodbye! 👋 Have a great day. Come back anytime you need information about "
                    "Sonali Bank PLC deposits, loans, digital services, or branch locations."
                )
        for pattern in PRAISE_THANKS_PATTERNS:
            if re.search(pattern, cleaned):
                return (
                    "You're very welcome! 😊 Glad I could help. Feel free to ask anytime if you have "
                    "more questions about Sonali Bank PLC services, loans, deposits, or locations."
                )
        for pattern in GREETING_PATTERNS:
            if re.search(pattern, cleaned):
                return (
                    "Hello! 👋 I'm the **Sonali Smart Finance Assistant** (prototype). "
                    "I can help you with Sonali Bank PLC **deposit schemes**, **loans**, "
                    "**e-Sheba & e-Wallet services**, and **branch/ATM locations**. "
                    "How can I help you today?"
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
