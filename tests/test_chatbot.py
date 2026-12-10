import sys
from types import ModuleType
from unittest.mock import MagicMock, patch

# Allow running unit tests even if chromadb is not installed in a minimal environment
if "chromadb" not in sys.modules:
    mock_chroma = ModuleType("chromadb")
    mock_chroma.PersistentClient = MagicMock()
    mock_utils = ModuleType("chromadb.utils")
    mock_ef = ModuleType("chromadb.utils.embedding_functions")
    mock_ef.DefaultEmbeddingFunction = MagicMock()
    mock_ef.OllamaEmbeddingFunction = MagicMock()
    mock_utils.embedding_functions = mock_ef
    mock_chroma.utils = mock_utils
    sys.modules["chromadb"] = mock_chroma
    sys.modules["chromadb.utils"] = mock_utils
    sys.modules["chromadb.utils.embedding_functions"] = mock_ef

from src.chatbot import answer_question


def test_chatbot_blocks_out_of_scope():
    res = answer_question("Check my account balance please")
    assert res["status"] == "out_of_scope"
    assert "cannot access personal customer accounts" in res["answer"].lower()


@patch("src.chatbot.collection_count", return_value=5)
@patch("src.chatbot.retrieve_chunks", return_value=[
    {"text": "FDR requires minimum BDT 10,000.", "source_file": "deposit.pdf", "category": "deposit", "page_number": 2, "distance": 0.4}
])
@patch("src.chatbot.check_ollama_health", return_value=(True, "Ollama ready"))
@patch("src.chatbot.generate_grounded_answer", return_value="According to deposit.pdf, FDR requires a minimum of BDT 10,000.")
def test_chatbot_rag_flow(mock_llm, mock_health, mock_ret, mock_count):
    res = answer_question("What is the minimum amount for FDR?")
    assert res["status"] == "ok"
    assert res["intent"] == "rag"
    assert len(res["sources"]) == 1
    assert "10,000" in res["answer"]


@patch("src.chatbot.collection_count", return_value=5)
@patch("src.chatbot.retrieve_chunks", return_value=[
    {"text": "Unrelated text", "source_file": "other.pdf", "category": "general", "page_number": 1, "distance": 2.5}
])
def test_chatbot_fallback_when_no_relevant_context(mock_ret, mock_count):
    res = answer_question("What is the CEO's personal phone number?")
    assert res["status"] == "no_context"
    assert "could not find relevant information" in res["answer"].lower()
