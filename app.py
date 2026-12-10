"""Phase 7: Streamlit User Interface with Response Cache and PDF/Image Upload."""

import streamlit as st

from src.cache import cache_count, clear_cache
from src.chatbot import answer_question
from src.config import OLLAMA_MODEL
from src.llm import check_ollama_health
from src.locations import locations_count
from src.retrieval import collection_count

st.set_page_config(
    page_title="Sonali Bank PLC — AI Chatbot Prototype",
    page_icon="🏦",
    layout="centered",
)

st.title("🏦 Sonali Bank PLC")
st.subheader("Sonali Smart Finance Assistant")
st.info(
    "Prototype Notice: This assistant provides general banking information from approved "
    "documents and structured location data. It is not an official banking channel and cannot "
    "access personal accounts or approve loans."
)

with st.sidebar:
    st.header("System Status")
    ollama_ok, ollama_msg = check_ollama_health()
    st.write(f"{'🟢' if ollama_ok else '🔴'} **LLM:** {ollama_msg}")
    kb_count = collection_count()
    st.write(f"{'🟢' if kb_count > 0 else '🟡'} **Knowledge Base:** {kb_count} chunks")
    loc_count = locations_count()
    st.write(f"{'🟢' if loc_count > 0 else '🟡'} **Locations DB:** {loc_count} records")
    st.write(f"⚡ **Cached Replies:** {cache_count()}")

    st.divider()
    st.header("📎 Upload PDF or Image")
    uploaded_file = st.file_uploader(
        "Ask about a bank PDF or screenshot",
        type=["pdf", "png", "jpg", "jpeg", "webp"],
        help="Uploaded files are read in this session and combined with Sonali Bank knowledge.",
    )

    st.divider()
    st.header("Topic Filter")
    category_map = {
        "All Topics": "all",
        "Deposit Schemes": "deposit",
        "Loans": "loan",
        "Banking Services (e-Sheba / e-Wallet)": "services",
        "Branch & ATM Locations": "locations",
    }
    selected_label = st.selectbox("Filter search scope", list(category_map.keys()))
    category_filter = category_map[selected_label]

    st.divider()
    st.header("Example Questions")
    examples = [
        "What deposit schemes or FDR options are available?",
        "What documents are required for a personal loan?",
        "Tell me about Sonali e-Sheba and e-Wallet services.",
        "Find Sonali Bank branches in Dhaka.",
    ]
    for ex in examples:
        if st.button(ex, use_container_width=True):
            st.session_state["pending_prompt"] = ex

    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state["messages"] = []
            st.rerun()
    with col2:
        if st.button("🧹 Clear Cache", use_container_width=True):
            clear_cache()
            st.rerun()

if "messages" not in st.session_state:
    st.session_state["messages"] = []

for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("cached"):
            st.caption("⚡ Answered from local cache")
        if msg.get("sources"):
            with st.expander("Sources referenced"):
                for s in msg["sources"]:
                    st.caption(f"📄 {s['source_file']} — Page {s['page_number']} ({s['category']})")

prompt = st.chat_input("Ask about deposits, loans, e-Sheba/e-Wallet, branches, or your uploaded file...")
if not prompt and "pending_prompt" in st.session_state:
    prompt = st.session_state.pop("pending_prompt")

if prompt:
    st.session_state["messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    file_bytes = uploaded_file.getvalue() if uploaded_file else None
    file_name = uploaded_file.name if uploaded_file else None

    with st.chat_message("assistant"):
        with st.spinner(f"Searching & thinking ({OLLAMA_MODEL})..."):
            result = answer_question(
                question=prompt,
                category_filter=category_filter,
                chat_history=st.session_state["messages"][:-1],
                uploaded_file_bytes=file_bytes,
                uploaded_filename=file_name,
            )
        st.markdown(result["answer"])
        if result.get("cached"):
            st.caption("⚡ Answered from local cache")
        if result.get("sources"):
            with st.expander("Sources referenced"):
                for s in result["sources"]:
                    st.caption(f"📄 {s['source_file']} — Page {s['page_number']} ({s['category']})")

    st.session_state["messages"].append(
        {
            "role": "assistant",
            "content": result["answer"],
            "sources": result.get("sources", []),
            "cached": result.get("cached", False),
        }
    )
