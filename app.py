"""Streamlit UI v5.2: Adaptive Sonali Bank PLC (Blue & Gold) theme supporting both Light & Dark mode + inline attach, notebooks, streaming & feedback."""

from pathlib import Path
import streamlit as st

from src.cache import cache_count, clear_cache, save_cached_response
from src.chatbot import prepare_turn, suggest_followups
from src.chats import (
    append_message,
    clear_notebook_messages,
    create_notebook,
    delete_notebook,
    feedback_summary,
    get_notebook_messages,
    list_notebooks,
    set_message_feedback,
)
from src.config import LOCATIONS_DATA_DIR
from src.ingestion import run_ingestion
from src.llm import check_ollama_health, stream_grounded_answer
from src.locations import import_locations_csv, locations_count
from src.retrieval import build_vector_store, collection_count

st.set_page_config(
    page_title="Sonali Smart Finance Assistant",
    page_icon="🏦",
    layout="centered",
)

# Adaptive Sonali Bank PLC (Royal Blue & Heritage Gold) CSS — works in both Light & Dark themes
st.markdown(
    """
    <style>
    /* Brand Header Banner */
    .sonali-hero {
        background: linear-gradient(135deg, #00234E 0%, #00438F 70%, #0055B3 100%);
        border-bottom: 4px solid #D4AF37;
        border-radius: 14px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 0.9rem;
        box-shadow: 0 6px 18px rgba(0, 35, 78, 0.18);
        color: #FFFFFF;
    }
    .sonali-hero-badge {
        display: inline-block;
        background: rgba(212, 175, 55, 0.18);
        color: #F7D463;
        border: 1px solid rgba(212, 175, 55, 0.55);
        border-radius: 999px;
        padding: 0.18rem 0.7rem;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.4px;
        margin-bottom: 0.45rem;
    }
    .sonali-hero h1 {
        margin: 0;
        font-size: 1.65rem;
        font-weight: 700;
        color: #FFFFFF;
        line-height: 1.25;
    }
    .sonali-hero p {
        margin: 0.35rem 0 0 0;
        font-size: 0.92rem;
        color: #DCE8F8;
    }

    /* Banking Disclaimer Bar (adaptive to Light & Dark) */
    .sonali-notice {
        background: rgba(212, 175, 55, 0.10);
        border: 1px solid rgba(212, 175, 55, 0.45);
        border-left: 4px solid #D4AF37;
        border-radius: 10px;
        padding: 0.75rem 1rem;
        font-size: 0.85rem;
        color: var(--text-color);
        margin-bottom: 1.1rem;
    }

    /* Sidebar Brand Card */
    .sidebar-brand {
        background: linear-gradient(135deg, #00234E, #003D82);
        border-bottom: 3px solid #D4AF37;
        border-radius: 10px;
        padding: 0.75rem 0.9rem;
        margin-bottom: 0.85rem;
        color: #FFFFFF;
    }
    .sidebar-brand-title {
        font-weight: 700;
        font-size: 0.98rem;
        color: #FFFFFF;
        margin: 0;
    }
    .sidebar-brand-sub {
        font-size: 0.76rem;
        color: #F4CE5C;
        margin: 0.1rem 0 0 0;
    }

    /* Chat Message Cards (adaptive to Light & Dark) */
    [data-testid="stChatMessage"] {
        background-color: var(--secondary-background-color);
        border: 1px solid rgba(212, 175, 55, 0.25);
        border-radius: 12px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.65rem;
    }

    /* Buttons */
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #003366, #004A99);
        border: 1px solid #D4AF37;
        color: #FFFFFF;
        font-weight: 600;
        border-radius: 8px;
    }
    .stButton > button[kind="primary"]:hover {
        background: linear-gradient(135deg, #00264D, #003D82);
        border-color: #F4C430;
        color: #FFFFFF;
    }
    .stButton > button[kind="secondary"] {
        border: 1px solid rgba(0, 67, 143, 0.35);
        border-radius: 8px;
        font-size: 0.86rem;
    }
    .stButton > button[kind="secondary"]:hover {
        border-color: #D4AF37;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def bootstrap_databases():
    """Auto-build ChromaDB and SQLite when empty, surfacing any error instead of hiding it."""
    kb_err = None
    if collection_count() == 0:
        try:
            count = run_ingestion()
            if count > 0:
                build_vector_store(reset=True)
            else:
                kb_err = "No PDF/TXT files found in data/sources/."
        except Exception as exc:
            kb_err = f"KB build failed: {exc}"
    if locations_count() == 0:
        for candidate in [
            LOCATIONS_DATA_DIR / "branches_atms.csv",
            LOCATIONS_DATA_DIR / "sample_branches_atms.csv",
        ]:
            if Path(candidate).exists():
                import_locations_csv(candidate)
                break
    return kb_err


if "kb_bootstrap_done" not in st.session_state:
    st.session_state["kb_bootstrap_error"] = bootstrap_databases()
    st.session_state["kb_bootstrap_done"] = True

# Initialize active notebook in session_state
notebooks = list_notebooks(limit=20)
if "active_notebook_id" not in st.session_state:
    if notebooks:
        st.session_state["active_notebook_id"] = notebooks[0]["id"]
    else:
        st.session_state["active_notebook_id"] = create_notebook("New Chat")
        notebooks = list_notebooks(limit=20)
elif not any(nb["id"] == st.session_state["active_notebook_id"] for nb in notebooks):
    st.session_state["active_notebook_id"] = notebooks[0]["id"] if notebooks else create_notebook("New Chat")
    notebooks = list_notebooks(limit=20)

active_nb_id = st.session_state["active_notebook_id"]

st.markdown(
    """
    <div class="sonali-hero">
        <div class="sonali-hero-badge">SONALI BANK PLC • SMART FINANCE ASSISTANT</div>
        <h1>🏦 Sonali Smart Finance Assistant</h1>
        <p>Deposits • Loans • e-Sheba &amp; e-Wallet • Branch &amp; ATM Finder</p>
    </div>
    <div class="sonali-notice">
        <strong>Prototype Notice:</strong> Provides general banking information from approved Sonali Bank PLC
        documents and verified location records. Cannot access personal accounts or approve loans.
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <p class="sidebar-brand-title">🏦 Sonali Smart Finance</p>
            <p class="sidebar-brand-sub">Digital Banking Assistant</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button("➕ New Chat", use_container_width=True, type="primary"):
        new_id = create_notebook("New Chat")
        st.session_state["active_notebook_id"] = new_id
        st.rerun()

    st.divider()
    st.markdown("**📓 Notebooks**")
    for nb in notebooks:
        is_active = nb["id"] == active_nb_id
        c_open, c_del = st.columns([5, 1])
        label = f"💬 {nb['title']}" if is_active else nb["title"]
        with c_open:
            if st.button(
                label,
                key=f"nb_open_{nb['id']}",
                use_container_width=True,
                type="secondary" if not is_active else "primary",
            ):
                st.session_state["active_notebook_id"] = nb["id"]
                st.rerun()
        with c_del:
            if st.button("🗑️", key=f"nb_del_{nb['id']}", help="Delete notebook"):
                delete_notebook(nb["id"])
                remaining = list_notebooks(limit=20)
                st.session_state["active_notebook_id"] = remaining[0]["id"] if remaining else create_notebook("New Chat")
                st.rerun()

    st.divider()
    st.markdown("**⚙️ System Status**")
    llm_ok, llm_msg = check_ollama_health()
    st.write(f"{'🟢' if llm_ok else '🔴'} **LLM:** {llm_msg}")
    kb_count = collection_count()
    st.write(f"{'🟢' if kb_count > 0 else '🟡'} **Knowledge Base:** {kb_count} chunks")
    if kb_count == 0:
        if st.session_state.get("kb_bootstrap_error"):
            st.caption(f"⚠️ {st.session_state['kb_bootstrap_error']}")
        if st.button("🔄 Rebuild Knowledge Base", use_container_width=True):
            with st.spinner("Building Knowledge Base..."):
                st.session_state["kb_bootstrap_error"] = bootstrap_databases()
            st.rerun()
    loc_count = locations_count()
    st.write(f"{'🟢' if loc_count > 0 else '🟡'} **Locations DB:** {loc_count} records")
    st.write(f"⚡ **Cached Replies:** {cache_count()}")
    fb = feedback_summary()
    if fb["total"] > 0:
        st.write(f"👍 **Feedback:** {fb['up']} helpful / {fb['down']} needs work")

    st.divider()
    st.markdown("**💡 Quick Questions**")
    examples = [
        "What documents are needed to open a savings account?",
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
            clear_notebook_messages(active_nb_id)
            st.rerun()
    with col2:
        if st.button("🧹 Clear Cache", use_container_width=True):
            clear_cache()
            st.rerun()


def _render_locations_table(locations: list):
    if not locations:
        return
    rows = [
        {
            "Name": r.get("name", ""),
            "Type": "Branch" if r.get("location_type") == "branch" else "ATM",
            "District": r.get("district", ""),
            "Address": r.get("address", ""),
            "Routing": r.get("routing_number", "") or "-",
        }
        for r in locations
    ]
    st.dataframe(rows, use_container_width=True, hide_index=True)


messages = get_notebook_messages(active_nb_id)

for msg in messages:
    with st.chat_message(msg["role"]):
        if msg.get("attachment_name"):
            st.caption(f"📎 Attached: `{msg['attachment_name']}`")
        st.markdown(msg["content"])
        if msg.get("locations"):
            _render_locations_table(msg["locations"])
        if msg.get("cached"):
            st.caption("⚡ Answered from local cache")
        if msg.get("sources"):
            with st.expander("Sources referenced"):
                for s in msg["sources"]:
                    st.caption(f"📄 {s['source_file']} — Page {s['page_number']} ({s['category']})")
        if msg["role"] == "assistant" and msg.get("id"):
            fb_key = f"fb_{msg['id']}"
            current_fb = msg.get("feedback")
            selected = st.feedback("thumbs", key=fb_key)
            if selected is not None and selected != current_fb:
                set_message_feedback(msg["id"], int(selected))

# Show clickable follow-up suggestions after the latest assistant reply
if messages and messages[-1]["role"] == "assistant":
    last_user_q = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
    last_intent = "location" if messages[-1].get("locations") else "rag"
    followups = suggest_followups(last_user_q, last_intent)
    f_cols = st.columns(len(followups))
    for idx, fq in enumerate(followups):
        with f_cols[idx]:
            if st.button(fq, key=f"followup_{len(messages)}_{idx}", use_container_width=True):
                st.session_state["pending_prompt"] = fq
                st.rerun()

# Inline chat bar with built-in attach button
submission = st.chat_input(
    "Ask about deposits, loans, e-Sheba/e-Wallet, branches, or attach a PDF/image...",
    accept_file=True,
    file_type=["pdf", "png", "jpg", "jpeg", "webp"],
)

prompt = None
uploaded_bytes = None
uploaded_name = None

if submission:
    prompt = (submission.text or "").strip()
    if submission.files:
        f = submission.files[0]
        uploaded_bytes = f.getvalue()
        uploaded_name = f.name
        if not prompt:
            prompt = "Summarize this uploaded document or image in the context of Sonali Bank PLC."
elif "pending_prompt" in st.session_state:
    prompt = st.session_state.pop("pending_prompt")

if prompt:
    append_message(active_nb_id, "user", prompt, attachment_name=uploaded_name)
    with st.chat_message("user"):
        if uploaded_name:
            st.caption(f"📎 Attached: `{uploaded_name}`")
        st.markdown(prompt)

    history_for_llm = [{"role": m["role"], "content": m["content"]} for m in messages[-4:]]
    prep = prepare_turn(
        question=prompt,
        category_filter=None,
        uploaded_file_bytes=uploaded_bytes,
        uploaded_filename=uploaded_name,
    )

    with st.chat_message("assistant"):
        if prep["mode"] == "final":
            result = prep["result"]
            st.markdown(result["answer"])
            if result.get("locations"):
                _render_locations_table(result["locations"])
            if result.get("cached"):
                st.caption("⚡ Answered from local cache")
            if result.get("sources"):
                with st.expander("Sources referenced"):
                    for s in result["sources"]:
                        st.caption(f"📄 {s['source_file']} — Page {s['page_number']} ({s['category']})")
            append_message(
                active_nb_id,
                "assistant",
                result["answer"],
                sources=result.get("sources"),
                locations=result.get("locations"),
                cached=result.get("cached", False),
            )
        else:
            chunks = prep["chunks"]
            intent = prep["intent"]
            try:
                answer = st.write_stream(
                    stream_grounded_answer(prompt, chunks, chat_history=history_for_llm)
                )
                if not answer:
                    answer = "The model returned an empty response. Please try again."
                if chunks:
                    with st.expander("Sources referenced"):
                        for s in chunks:
                            st.caption(f"📄 {s['source_file']} — Page {s['page_number']} ({s['category']})")
                result = {
                    "answer": answer,
                    "intent": intent,
                    "sources": chunks,
                    "locations": [],
                    "status": "ok",
                    "cached": False,
                }
                if prep.get("cacheable"):
                    save_cached_response(prompt, None, prep["kb_count"], result)
                append_message(active_nb_id, "assistant", answer, sources=chunks)
            except Exception as exc:
                err_text = f"Error generating response from LLM: {exc}"
                st.markdown(err_text)
                append_message(active_nb_id, "assistant", err_text, sources=chunks)

    st.rerun()
