"""
app.py
------
Main Streamlit entry point for the AI-Powered College Information
Assistant (RAG application).
"""

import os
from datetime import datetime
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from utils.document_loader import (
    count_pages_needing_ocr,
    load_multiple_pdfs,
    save_uploaded_file,
)
from utils.rag_chain import answer_question, get_llm, summarize_documents
from utils.text_splitter import split_documents
from utils.vector_store import (
    add_documents_to_store,
    build_vector_store,
    get_embedding_model,
    load_vector_store,
    save_vector_store,
    similarity_search,
)

# --------------------------------------------------------------------------
# Configuration & setup
# --------------------------------------------------------------------------
# FORCE path check: Find .env explicitly where app.py is located
current_dir = Path(__file__).parent if "__file__" in locals() else Path.cwd()
env_path = current_dir / ".env"
load_dotenv(dotenv_path=env_path) 

UPLOAD_DIR = "data/uploads"
INDEX_DIR = "data/faiss_index"

st.set_page_config(
    page_title="Smart Study Hub",
    page_icon="📚",
    layout="wide",
)

# --------------------------------------------------------------------------
# Cached resources (loaded once per session / process)
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def cached_embedding_model():
    """Cache the HuggingFace embedding model so it's loaded only once."""
    return get_embedding_model()


def get_api_key() -> str:
    """Resolve the Gemini API key from env var or sidebar input."""
    # Read environment variable and cleanly strip spaces or extra quotes
    env_key = os.getenv("GEMINI_API_KEY", "").strip().strip('"').strip("'")
    return env_key or st.session_state.get("api_key_input", "")


# --------------------------------------------------------------------------
# Session state initialization
# --------------------------------------------------------------------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  # list of {role, content, sources, time}

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = set()

if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = False


# --------------------------------------------------------------------------
# Dark mode styling (bonus feature)
# --------------------------------------------------------------------------
def apply_theme(dark: bool) -> None:
    """Inject custom CSS for a simple dark mode toggle."""
    if dark:
        st.markdown(
            """
            <style>
            .stApp { background-color: #0e1117; color: #fafafa; }
            .stChatMessage { background-color: #1c1f26; border-radius: 10px; }
            section[data-testid="stSidebar"] { background-color: #161a23; }
            </style>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <style>
            .stApp { background-color: #ffffff; color: #111111; }
            </style>
            """,
            unsafe_allow_html=True,
        )


# --------------------------------------------------------------------------
# Sidebar: configuration, upload, indexing, bonus features
# --------------------------------------------------------------------------
with st.sidebar:
    st.title("📚 Smart Study Hub")
    st.caption("Document Processing & Settings")
    # --- API key box visibility handling ---
    resolved_key = get_api_key()
    if not resolved_key:
        st.text_input(
            "Google Gemini API Key",
            type="password",
            key="api_key_input",
            help="Or set GEMINI_API_KEY in a .env file to avoid entering it here.",
        )
    else:
        st.success("🔒 API Key loaded from system configuration.")

    st.divider()

    # --- Dark mode toggle (bonus) ---
    st.session_state.dark_mode = st.toggle("🌙 Dark mode", value=st.session_state.dark_mode)

    st.divider()

    # --- PDF upload (multiple PDFs supported - bonus) ---
    st.subheader("📄 Upload Documents")
    uploaded_files = st.file_uploader(
        "Upload one or more PDF files",
        type=["pdf"],
        accept_multiple_files=True,
    )

    # --- Top-k retrieval configuration (bonus) ---
    top_k = st.slider(
        "🔎 Number of chunks to retrieve (top-k)",
        min_value=1,
        max_value=10,
        value=4,
        help="Higher values give the LLM more context but may add noise.",
    )

    process_clicked = st.button("⚙️ Process & Index Documents", use_container_width=True)

    # Try to load an existing index from disk on first run, if present.
    if st.session_state.vector_store is None:
        existing = load_vector_store(INDEX_DIR, cached_embedding_model())
        if existing is not None:
            st.session_state.vector_store = existing

    if process_clicked:
        if not uploaded_files:
            st.warning("Please upload at least one PDF file first.")
        else:
            with st.spinner("📚 Reading PDFs, splitting into chunks, and building embeddings..."):
                try:
                    # 1. Save uploads to disk
                    new_files = [
                        f for f in uploaded_files if f.name not in st.session_state.indexed_files
                    ]
                    if not new_files:
                        st.info("These files are already indexed.")
                    else:
                        saved_paths = [
                            save_uploaded_file(f, UPLOAD_DIR) for f in new_files
                        ]

                        # 2. Extract text from PDFs
                        documents = load_multiple_pdfs(saved_paths)

                        # 3. Split into chunks
                        chunks = split_documents(documents)

                        # 4. Embed & store in FAISS
                        embeddings = cached_embedding_model()
                        if st.session_state.vector_store is None:
                            st.session_state.vector_store = build_vector_store(
                                chunks, embeddings
                            )
                        else:
                            add_documents_to_store(
                                st.session_state.vector_store, chunks
                            )

                        # 5. Persist index locally
                        save_vector_store(st.session_state.vector_store, INDEX_DIR)

                        st.session_state.indexed_files.update(f.name for f in new_files)
                        st.success(
                            f"✅ Indexed {len(new_files)} file(s) into "
                            f"{len(chunks)} chunks successfully!"
                        )

                        ocr_pages = count_pages_needing_ocr(documents)
                        if ocr_pages:
                            st.warning(
                                f"⚠️ {ocr_pages} page(s) appear to be scanned "
                                "images with little/no extractable text, and "
                                "OCR is not set up on this machine, so those "
                                "pages were indexed with empty content. See "
                                "the README's 'Scanned PDFs' section to "
                                "enable OCR support."
                            )
                except Exception as e:
                    st.error(f"❌ Error while processing documents: {e}")

    if st.session_state.indexed_files:
        st.divider()
        st.subheader("📑 Indexed Files")
        for fname in sorted(st.session_state.indexed_files):
            st.markdown(f"- {fname}")

    # --- Document summary generation (bonus) ---
    st.divider()
    if st.button("🧾 Generate Document Summary", use_container_width=True):
        api_key = get_api_key()
        if not api_key:
            st.warning("Please provide your Gemini API key first.")
        elif st.session_state.vector_store is None:
            st.warning("Please upload and process documents first.")
        else:
            with st.spinner("Generating summary..."):
                try:
                    llm = get_llm(api_key)
                    # Pull a broad sample of chunks via a generic query to summarize.
                    sample_docs = similarity_search(
                        st.session_state.vector_store, "overview of the document", k=20
                    )
                    summary = summarize_documents(llm, sample_docs)
                    st.session_state.chat_history.append(
                        {
                            "role": "assistant",
                            "content": f"**📋 Document Summary:**\n\n{summary}",
                            "sources": [],
                            "time": datetime.now().strftime("%H:%M:%S"),
                        }
                    )
                    st.rerun()
                except Exception as e:
                    st.error(f"❌ Error generating summary: {e}")

    # --- Download chat history (bonus) ---
    st.divider()
    if st.session_state.chat_history:
        history_text = "\n\n".join(
            f"[{m['time']}] {m['role'].upper()}: {m['content']}"
            for m in st.session_state.chat_history
        )
        st.download_button(
            "⬇️ Download Chat History",
            data=history_text,
            file_name="chat_history.txt",
            mime="text/plain",
            use_container_width=True,
        )

    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()


apply_theme(st.session_state.dark_mode)

# --------------------------------------------------------------------------
# Main chat interface
# --------------------------------------------------------------------------
st.header("📚 Smart Study Hub & Hybrid Assistant")
st.caption(
    "Upload your syllabus, textbook chapters, or lecture notes. "
    "Get deeply detailed answers combining your materials with live internet search context."
)

# Render chat history
for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("📚 Sources"):
                for src in message["sources"]:
                    st.markdown(f"- **{src['source']}**, page {src['page']}")

# Chat input
user_question = st.chat_input("Ask a question about your college documents...")

if user_question:
    # Display user's message immediately
    st.session_state.chat_history.append(
        {
            "role": "user",
            "content": user_question,
            "sources": [],
            "time": datetime.now().strftime("%H:%M:%S"),
        }
    )
    with st.chat_message("user"):
        st.markdown(user_question)

    api_key = get_api_key()

    with st.chat_message("assistant"):
        if not api_key:
            error_msg = (
                "⚠️ Please provide your Gemini API key in the sidebar "
                "(or set GEMINI_API_KEY in your .env file) before asking questions."
            )
            st.warning(error_msg)
            st.session_state.chat_history.append(
                {
                    "role": "assistant",
                    "content": error_msg,
                    "sources": [],
                    "time": datetime.now().strftime("%H:%M:%S"),
                }
            )
        elif st.session_state.vector_store is None:
            error_msg = "⚠️ Please upload and process at least one PDF document first."
            st.warning(error_msg)
            st.session_state.chat_history.append(
                {
                    "role": "assistant",
                    "content": error_msg,
                    "sources": [],
                    "time": datetime.now().strftime("%H:%M:%S"),
                }
            )
        else:
            with st.spinner("🔍 Retrieving relevant information and generating answer..."):
                try:
                    retrieved_docs = similarity_search(
                        st.session_state.vector_store, user_question, k=top_k
                    )
                    llm = get_llm(api_key)
                    result = answer_question(llm, retrieved_docs, user_question)

                    st.markdown(result["answer"])
                    if result["sources"]:
                        with st.expander("📚 Sources"):
                            for src in result["sources"]:
                                st.markdown(f"- **{src['source']}**, page {src['page']}")

                    st.session_state.chat_history.append(
                        {
                            "role": "assistant",
                            "content": result["answer"],
                            "sources": result["sources"],
                            "time": datetime.now().strftime("%H:%M:%S"),
                        }
                    )
                except Exception as e:
                    error_msg = f"❌ An error occurred: {e}"
                    st.error(error_msg)
                    st.session_state.chat_history.append(
                        {
                            "role": "assistant",
                            "content": error_msg,
                            "sources": [],
                            "time": datetime.now().strftime("%H:%M:%S"),
                        }
                    )