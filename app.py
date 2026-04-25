# ============================================================
# frontend/app.py — Nexus AI Streamlit Frontend
#
# This is the user interface layer.
# It communicates with the FastAPI backend via HTTP calls.
#
# ARCHITECTURE:
#   Streamlit (UI) → HTTP → FastAPI (API) → RAGEngine → Gemini + ChromaDB
#
# KEY CONCEPTS:
#   - st.session_state: persist data across rerenders
#   - requests library: make HTTP calls to our FastAPI backend
#   - Multi-page layout with sidebar navigation
#   - Real-time streaming chat with SSE
# ============================================================

import streamlit as st
import requests          # HTTP client to talk to our FastAPI backend
import json
import time
from datetime import datetime


# ── PAGE CONFIG ──────────────────────────────────────────────
st.set_page_config(
    page_title="Nexus AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── CONSTANTS ─────────────────────────────────────────────────
# API base URL — where our FastAPI server is running
API_URL = "http://localhost:8000"


# ── CUSTOM CSS ────────────────────────────────────────────────
st.markdown("""
<style>
  :root {
    --bg: #0a0a14;
    --surface: #111122;
    --border: #1e1e3a;
    --accent: #7c3aed;
    --cyan: #06b6d4;
    --green: #10b981;
    --amber: #f59e0b;
    --red: #ef4444;
    --text: #e2e8f0;
    --muted: #64748b;
  }

  .stApp { background: var(--bg) !important; }

  /* Sidebar */
  [data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border);
  }

  /* Chat message bubbles */
  .user-bubble {
    background: linear-gradient(135deg, #7c3aed22, #7c3aed44);
    border: 1px solid #7c3aed66;
    border-radius: 16px 16px 4px 16px;
    padding: 14px 18px;
    margin: 8px 0;
    color: var(--text);
  }
  .ai-bubble {
    background: #111122;
    border: 1px solid var(--border);
    border-radius: 16px 16px 16px 4px;
    padding: 14px 18px;
    margin: 8px 0;
    color: var(--text);
    line-height: 1.7;
  }

  /* Source chip */
  .source-chip {
    display: inline-block;
    background: rgba(6,182,212,0.1);
    border: 1px solid rgba(6,182,212,0.3);
    color: #06b6d4;
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 12px;
    margin: 2px;
  }

  /* Metric cards */
  .metric-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 20px;
    text-align: center;
  }
  .metric-value {
    font-size: 36px;
    font-weight: 800;
    background: linear-gradient(135deg, #7c3aed, #06b6d4);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
  }
  .metric-label { color: var(--muted); font-size: 13px; }

  /* Document card */
  .doc-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px 18px;
    margin: 6px 0;
    display: flex;
    align-items: center;
    gap: 12px;
  }

  /* Button override */
  .stButton > button {
    background: linear-gradient(135deg, #7c3aed, #06b6d4) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
  }

  /* Input fields */
  .stTextInput > div > div > input,
  .stTextArea > div > div > textarea {
    background: var(--surface) !important;
    border-color: var(--border) !important;
    color: var(--text) !important;
  }

  /* Hide default streamlit elements */
  #MainMenu, footer, header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ── SESSION STATE INIT ────────────────────────────────────────
# st.session_state persists data between rerenders.
# Without this, every interaction loses previous values.
# Like a dictionary attached to the browser session.

if "messages" not in st.session_state:
    st.session_state.messages = []         # Chat history

if "session_id" not in st.session_state:
    st.session_state.session_id = None     # Current chat session

if "initialized" not in st.session_state:
    st.session_state.initialized = False   # API engine ready?

if "api_key" not in st.session_state:
    st.session_state.api_key = ""

if "page" not in st.session_state:
    st.session_state.page = "chat"         # Current page


# ── HELPER: API CALLS ─────────────────────────────────────────
def api_post(endpoint: str, **kwargs) -> dict:
    """
    Make a POST request to our FastAPI backend.
    Returns parsed JSON response or error dict.
    """
    try:
        response = requests.post(f"{API_URL}{endpoint}", timeout=120, **kwargs)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.ConnectionError:
        return {"error": "Cannot connect to backend. Make sure FastAPI server is running: uvicorn api.main:app --reload"}
    except requests.exceptions.Timeout:
        return {"error": "Request timed out (>120s). Try a shorter question."}
    except Exception as e:
        return {"error": str(e)}


def api_get(endpoint: str, **kwargs) -> dict:
    """Make a GET request to our FastAPI backend."""
    try:
        response = requests.get(f"{API_URL}{endpoint}", timeout=30, **kwargs)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.ConnectionError:
        return {"error": "Cannot connect to backend server."}
    except Exception as e:
        return {"error": str(e)}


def api_delete(endpoint: str) -> dict:
    """Make a DELETE request."""
    try:
        response = requests.delete(f"{API_URL}{endpoint}", timeout=30)
        response.raise_for_status()
        return response.json()
    except Exception as e:
        return {"error": str(e)}


def check_backend() -> bool:
    """Check if the FastAPI backend is reachable."""
    try:
        response = requests.get(f"{API_URL}/", timeout=3)
        return response.status_code == 200
    except:
        return False


# ── SIDEBAR ───────────────────────────────────────────────────
with st.sidebar:
    # Logo / Title
    st.markdown("""
    <div style='text-align:center; padding: 20px 0 10px;'>
        <div style='font-size:36px;'>🧠</div>
        <div style='font-size:22px; font-weight:800;
                    background:linear-gradient(135deg,#7c3aed,#06b6d4);
                    -webkit-background-clip:text;
                    -webkit-text-fill-color:transparent;'>
            Nexus AI
        </div>
        <div style='color:#64748b; font-size:11px;'>Personal Knowledge Assistant</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # Backend status indicator
    backend_ok = check_backend()
    if backend_ok:
        st.markdown("🟢 **Backend:** Online")
    else:
        st.markdown("🔴 **Backend:** Offline")
        st.error("Start backend: `uvicorn api.main:app --reload`")

    st.markdown("---")

    # API Key Setup
    st.markdown("### 🔑 Setup")
    api_key_input = st.text_input(
        "Gemini API Key",
        value=st.session_state.api_key,
        type="password",
        placeholder="AIza...",
        help="Free key at: aistudio.google.com"
    )

    if api_key_input and api_key_input != st.session_state.api_key:
        # User entered/changed API key — initialize the engine
        with st.spinner("Initializing AI engine..."):
            result = api_post("/api/init", data={"api_key": api_key_input})
            if "error" not in result:
                st.session_state.api_key = api_key_input
                st.session_state.initialized = True
                st.success("✅ AI Engine Ready!")
            else:
                st.error(f"Init failed: {result['error']}")

    if st.session_state.initialized:
        st.markdown("✅ **AI Engine:** Ready")
    else:
        st.markdown("⚠️ **AI Engine:** Not initialized")

    st.markdown("---")

    # Navigation
    st.markdown("### 📍 Navigation")

    if st.button("💬 Chat", use_container_width=True):
        st.session_state.page = "chat"
    if st.button("📚 Documents", use_container_width=True):
        st.session_state.page = "documents"
    if st.button("📊 Research Report", use_container_width=True):
        st.session_state.page = "report"
    if st.button("📈 Dashboard", use_container_width=True):
        st.session_state.page = "dashboard"

    st.markdown("---")

    # New chat button
    if st.button("🗑️ New Chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.session_id = None
        st.rerun()  # Force UI refresh


# ══════════════════════════════════════════════════════════════
# PAGE: CHAT
# ══════════════════════════════════════════════════════════════
if st.session_state.page == "chat":

    st.markdown("## 💬 Chat with Your Knowledge Base")

    if not st.session_state.initialized:
        st.info("👈 Enter your Gemini API key in the sidebar to start chatting.")
        st.stop()  # Stop rendering the rest of the page

    # Check if any documents exist
    stats = api_get("/api/stats")
    if "error" not in stats and stats.get("total_documents", 0) == 0:
        st.warning("⚠️ No documents in your knowledge base yet. Upload documents first in the **Documents** page.")

    # ── CHAT HISTORY DISPLAY ─────────────────────────────────
    # Render all previous messages in the session
    chat_container = st.container()

    with chat_container:
        for message in st.session_state.messages:
            if message["role"] == "user":
                st.markdown(f"""
                <div class='user-bubble'>
                    <strong>You</strong><br/>{message['content']}
                </div>
                """, unsafe_allow_html=True)
            else:
                # AI message with sources
                st.markdown(f"""
                <div class='ai-bubble'>
                    <strong>🧠 Nexus AI</strong><br/>{message['content']}
                </div>
                """, unsafe_allow_html=True)

                # Show sources if available
                if message.get("sources"):
                    source_chips = " ".join([
                        f"<span class='source-chip'>📄 {s['filename']}</span>"
                        for s in message["sources"]
                    ])
                    st.markdown(f"Sources: {source_chips}", unsafe_allow_html=True)

    # ── CHAT INPUT ────────────────────────────────────────────
    # st.chat_input() = input bar pinned to bottom of page
    # Only available in Streamlit 1.23+
    user_input = st.chat_input("Ask anything about your documents...")

    if user_input:
        # Add user message to history
        st.session_state.messages.append({
            "role": "user",
            "content": user_input
        })

        # Call API
        with st.spinner("🧠 Thinking..."):
            result = api_post(
                "/api/chat",
                json={
                    "question": user_input,
                    "session_id": st.session_state.session_id
                }
            )

        if "error" in result:
            st.error(result["error"])
        else:
            # Save session ID for conversation continuity
            st.session_state.session_id = result.get("session_id")

            # Add AI response to history
            st.session_state.messages.append({
                "role": "assistant",
                "content": result["answer"],
                "sources": result.get("sources", []),
                "confidence": result.get("confidence", "")
            })

        # Rerun to refresh the chat display
        st.rerun()


# ══════════════════════════════════════════════════════════════
# PAGE: DOCUMENTS
# ══════════════════════════════════════════════════════════════
elif st.session_state.page == "documents":

    st.markdown("## 📚 Knowledge Base Documents")

    if not st.session_state.initialized:
        st.info("👈 Enter your Gemini API key in the sidebar first.")
        st.stop()

    # ── UPLOAD SECTION ────────────────────────────────────────
    st.markdown("### ➕ Add Documents")

    upload_tab, url_tab = st.tabs(["📁 Upload File", "🌐 From URL"])

    with upload_tab:
        uploaded_files = st.file_uploader(
            "Upload PDFs or text files",
            type=["pdf", "txt", "md"],
            accept_multiple_files=True,  # Allow multiple files at once
            help="Max 10MB per file"
        )

        if uploaded_files:
            if st.button(f"📥 Index {len(uploaded_files)} file(s)"):
                progress = st.progress(0)
                results = []

                for i, file in enumerate(uploaded_files):
                    with st.spinner(f"Processing {file.name}..."):
                        response = requests.post(
                            f"{API_URL}/api/documents/upload",
                            files={"file": (file.name, file.getvalue(), file.type)},
                            timeout=120
                        )
                        if response.status_code == 200:
                            data = response.json()
                            results.append(f"✅ {file.name} — {data['chunk_count']} chunks")
                        else:
                            results.append(f"❌ {file.name} — Failed")

                    progress.progress((i + 1) / len(uploaded_files))

                for r in results:
                    st.write(r)
                st.success("Done! Documents are now searchable.")
                st.rerun()

    with url_tab:
        url_input = st.text_input("Enter a URL to scrape and index", placeholder="https://...")

        if url_input and st.button("🌐 Index URL"):
            with st.spinner(f"Fetching and indexing {url_input}..."):
                # Send URL as a text file
                result = api_post(
                    "/api/documents/upload",
                    files={
                        "file": ("webpage.url", url_input.encode(), "text/plain")
                    }
                )
            if "error" not in result:
                st.success(f"✅ Indexed {url_input}")
                st.rerun()
            else:
                st.error(result["error"])

    st.markdown("---")

    # ── EXISTING DOCUMENTS ────────────────────────────────────
    st.markdown("### 📋 Indexed Documents")

    docs_result = api_get("/api/documents")

    if "error" in docs_result:
        st.error(docs_result["error"])
    elif not docs_result.get("documents"):
        st.info("No documents uploaded yet. Upload your first document above!")
    else:
        for doc in docs_result["documents"]:
            col1, col2, col3, col4 = st.columns([3, 1, 1, 1])

            with col1:
                icon = "📄" if doc["file_type"] == "pdf" else "📝"
                st.markdown(f"**{icon} {doc['filename']}**")
                st.caption(f"Uploaded: {doc['uploaded_at'][:10]}")

            with col2:
                st.markdown(f"**{doc['chunk_count']}** chunks")

            with col3:
                if st.button("📋 Summary", key=f"sum_{doc['filename']}"):
                    with st.spinner("Generating summary..."):
                        summary = api_get(f"/api/documents/{doc['filename']}/summary")
                    if "error" not in summary:
                        st.text_area("Summary", summary["summary"], height=200)

            with col4:
                if st.button("🗑️ Delete", key=f"del_{doc['filename']}"):
                    result = api_delete(f"/api/documents/{doc['filename']}")
                    if "error" not in result:
                        st.success(f"Deleted {doc['filename']}")
                        st.rerun()

            st.markdown("---")


# ══════════════════════════════════════════════════════════════
# PAGE: RESEARCH REPORT
# ══════════════════════════════════════════════════════════════
elif st.session_state.page == "report":

    st.markdown("## 📊 Research Report Generator")
    st.markdown("Generate a structured research report from your knowledge base.")

    if not st.session_state.initialized:
        st.info("👈 Enter your Gemini API key first.")
        st.stop()

    topic = st.text_input("Research Topic", placeholder="e.g., Machine Learning trends in 2026")

    st.markdown("### Research Questions")
    st.caption("Add up to 5 questions. The AI will answer each and synthesize a report.")

    # Dynamic question list using session state
    if "report_questions" not in st.session_state:
        st.session_state.report_questions = [""]

    questions = []
    for i, q in enumerate(st.session_state.report_questions):
        q_input = st.text_input(
            f"Question {i+1}",
            value=q,
            key=f"q_{i}",
            placeholder="e.g., What are the main findings?"
        )
        questions.append(q_input)

    col1, col2 = st.columns(2)
    with col1:
        if st.button("➕ Add Question") and len(st.session_state.report_questions) < 5:
            st.session_state.report_questions.append("")
            st.rerun()
    with col2:
        if st.button("➖ Remove Last") and len(st.session_state.report_questions) > 1:
            st.session_state.report_questions.pop()
            st.rerun()

    st.markdown("---")

    if st.button("🚀 Generate Report", use_container_width=True):
        valid_questions = [q for q in questions if q.strip()]

        if not topic:
            st.error("Please enter a research topic")
        elif not valid_questions:
            st.error("Please enter at least one question")
        else:
            with st.spinner(f"Generating report on '{topic}'... This may take 1-2 minutes."):
                result = api_post(
                    "/api/reports/generate",
                    json={
                        "topic": topic,
                        "questions": valid_questions,
                        "format": "markdown"
                    }
                )

            if "error" in result:
                st.error(result["error"])
            else:
                st.markdown("### 📄 Generated Report")
                st.markdown(result["report"])

                # Download button
                st.download_button(
                    "📥 Download Report",
                    data=result["report"],
                    file_name=f"nexus_report_{topic[:30].replace(' ','_')}.md",
                    mime="text/markdown"
                )


# ══════════════════════════════════════════════════════════════
# PAGE: DASHBOARD
# ══════════════════════════════════════════════════════════════
elif st.session_state.page == "dashboard":

    st.markdown("## 📈 Knowledge Base Dashboard")

    if not st.session_state.initialized:
        st.info("👈 Enter your Gemini API key first.")
        st.stop()

    # Fetch stats from API
    stats = api_get("/api/stats")
    db_stats_result = api_get("/api/documents")

    col1, col2, col3 = st.columns(3)

    with col1:
        docs = stats.get("total_documents", 0) if "error" not in stats else "—"
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-value'>{docs}</div>
            <div class='metric-label'>Documents Indexed</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        chunks = stats.get("total_chunks", 0) if "error" not in stats else "—"
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-value'>{chunks}</div>
            <div class='metric-label'>Text Chunks in Vector DB</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        msgs = len(st.session_state.messages)
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-value'>{msgs}</div>
            <div class='metric-label'>Messages This Session</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # Architecture diagram
    st.markdown("### 🏗️ System Architecture")
    st.markdown("""
    ```
    ┌─────────────────────────────────────────────────────────┐
    │                    Nexus AI System                      │
    ├─────────────────────────────────────────────────────────┤
    │                                                         │
    │  Streamlit UI  →  FastAPI Backend  →  RAG Engine       │
    │  (This UI)         (Port 8000)         (Core)          │
    │                         │                │             │
    │                         ▼                ▼             │
    │                    SQLite DB        ChromaDB           │
    │                    (History,        (Vectors,          │
    │                     Metadata)       Embeddings)        │
    │                                         │             │
    │                                         ▼             │
    │                                   Google Gemini       │
    │                                   (LLM + Embeddings)  │
    └─────────────────────────────────────────────────────────┘
    ```
    """)

    st.markdown("### 📚 Indexed Sources")
    if "error" not in stats and stats.get("sources"):
        for source in stats["sources"]:
            st.markdown(f"- 📄 `{source}`")
    else:
        st.info("No documents indexed yet.")
