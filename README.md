# 🧠 Nexus AI — Personal Knowledge Base + RAG Research Assistant

> Upload your documents → Ask questions → Get AI answers grounded in your own knowledge base.

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-0.111+-green?style=flat-square&logo=fastapi)
![LangChain](https://img.shields.io/badge/LangChain-0.2+-yellow?style=flat-square)
![ChromaDB](https://img.shields.io/badge/ChromaDB-0.5+-purple?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35+-red?style=flat-square&logo=streamlit)
![Gemini](https://img.shields.io/badge/Gemini-AI-4285F4?style=flat-square&logo=google)

---

## 🎯 What Is This?

Nexus AI implements **RAG (Retrieval Augmented Generation)** — the most in-demand AI engineering pattern in 2026. Unlike ChatGPT which uses generic training data, Nexus AI answers questions using **only your uploaded documents** — PDFs, text files, markdown, or scraped web pages.

**Real-world use cases:**
- Chat with your research papers
- Query your internal company docs
- Build a personal study assistant
- Create a domain-specific Q&A system

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        Nexus AI System                          │
├────────────────────┬────────────────────────────────────────────┤
│   Streamlit UI     │          FastAPI Backend (Port 8000)       │
│   (frontend/)      │          (api/main.py)                     │
│                    │               │                            │
│   • Chat interface │          ┌────▼────────────────┐          │
│   • Document mgmt  │          │    RAG Engine        │          │
│   • Report gen     │          │    (core/rag_engine) │          │
│   • Dashboard      │          └────┬────────┬────────┘          │
│                    │               │        │                    │
│                    │          ┌────▼──┐  ┌──▼────────┐         │
│                    │          │SQLite │  │ ChromaDB  │         │
│                    │          │(meta) │  │ (vectors) │         │
│                    │          └───────┘  └─────┬─────┘         │
│                    │                           │                │
│                    │                    ┌──────▼──────┐        │
│                    │                    │ Google      │        │
│                    │                    │ Gemini AI   │        │
│                    │                    │ (LLM + Emb) │        │
│                    │                    └─────────────┘        │
└────────────────────┴────────────────────────────────────────────┘
```

---

## 🛠️ Tech Stack

| Layer | Technology | Purpose |
|---|---|---|
| **LLM** | Google Gemini 1.5 Flash | Answer generation |
| **Embeddings** | Google Embedding-001 | Text → vectors |
| **Vector DB** | ChromaDB | Semantic similarity search |
| **AI Framework** | LangChain | RAG pipeline orchestration |
| **Backend** | FastAPI + Uvicorn | Async REST API + WebSocket |
| **Database** | SQLite + SQLAlchemy | Chat history + metadata |
| **Document Processing** | PyPDF2, BeautifulSoup, httpx | Multi-format ingestion |
| **Frontend** | Streamlit | Interactive web UI |
| **Language** | Python 3.10+ | Everything |

---

## 📁 Project Structure

```
nexus-ai/
├── api/
│   ├── __init__.py
│   └── main.py              # FastAPI server, REST endpoints, WebSocket
├── core/
│   ├── __init__.py
│   ├── rag_engine.py        # RAG pipeline — LangChain chains + Gemini
│   ├── vector_store.py      # ChromaDB abstraction layer
│   └── document_processor.py # PDF/TXT/URL → clean text
├── database/
│   ├── __init__.py
│   └── db.py                # SQLAlchemy models + DatabaseManager
├── frontend/
│   └── app.py               # Streamlit multi-page UI
├── requirements.txt
└── README.md
```

---

## ⚡ Quick Start

### 1. Clone & Install
```bash
git clone https://github.com/Rohit30Confluence/nexus-ai.git
cd nexus-ai
pip install -r requirements.txt
```

### 2. Get Free Gemini API Key
1. Go to [aistudio.google.com](https://aistudio.google.com)
2. Sign in → **Get API Key** → **Create API Key**
3. Copy the key (starts with `AIza...`)

### 3. Start the Backend
```bash
uvicorn api.main:app --reload --port 8000
```
API docs auto-generated at: **http://localhost:8000/docs**

### 4. Start the Frontend (new terminal)
```bash
streamlit run frontend/app.py
```
Open: **http://localhost:8501**

### 5. Use It
1. Paste your API key in the sidebar
2. Go to **Documents** → Upload PDFs / paste URLs
3. Go to **Chat** → Ask questions about your docs!

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Health check |
| `POST` | `/api/init` | Initialize with API key |
| `POST` | `/api/documents/upload` | Upload + index document |
| `GET` | `/api/documents` | List all documents |
| `DELETE` | `/api/documents/{name}` | Delete a document |
| `GET` | `/api/documents/{name}/summary` | AI summary of document |
| `POST` | `/api/chat` | Ask a question (full response) |
| `POST` | `/api/chat/stream` | Ask a question (SSE streaming) |
| `GET` | `/api/stats` | Knowledge base statistics |
| `POST` | `/api/reports/generate` | Generate research report |
| `WS` | `/ws/chat` | WebSocket real-time chat |

---

## 🧠 Key Concepts Implemented

- **RAG Pipeline** — Retrieval Augmented Generation with source citations
- **Vector Embeddings** — Semantic similarity search with ChromaDB
- **Async Python** — Full async/await throughout FastAPI backend
- **WebSocket Streaming** — Real-time token streaming (like ChatGPT)
- **Strategy Pattern** — Pluggable document processors (PDF/TXT/URL)
- **Repository Pattern** — Database abstraction with SQLAlchemy
- **Dependency Injection** — FastAPI's Depends() system
- **LangChain LCEL** — Composable AI pipelines with | operator
- **Pydantic v2** — Request/response validation
- **SSE Streaming** — Server-Sent Events for progressive responses

---

## 👤 Author

**Rohit Dinde**
B.E. Computer Engineering · Sinhgad College of Engineering, Pune · 2025

🔗 [LinkedIn](https://linkedin.com/in/rohitdinde) · 🐙 [GitHub](https://github.com/Rohit30Confluence) · 🌐 [Portfolio](https://rohit30confluence.github.io)
