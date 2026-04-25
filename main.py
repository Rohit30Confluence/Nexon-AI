# ============================================================
# api/main.py — FastAPI Backend Server
#
# FastAPI is a modern Python web framework for building APIs.
# It's significantly faster than Flask/Django for async workloads.
#
# KEY FEATURES WE USE:
#   - Async endpoints (async def) — handle 1000s of requests concurrently
#   - WebSocket support — real-time bidirectional communication
#   - Pydantic models — automatic request/response validation
#   - Auto-generated docs — visit /docs for interactive API explorer
#   - CORS — allows browser to call this API
#
# KEY CONCEPTS:
#   - REST API vs WebSocket
#   - Async programming patterns
#   - Dependency injection
#   - HTTP status codes
#   - Pydantic validation
#
# HOW TO RUN:
#   uvicorn api.main:app --reload --port 8000
# ============================================================

import asyncio
import json
import os
from contextlib import asynccontextmanager
from datetime import datetime
from typing import List, Optional

# FastAPI and friends
from fastapi import (
    FastAPI, File, Form, UploadFile,
    WebSocket, WebSocketDisconnect,
    HTTPException, Depends, BackgroundTasks,
    status
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

# Database
from database.db import DatabaseManager, ChatSession, Document as DBDocument

# AI Engine
from core.rag_engine import RAGEngine
from core.document_processor import DocumentProcessor


# ── PYDANTIC MODELS (Request/Response Schemas) ────────────────
# Pydantic models define the SHAPE of data going in/out of our API.
# FastAPI automatically validates requests against these models.
# Invalid data = 422 error with helpful message (no extra code needed!)

class ChatMessage(BaseModel):
    """Schema for incoming chat messages."""
    question: str = Field(..., min_length=1, max_length=2000,
                          description="The question to ask")
    session_id: Optional[str] = Field(None, description="Chat session ID for history")

    # Pydantic validators can add custom validation:
    # @validator('question')
    # def question_must_be_meaningful(cls, v):
    #     if len(v.split()) < 2:
    #         raise ValueError('Question too short')
    #     return v


class ChatResponse(BaseModel):
    """Schema for chat responses."""
    answer: str
    sources: List[dict]
    confidence: str
    session_id: str
    timestamp: str


class DocumentInfo(BaseModel):
    """Schema for document metadata."""
    filename: str
    chunk_count: int
    uploaded_at: str
    file_type: str


class ReportRequest(BaseModel):
    """Schema for report generation requests."""
    topic: str = Field(..., min_length=3)
    questions: List[str] = Field(..., min_items=1, max_items=10)
    format: str = Field("markdown", pattern="^(markdown|plain)$")


class KnowledgeBaseStats(BaseModel):
    """Schema for knowledge base statistics."""
    total_documents: int
    total_chunks: int
    sources: List[str]


# ── GLOBAL STATE ──────────────────────────────────────────────
# In a real production app, you'd use dependency injection containers.
# For this project, we use module-level globals (simpler to understand).

rag_engine: Optional[RAGEngine] = None
db_manager: DatabaseManager = DatabaseManager()
active_connections: List[WebSocket] = []  # Track WebSocket connections


# ── LIFESPAN (Startup/Shutdown) ───────────────────────────────
# @asynccontextmanager + lifespan = FastAPI's modern way to run
# startup and shutdown code.
# The yield separates startup (before) from shutdown (after).

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize resources on startup, clean up on shutdown."""
    # STARTUP
    print("🚀 Nexus AI server starting...")
    db_manager.initialize()     # Create database tables if they don't exist
    print("✅ Database initialized")
    print("📡 Server ready at http://localhost:8000")
    print("📖 API docs at http://localhost:8000/docs")

    yield  # Server is running (all requests handled between startup and shutdown)

    # SHUTDOWN
    print("🛑 Nexus AI server shutting down...")
    for connection in active_connections:
        await connection.close()
    print("✅ All WebSocket connections closed")


# ── FASTAPI APP INITIALIZATION ────────────────────────────────
app = FastAPI(
    title="Nexus AI API",
    description="Personal Knowledge Base + RAG Research Assistant",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",          # Swagger UI at /docs
    redoc_url="/redoc"         # ReDoc at /redoc
)

# ── CORS MIDDLEWARE ────────────────────────────────────────────
# CORS = Cross-Origin Resource Sharing
# Browsers block requests to different domains by default (security).
# We must explicitly allow our Streamlit frontend to call this API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501", "https://*.streamlit.app"],
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE"],
    allow_headers=["*"],
)


# ── DEPENDENCY INJECTION ──────────────────────────────────────
# FastAPI's Depends() system — inject dependencies into endpoints.
# This ensures the RAG engine is initialized before any endpoint uses it.

async def get_rag_engine() -> RAGEngine:
    """
    FastAPI dependency that returns the RAG engine.
    Raises 503 if not initialized (no API key provided yet).
    """
    global rag_engine
    if rag_engine is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="RAG engine not initialized. POST /api/init with your API key first."
        )
    return rag_engine


# ── ROUTES ────────────────────────────────────────────────────
# Routes = URL paths and their handler functions.
# Decorators like @app.post("/path") register the handler.

# ── ROOT ──────────────────────────────────────────────────────
@app.get("/", tags=["Health"])
async def root():
    """Health check endpoint. Returns server status."""
    return {
        "service": "Nexus AI",
        "status": "running",
        "version": "1.0.0",
        "docs": "/docs",
        "engine_ready": rag_engine is not None
    }


# ── INITIALIZATION ────────────────────────────────────────────
@app.post("/api/init", tags=["Setup"])
async def initialize_engine(api_key: str = Form(...)):
    """
    Initialize the RAG engine with a Gemini API key.

    This must be called before any other AI endpoints.
    The API key is used to authenticate with Google Gemini.

    Form(...) = required form field (not JSON body)
    """
    global rag_engine

    if not api_key.startswith("AIza"):
        raise HTTPException(
            status_code=400,
            detail="Invalid API key format. Gemini keys start with 'AIza'"
        )

    try:
        rag_engine = RAGEngine(api_key=api_key)
        return {"status": "success", "message": "RAG engine initialized"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── DOCUMENT UPLOAD ───────────────────────────────────────────
@app.post("/api/documents/upload", tags=["Documents"], response_model=DocumentInfo)
async def upload_document(
    file: UploadFile = File(...),
    background_tasks: BackgroundTasks = BackgroundTasks(),
    engine: RAGEngine = Depends(get_rag_engine)
):
    """
    Upload and index a document into the knowledge base.

    UploadFile = FastAPI's file upload object
    BackgroundTasks = run tasks after response is sent (non-blocking)
    Depends(get_rag_engine) = inject the RAG engine dependency

    FLOW:
    1. Receive file
    2. Validate type and size
    3. Extract text
    4. Add to vector store
    5. Save metadata to DB
    6. Return document info
    """
    # Validate file type
    allowed_types = {"application/pdf", "text/plain", "text/markdown"}
    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type: {file.content_type}. Allowed: PDF, TXT, MD"
        )

    # Validate file size (max 10MB)
    MAX_SIZE = 10 * 1024 * 1024  # 10 MB in bytes
    content = await file.read()  # Read file bytes
    if len(content) > MAX_SIZE:
        raise HTTPException(
            status_code=413,
            detail=f"File too large: {len(content)/1024/1024:.1f}MB. Max: 10MB"
        )

    # Determine file type for processing
    file_type = "pdf" if file.content_type == "application/pdf" else "text"

    try:
        # Add document to vector store (this does embedding + indexing)
        result = await engine.add_document(
            content=content,
            filename=file.filename,
            file_type=file_type
        )

        # Save document metadata to SQLite database
        doc_record = db_manager.save_document(
            filename=file.filename,
            chunk_count=result["chunk_count"],
            file_type=file_type
        )

        return DocumentInfo(
            filename=file.filename,
            chunk_count=result["chunk_count"],
            uploaded_at=doc_record.created_at.isoformat(),
            file_type=file_type
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to process document: {str(e)}")


# ── CHAT ENDPOINT (REST) ───────────────────────────────────────
@app.post("/api/chat", tags=["Chat"], response_model=ChatResponse)
async def chat(
    message: ChatMessage,
    engine: RAGEngine = Depends(get_rag_engine)
):
    """
    Ask a question and get a full answer (non-streaming).

    For streaming responses, use the WebSocket endpoint instead.
    """
    # Get or create a chat session
    session_id = message.session_id or db_manager.create_session()

    try:
        result = await engine.query(message.question)

        # Save to chat history
        db_manager.save_message(
            session_id=session_id,
            role="user",
            content=message.question
        )
        db_manager.save_message(
            session_id=session_id,
            role="assistant",
            content=result.answer
        )

        return ChatResponse(
            answer=result.answer,
            sources=result.sources,
            confidence=result.confidence,
            session_id=session_id,
            timestamp=datetime.utcnow().isoformat()
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── STREAMING CHAT ENDPOINT (SSE) ─────────────────────────────
@app.post("/api/chat/stream", tags=["Chat"])
async def chat_stream(
    message: ChatMessage,
    engine: RAGEngine = Depends(get_rag_engine)
):
    """
    Stream chat response using Server-Sent Events (SSE).

    SSE = HTTP streaming where server pushes data to client.
    Simpler than WebSocket for one-directional streaming.

    StreamingResponse iterates our async generator and sends
    each chunk immediately to the client.
    """
    async def generate():
        """Async generator that yields SSE-formatted data."""
        async for token in engine.query_stream(message.question):
            # SSE format: "data: <payload>\n\n"
            # data: prefix is required by SSE spec
            yield f"data: {json.dumps({'token': token})}\n\n"
        # Signal stream completion
        yield f"data: {json.dumps({'done': True})}\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",        # Don't cache streaming response
            "X-Accel-Buffering": "no"            # Disable nginx buffering
        }
    )


# ── WEBSOCKET ENDPOINT ────────────────────────────────────────
@app.websocket("/ws/chat")
async def websocket_chat(websocket: WebSocket):
    """
    WebSocket endpoint for real-time bidirectional chat.

    WEBSOCKET vs HTTP:
    HTTP:      Client → Request → Server → Response (then connection closes)
    WebSocket: Client ↔ Server (persistent connection, both can send anytime)

    FLOW:
    1. Client connects to ws://localhost:8000/ws/chat
    2. Client sends JSON: {"question": "...", "api_key": "..."}
    3. Server streams tokens back as they're generated
    4. Server sends {"done": true} when complete
    5. Connection stays open for next question
    """
    await websocket.accept()  # Accept the WebSocket handshake
    active_connections.append(websocket)

    try:
        while True:  # Keep connection alive, handle multiple messages
            # Wait for a message from the client
            # .receive_json() parses JSON automatically
            data = await websocket.receive_json()

            question = data.get("question", "")
            api_key = data.get("api_key", "")

            if not question:
                await websocket.send_json({"error": "Question is required"})
                continue

            # Initialize engine if needed (or use existing)
            global rag_engine
            if rag_engine is None and api_key:
                rag_engine = RAGEngine(api_key=api_key)
            elif rag_engine is None:
                await websocket.send_json({"error": "API key required. Send it with first message."})
                continue

            # Stream tokens back to client
            async for token in rag_engine.query_stream(question):
                await websocket.send_json({"token": token, "done": False})

            # Signal completion
            await websocket.send_json({"token": "", "done": True})

    except WebSocketDisconnect:
        # Client disconnected (normal — browser closed, navigated away, etc.)
        active_connections.remove(websocket)
        print(f"WebSocket client disconnected. Active: {len(active_connections)}")

    except Exception as e:
        # Unexpected error — send error message then close
        await websocket.send_json({"error": str(e)})
        active_connections.remove(websocket)


# ── DOCUMENTS LIST ────────────────────────────────────────────
@app.get("/api/documents", tags=["Documents"])
async def list_documents():
    """Return list of all uploaded documents with metadata."""
    documents = db_manager.get_all_documents()
    return {"documents": [
        {
            "filename": d.filename,
            "chunk_count": d.chunk_count,
            "file_type": d.file_type,
            "uploaded_at": d.created_at.isoformat()
        }
        for d in documents
    ]}


# ── DOCUMENT DELETE ───────────────────────────────────────────
@app.delete("/api/documents/{filename}", tags=["Documents"])
async def delete_document(
    filename: str,
    engine: RAGEngine = Depends(get_rag_engine)
):
    """Delete a document from both vector store and database."""
    # Delete from vector store
    deleted_chunks = engine.vector_store.delete_document(filename)

    # Delete from database
    db_manager.delete_document(filename)

    return {
        "status": "deleted",
        "filename": filename,
        "chunks_removed": deleted_chunks
    }


# ── DOCUMENT SUMMARY ──────────────────────────────────────────
@app.get("/api/documents/{filename}/summary", tags=["Documents"])
async def get_document_summary(
    filename: str,
    engine: RAGEngine = Depends(get_rag_engine)
):
    """Generate an AI summary of a specific document."""
    summary = await engine.generate_summary(filename)
    return {"filename": filename, "summary": summary}


# ── REPORT GENERATION ─────────────────────────────────────────
@app.post("/api/reports/generate", tags=["Reports"])
async def generate_report(
    request: ReportRequest,
    engine: RAGEngine = Depends(get_rag_engine)
):
    """
    Generate a research report by synthesizing answers to multiple questions.

    This is a SLOW endpoint (30-120 seconds depending on question count).
    In production, you'd use a background task queue (Celery + Redis).
    """
    try:
        report = await engine.generate_report(
            topic=request.topic,
            questions=request.questions
        )
        return {
            "topic": request.topic,
            "report": report,
            "generated_at": datetime.utcnow().isoformat(),
            "question_count": len(request.questions)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── KNOWLEDGE BASE STATS ──────────────────────────────────────
@app.get("/api/stats", tags=["Knowledge Base"], response_model=KnowledgeBaseStats)
async def get_stats(engine: RAGEngine = Depends(get_rag_engine)):
    """Return statistics about the knowledge base."""
    stats = engine.vector_store.get_stats()
    return KnowledgeBaseStats(**stats)


# ── CHAT HISTORY ──────────────────────────────────────────────
@app.get("/api/sessions/{session_id}/history", tags=["Chat"])
async def get_chat_history(session_id: str):
    """Retrieve full chat history for a session."""
    messages = db_manager.get_session_messages(session_id)
    return {
        "session_id": session_id,
        "messages": [
            {
                "role": m.role,
                "content": m.content,
                "timestamp": m.created_at.isoformat()
            }
            for m in messages
        ]
    }
