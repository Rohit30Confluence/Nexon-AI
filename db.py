# ============================================================
# database/db.py — SQLAlchemy Database Layer
#
# SQLAlchemy is the most popular Python ORM (Object Relational Mapper).
# ORM = maps Python classes to database tables.
#
# WITHOUT ORM (raw SQL):
#   cursor.execute("INSERT INTO documents VALUES (?, ?, ?)", (name, count, type))
#
# WITH ORM (SQLAlchemy):
#   doc = Document(filename=name, chunk_count=count, file_type=type)
#   session.add(doc)
#   session.commit()
#
# WHY ORM?
#   - Write Python, not SQL
#   - Works with SQLite, PostgreSQL, MySQL (just change connection string)
#   - Prevents SQL injection attacks automatically
#   - Query building is Pythonic and readable
#
# KEY CONCEPTS:
#   - Models (Python class = DB table)
#   - Session (unit of work / transaction)
#   - Relationships (foreign keys / joins)
#   - Migrations (schema changes — we use create_all for simplicity)
# ============================================================

import uuid
from datetime import datetime
from typing import List, Optional

# SQLAlchemy core components
from sqlalchemy import (
    create_engine,      # Creates the DB connection
    Column,             # Defines a column
    String,             # VARCHAR text column
    Integer,            # Integer column
    DateTime,           # Timestamp column
    Text,               # Long text column
    ForeignKey,         # Foreign key constraint
    func                # SQL functions like func.now()
)
from sqlalchemy.orm import (
    DeclarativeBase,    # Base class for all models
    Session,            # Database session (transaction unit)
    relationship,       # Define relationships between models
    sessionmaker        # Session factory
)


# ── BASE CLASS ────────────────────────────────────────────────
# All SQLAlchemy models must inherit from DeclarativeBase.
# This registers models with SQLAlchemy's metadata system.
class Base(DeclarativeBase):
    pass


# ── DATABASE MODELS ───────────────────────────────────────────
# Each class = one database table
# Each Column = one column in that table

class Document(Base):
    """
    Stores metadata about uploaded documents.

    TABLE: documents
    COLUMNS: id, filename, chunk_count, file_type, created_at

    NOTE: This stores METADATA only.
    The actual text chunks are stored in ChromaDB (vector database).
    """
    __tablename__ = "documents"

    # Primary key — unique identifier for each row
    # String with UUID format: "550e8400-e29b-41d4-a716-446655440000"
    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))

    filename = Column(String(255), nullable=False, unique=True,
                     comment="Original filename of uploaded document")

    chunk_count = Column(Integer, nullable=False, default=0,
                        comment="Number of text chunks created from this document")

    file_type = Column(String(50), nullable=False,
                      comment="pdf, text, markdown, url")

    # server_default=func.now() = database sets timestamp automatically on INSERT
    created_at = Column(DateTime, nullable=False, default=datetime.utcnow)

    # Relationship: one Document → many ChatMessage references
    # back_populates creates the reverse reference on ChatMessage
    # This is like a JOIN but handled by Python, not SQL

    def __repr__(self):
        """
        String representation — shown when you print() the object.
        Python calls __repr__ when displaying objects in console/debugger.
        """
        return f"<Document {self.filename} ({self.chunk_count} chunks)>"


class ChatSession(Base):
    """
    A conversation session — groups related messages together.

    TABLE: chat_sessions
    """
    __tablename__ = "chat_sessions"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    created_at = Column(DateTime, default=datetime.utcnow)
    title = Column(String(255), nullable=True,
                  comment="Auto-generated title from first message")

    # One session → many messages (one-to-many relationship)
    messages = relationship("ChatMessage", back_populates="session",
                           cascade="all, delete-orphan",  # Delete messages when session deleted
                           order_by="ChatMessage.created_at")

    def __repr__(self):
        return f"<ChatSession {self.id[:8]}...>"


class ChatMessage(Base):
    """
    Individual message in a chat session.

    TABLE: chat_messages
    """
    __tablename__ = "chat_messages"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))

    # ForeignKey links this to the chat_sessions table
    # "chat_sessions.id" = table_name.column_name
    session_id = Column(String(36), ForeignKey("chat_sessions.id"), nullable=False)

    role = Column(String(20), nullable=False,
                 comment="user or assistant")

    # Text = unbounded text (vs String which has max length)
    content = Column(Text, nullable=False)

    created_at = Column(DateTime, default=datetime.utcnow)

    # Reverse side of the relationship
    session = relationship("ChatSession", back_populates="messages")

    def __repr__(self):
        return f"<ChatMessage [{self.role}]: {self.content[:50]}...>"


# ── DATABASE MANAGER ──────────────────────────────────────────
class DatabaseManager:
    """
    Manages all database operations.

    PATTERN: Repository Pattern
    All DB logic lives here — other code never writes SQL directly.
    This makes it easy to:
    - Switch databases (SQLite → PostgreSQL)
    - Add caching layer
    - Write tests with mock DB

    SQLite is used here for simplicity — no server needed, single file.
    In production: PostgreSQL (replace connection string below).
    """

    def __init__(self, db_path: str = "nexus_ai.db"):
        """
        Create database engine and session factory.

        CONNECTION STRINGS:
        SQLite:     "sqlite:///nexus_ai.db"         (file-based, no server)
        PostgreSQL: "postgresql://user:pass@host/db" (production)
        MySQL:      "mysql://user:pass@host/db"

        check_same_thread=False is required for SQLite with async web servers.
        """
        self.engine = create_engine(
            f"sqlite:///{db_path}",
            connect_args={"check_same_thread": False},
            echo=False  # Set True to log all SQL queries (useful for debugging)
        )

        # Session factory — creates new Session objects
        # autocommit=False: we control when to commit transactions
        # autoflush=False: we control when to flush to DB
        self.SessionLocal = sessionmaker(
            bind=self.engine,
            autocommit=False,
            autoflush=False
        )


    def initialize(self):
        """
        Create all tables if they don't exist.

        Base.metadata.create_all() generates CREATE TABLE statements
        from our model definitions and executes them.

        IDEMPOTENT: Safe to call multiple times — won't recreate existing tables.
        """
        Base.metadata.create_all(bind=self.engine)


    def get_session(self) -> Session:
        """
        Create and return a new database session.

        IMPORTANT: Always close sessions after use!
        Unclosed sessions leak connections.
        Better: use context manager (with db_manager.get_session() as session:)
        """
        return self.SessionLocal()


    # ── DOCUMENT OPERATIONS ───────────────────────────────────

    def save_document(self, filename: str, chunk_count: int, file_type: str) -> Document:
        """Save document metadata to database."""
        with self.SessionLocal() as session:
            doc = Document(
                filename=filename,
                chunk_count=chunk_count,
                file_type=file_type
            )
            session.add(doc)        # Stage the insert
            session.commit()        # Write to disk
            session.refresh(doc)    # Reload from DB (to get auto-generated values)
            return doc


    def get_all_documents(self) -> List[Document]:
        """Return all documents ordered by upload date (newest first)."""
        with self.SessionLocal() as session:
            return session.query(Document)\
                          .order_by(Document.created_at.desc())\
                          .all()


    def get_document_by_filename(self, filename: str) -> Optional[Document]:
        """Find a document by filename. Returns None if not found."""
        with self.SessionLocal() as session:
            # .filter_by() = WHERE clause
            # .first() = return first result or None
            return session.query(Document)\
                          .filter_by(filename=filename)\
                          .first()


    def delete_document(self, filename: str) -> bool:
        """Delete document record. Returns True if found and deleted."""
        with self.SessionLocal() as session:
            doc = session.query(Document).filter_by(filename=filename).first()
            if doc:
                session.delete(doc)
                session.commit()
                return True
            return False


    # ── CHAT SESSION OPERATIONS ───────────────────────────────

    def create_session(self, title: Optional[str] = None) -> str:
        """Create a new chat session. Returns the session ID."""
        with self.SessionLocal() as session:
            chat_session = ChatSession(title=title)
            session.add(chat_session)
            session.commit()
            return chat_session.id


    def save_message(self, session_id: str, role: str, content: str) -> ChatMessage:
        """Save a chat message to a session."""
        with self.SessionLocal() as session:
            # Auto-create session if it doesn't exist
            chat_session = session.query(ChatSession).filter_by(id=session_id).first()
            if not chat_session:
                chat_session = ChatSession(id=session_id)
                session.add(chat_session)

            message = ChatMessage(
                session_id=session_id,
                role=role,
                content=content
            )
            session.add(message)
            session.commit()
            session.refresh(message)
            return message


    def get_session_messages(self, session_id: str) -> List[ChatMessage]:
        """Get all messages for a session, ordered by time."""
        with self.SessionLocal() as session:
            return session.query(ChatMessage)\
                          .filter_by(session_id=session_id)\
                          .order_by(ChatMessage.created_at.asc())\
                          .all()


    def get_all_sessions(self) -> List[ChatSession]:
        """Get all chat sessions with their message counts."""
        with self.SessionLocal() as session:
            return session.query(ChatSession)\
                          .order_by(ChatSession.created_at.desc())\
                          .all()


    def delete_session(self, session_id: str) -> bool:
        """Delete a session and all its messages (cascade)."""
        with self.SessionLocal() as session:
            chat_session = session.query(ChatSession).filter_by(id=session_id).first()
            if chat_session:
                session.delete(chat_session)  # cascade deletes messages too
                session.commit()
                return True
            return False


    def get_stats(self) -> dict:
        """Return overall database statistics."""
        with self.SessionLocal() as session:
            return {
                "total_documents": session.query(Document).count(),
                "total_sessions": session.query(ChatSession).count(),
                "total_messages": session.query(ChatMessage).count(),
            }
