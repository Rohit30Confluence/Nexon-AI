# ============================================================
# core/rag_engine.py — Retrieval Augmented Generation Engine
#
# RAG = Retrieval Augmented Generation
# This is the #1 most in-demand AI engineering pattern in 2026.
#
# HOW RAG WORKS:
#   1. User asks a question
#   2. We RETRIEVE relevant chunks from our vector database
#   3. We AUGMENT the prompt with those chunks
#   4. The LLM GENERATES an answer grounded in your documents
#
# WHY RAG > fine-tuning?
#   - No expensive training required
#   - Documents can be updated in real-time
#   - AI cites its sources (no hallucination)
#   - Works with any LLM
#
# KEY CONCEPTS IN THIS FILE:
#   - Embeddings (converting text to numbers)
#   - Vector similarity search
#   - LangChain chains and prompts
#   - Async programming (async/await)
#   - Generator functions (yield)
# ============================================================

import asyncio
from typing import AsyncGenerator, List, Optional
from dataclasses import dataclass

# LangChain — the most popular AI orchestration framework
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# Our custom modules
from core.vector_store import VectorStore
from core.document_processor import DocumentProcessor


# ── DATA CLASSES ─────────────────────────────────────────────
# @dataclass is a Python decorator that auto-generates
# __init__, __repr__, __eq__ methods from class fields.
# Cleaner than writing full classes for data containers.

@dataclass
class RAGResult:
    """Structured result from a RAG query."""
    answer: str                    # The AI-generated answer
    sources: List[dict]            # Source documents used
    confidence: str                # high / medium / low
    query: str                     # The original question


@dataclass
class DocumentChunk:
    """A chunk of text from a document with metadata."""
    content: str
    source: str                    # Filename or URL
    page: Optional[int] = None     # Page number (for PDFs)
    chunk_id: Optional[str] = None


# ── RAG ENGINE ────────────────────────────────────────────────
class RAGEngine:
    """
    The core intelligence of Nexus AI.

    Orchestrates the full RAG pipeline:
    Document → Chunks → Embeddings → Vector DB → Retrieval → LLM → Answer

    DESIGN PATTERN: Dependency Injection
    We pass dependencies (vector_store, processor) into the constructor
    rather than creating them inside. This makes the class:
    - Testable (can mock dependencies)
    - Flexible (swap implementations easily)
    - Explicit (dependencies are obvious)
    """

    def __init__(self, api_key: str):
        """
        Initialize the RAG engine with all components.

        WHAT IS __init__?
        The constructor — runs when you do: engine = RAGEngine(api_key)
        Sets up everything the class needs to operate.
        """
        self.api_key = api_key

        # ── LLM Setup ─────────────────────────────────────────
        # The Large Language Model — the brain that generates answers
        # temperature=0.3: slightly creative but mostly factual
        # streaming=True: enables word-by-word streaming (like ChatGPT)
        self.llm = ChatGoogleGenerativeAI(
            model="gemini-1.5-flash",
            google_api_key=api_key,
            temperature=0.3,
            streaming=True,
        )

        # ── Embeddings Setup ──────────────────────────────────
        # Embeddings convert text → dense numerical vectors
        # Similar text → similar vectors → can find related content
        #
        # Example:
        # "Python programming" → [0.234, -0.891, 0.123, ...]  (768 numbers)
        # "coding in Python"   → [0.241, -0.876, 0.118, ...]  (very close!)
        # "pizza recipe"       → [-0.432, 0.234, -0.891, ...] (very different)
        self.embeddings = GoogleGenerativeAIEmbeddings(
            model="models/embedding-001",
            google_api_key=api_key
        )

        # ── Text Splitter ─────────────────────────────────────
        # Documents are too long to feed to an LLM directly.
        # We split them into overlapping chunks.
        #
        # chunk_size=1000: each chunk is ~1000 characters
        # chunk_overlap=200: chunks share 200 chars with neighbors
        # Why overlap? Prevents losing context at chunk boundaries.
        #
        # RecursiveCharacterTextSplitter tries to split at:
        # paragraphs → sentences → words → characters (in that order)
        # This preserves semantic meaning better than hard splits.
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            separators=["\n\n", "\n", ". ", " ", ""]
        )

        # ── Sub-components ────────────────────────────────────
        self.vector_store = VectorStore(self.embeddings)
        self.processor = DocumentProcessor()

        # ── Prompt Template ───────────────────────────────────
        # A structured prompt that tells the LLM HOW to answer.
        # {context} = retrieved document chunks (inserted at runtime)
        # {question} = the user's question (inserted at runtime)
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", """You are Nexus AI, an intelligent research assistant.
Answer questions ONLY based on the provided context documents.
Be precise, cite specific information, and acknowledge uncertainty.

If the context doesn't contain enough information, say:
"I don't have enough information in the uploaded documents to answer this fully."

Always structure your answer clearly with:
- Direct answer first
- Supporting evidence from context
- Confidence level (High/Medium/Low)

Context documents:
{context}"""),
            ("human", "{question}")
        ])

        # ── LangChain Chain ───────────────────────────────────
        # A "chain" is a pipeline of operations connected with |
        # This is the LangChain Expression Language (LCEL)
        #
        # Flow: question → retrieve context → format prompt → LLM → parse output
        self.chain = (
            {
                # RunnablePassthrough() passes the question through unchanged
                "question": RunnablePassthrough(),
                # lambda retrieves context from vector store for the question
                "context": lambda q: self._format_context(
                    self.vector_store.similarity_search(q, k=5)
                )
            }
            | self.prompt          # Insert into prompt template
            | self.llm             # Send to Gemini
            | StrOutputParser()    # Convert output to plain string
        )


    async def add_document(self, content: str, filename: str, file_type: str) -> dict:
        """
        Process and index a document into the vector store.

        async def = asynchronous function
        await = pause here until the async operation completes
        This allows multiple documents to be processed concurrently
        without blocking the server.

        RETURNS:
            dict with chunk_count and status
        """
        # Process document based on type
        # This handles PDF, TXT, URL etc.
        processed_text = await self.processor.process(content, file_type)

        # Split into chunks
        # .create_documents() returns list of LangChain Document objects
        # Each Document has .page_content and .metadata
        chunks = self.text_splitter.create_documents(
            texts=[processed_text],
            metadatas=[{"source": filename, "file_type": file_type}]
        )

        # Add chunks to vector store
        # This embeds each chunk and stores in ChromaDB
        chunk_ids = await self.vector_store.add_documents(chunks)

        return {
            "status": "success",
            "filename": filename,
            "chunk_count": len(chunks),
            "chunk_ids": chunk_ids
        }


    async def query_stream(self, question: str) -> AsyncGenerator[str, None]:
        """
        Stream an AI answer word-by-word (like ChatGPT typing effect).

        AsyncGenerator[str, None] means:
        - This is an async generator function
        - It yields strings one at a time
        - None is the return type when exhausted

        HOW STREAMING WORKS:
        Instead of waiting for the full response, we get tokens
        (words/subwords) as the LLM generates them.
        The UI displays each token immediately → feels much faster.

        Usage:
            async for token in engine.query_stream("What is Python?"):
                print(token, end="", flush=True)
        """
        try:
            # .astream() = async version of stream
            # Yields tokens as they're generated
            async for token in self.chain.astream(question):
                yield token          # yield = send token to caller, then continue
                await asyncio.sleep(0)  # Let other async tasks run (cooperative multitasking)

        except Exception as e:
            yield f"\n\n❌ Error: {str(e)}"


    async def query(self, question: str) -> RAGResult:
        """
        Non-streaming query — waits for full answer.
        Used for report generation and API endpoints.
        """
        # Retrieve relevant chunks first (for source citation)
        relevant_docs = self.vector_store.similarity_search(question, k=5)

        # Build full answer by collecting all stream tokens
        full_answer = ""
        async for token in self.query_stream(question):
            full_answer += token

        # Determine confidence based on number of relevant sources found
        # More relevant sources = higher confidence
        if len(relevant_docs) >= 4:
            confidence = "High"
        elif len(relevant_docs) >= 2:
            confidence = "Medium"
        else:
            confidence = "Low"

        # Build source list for citation
        sources = []
        seen_sources = set()  # Track to avoid duplicates
        for doc in relevant_docs:
            source_name = doc.metadata.get("source", "Unknown")
            if source_name not in seen_sources:
                sources.append({
                    "filename": source_name,
                    "excerpt": doc.page_content[:200] + "...",  # First 200 chars
                    "relevance_score": doc.metadata.get("score", 0)
                })
                seen_sources.add(source_name)

        return RAGResult(
            answer=full_answer,
            sources=sources,
            confidence=confidence,
            query=question
        )


    async def generate_summary(self, filename: str) -> str:
        """
        Generate a comprehensive summary of a specific document.

        Uses a different prompt optimized for summarization.
        """
        # Get all chunks for this specific document
        docs = self.vector_store.get_by_source(filename)

        if not docs:
            return f"No content found for document: {filename}"

        # Combine all chunks (up to 8000 chars to stay within LLM context)
        combined_text = "\n\n".join([d.page_content for d in docs])[:8000]

        # Create a one-off summarization chain with a specific prompt
        summary_prompt = ChatPromptTemplate.from_messages([
            ("system", "You are an expert summarizer. Create a comprehensive, well-structured summary."),
            ("human", f"""Summarize this document comprehensively:

{combined_text}

Provide:
1. **Overview** (2-3 sentences)
2. **Key Points** (bullet list)
3. **Main Conclusions**
4. **Notable Details**""")
        ])

        # Build and invoke a one-off chain for this summary
        summary_chain = summary_prompt | self.llm | StrOutputParser()

        # .ainvoke() = async invoke (waits for full response)
        return await summary_chain.ainvoke({})


    async def generate_report(self, topic: str, questions: List[str]) -> str:
        """
        Generate a structured research report on a topic
        by answering multiple questions and synthesizing them.

        TECHNIQUE: Sequential async queries
        We await each question in sequence, then synthesize all answers.
        Could be parallelized with asyncio.gather() for speed.
        """
        sections = []

        # Query each question
        for question in questions:
            result = await self.query(question)
            sections.append(f"### {question}\n\n{result.answer}")

        # Synthesize all answers into a cohesive report
        synthesis_prompt = f"""
Based on this research on '{topic}':

{''.join(sections)}

Write a professional research report with:
- Executive Summary
- Key Findings
- Detailed Analysis
- Conclusions & Recommendations
"""
        synthesis_chain = (
            ChatPromptTemplate.from_messages([("human", synthesis_prompt)])
            | self.llm
            | StrOutputParser()
        )

        return await synthesis_chain.ainvoke({})


    def _format_context(self, docs: list) -> str:
        """
        Private helper: formats retrieved documents into a context string.

        The _ prefix marks this as internal/private.
        Called inside the chain to format documents for the prompt.
        """
        if not docs:
            return "No relevant documents found in the knowledge base."

        formatted_parts = []
        for i, doc in enumerate(docs, 1):
            source = doc.metadata.get("source", "Unknown")
            formatted_parts.append(
                f"[Source {i}: {source}]\n{doc.page_content}"
            )

        return "\n\n---\n\n".join(formatted_parts)
