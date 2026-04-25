# ============================================================
# core/vector_store.py — Vector Database Layer (ChromaDB)
#
# WHAT IS A VECTOR DATABASE?
# A database designed to store and search high-dimensional vectors.
# Unlike SQL databases that search by exact matches,
# vector DBs search by SIMILARITY.
#
# REAL WORLD ANALOGY:
# Normal DB: "Find rows WHERE name = 'Python'"  (exact match)
# Vector DB: "Find content SIMILAR TO 'coding skills'" (semantic match)
#
# ChromaDB is an open-source vector database that runs:
# - In memory (fast, no disk)
# - On disk (persistent, survives restarts)
# - As a server (for production)
#
# EMBEDDINGS RECAP:
# Text → Embedding model → Vector (list of 768 floats)
# "Machine learning" → [0.234, -0.891, 0.456, ..., 0.123]
# "AI and deep learning" → [0.228, -0.876, 0.441, ..., 0.118]
# (These two are close because semantically similar!)
# ============================================================

import chromadb                     # Vector database
from chromadb.config import Settings
import uuid                         # For generating unique IDs
import asyncio
from typing import List, Optional
from langchain_core.documents import Document   # LangChain document class


class VectorStore:
    """
    Abstraction layer over ChromaDB.

    WHY AN ABSTRACTION LAYER?
    By wrapping ChromaDB in our own class, we can:
    - Switch to Pinecone/Weaviate/Qdrant without changing other code
    - Add caching, logging, error handling in one place
    - Mock it easily in tests

    This is the "Adapter" design pattern.
    """

    # Class-level constant — same for all instances
    # ChromaDB organizes data into "collections" (like tables in SQL)
    COLLECTION_NAME = "nexus_knowledge_base"

    def __init__(self, embedding_function):
        """
        Initialize ChromaDB client and get/create the collection.

        PARAMETERS:
            embedding_function — LangChain embedding model
                                  Used to convert text → vectors
        """
        self.embedding_fn = embedding_function

        # Create ChromaDB client with persistent storage
        # Documents survive server restarts — stored on disk at ./chroma_db/
        #
        # Settings(anonymized_telemetry=False) — disable usage tracking
        self.client = chromadb.PersistentClient(
            path="./chroma_db",
            settings=Settings(anonymized_telemetry=False)
        )

        # get_or_create_collection:
        # - If collection exists → return it
        # - If not → create it then return it
        # This is idempotent (safe to call multiple times)
        self.collection = self.client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            # Metadata can configure distance function:
            # cosine = measures angle between vectors (best for text)
            # l2 = euclidean distance
            # ip = inner product
            metadata={"hnsw:space": "cosine"}
        )


    async def add_documents(self, documents: List[Document]) -> List[str]:
        """
        Embed and store a list of LangChain Document objects.

        PROCESS:
        1. Extract text content from each Document
        2. Generate embeddings (text → vectors) using Gemini
        3. Store vectors + text + metadata in ChromaDB

        PARAMETERS:
            documents — List of LangChain Document objects

        RETURNS:
            List of unique IDs assigned to each chunk

        asyncio.to_thread() runs blocking code in a thread pool
        so it doesn't block the async event loop.
        """
        if not documents:
            return []

        # Extract components from LangChain Document objects
        texts = [doc.page_content for doc in documents]
        metadatas = [doc.metadata for doc in documents]

        # Generate unique IDs for each chunk
        # uuid.uuid4() = universally unique identifier (random)
        # str() converts UUID object to string
        ids = [str(uuid.uuid4()) for _ in documents]

        # Generate embeddings — this calls the Gemini Embeddings API
        # Returns list of vectors: [[0.234, -0.891, ...], [0.123, ...], ...]
        # asyncio.to_thread() runs this blocking operation without freezing the server
        embeddings = await asyncio.to_thread(
            self.embedding_fn.embed_documents,  # The function to run in thread
            texts                               # Arguments to pass to it
        )

        # Store everything in ChromaDB
        # ChromaDB stores: id, embedding, document (text), metadata
        await asyncio.to_thread(
            self.collection.add,
            ids=ids,
            embeddings=embeddings,  # The actual vectors
            documents=texts,        # Original text (for retrieval)
            metadatas=metadatas     # Source filename, page number, etc.
        )

        return ids


    def similarity_search(
        self,
        query: str,
        k: int = 5,
        filter_source: Optional[str] = None
    ) -> List[Document]:
        """
        Find the k most semantically similar chunks to a query.

        ALGORITHM (simplified):
        1. Convert query text → query vector
        2. Calculate cosine similarity between query vector and ALL stored vectors
        3. Return top k results by similarity score

        COSINE SIMILARITY:
        Measures the angle between two vectors.
        Score = 1.0 → identical meaning
        Score = 0.0 → completely unrelated
        Score = -1.0 → opposite meaning

        PARAMETERS:
            query         — The search query text
            k             — Number of results to return
            filter_source — Only return chunks from this source file

        RETURNS:
            List of LangChain Document objects (most similar first)
        """
        # Check if collection has any documents
        if self.collection.count() == 0:
            return []

        # Embed the query text to get its vector
        query_embedding = self.embedding_fn.embed_query(query)

        # Build optional filter
        # ChromaDB where clause: {"source": {"$eq": "myfile.pdf"}}
        where = {"source": {"$eq": filter_source}} if filter_source else None

        # Query ChromaDB for most similar vectors
        # n_results = how many to return
        # include = what data to include in response
        results = self.collection.query(
            query_embeddings=[query_embedding],  # List of query vectors
            n_results=min(k, self.collection.count()),  # Don't ask for more than exists
            where=where,
            include=["documents", "metadatas", "distances"]  # What to return
        )

        # Convert ChromaDB results back to LangChain Document objects
        # results["documents"][0] = list of text chunks (first query's results)
        # results["metadatas"][0] = list of metadata dicts
        # results["distances"][0] = list of distance scores (lower = more similar)
        documents = []
        for i, (text, metadata, distance) in enumerate(zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0]
        )):
            # Convert distance to similarity score
            # ChromaDB cosine distance: 0 = identical, 2 = opposite
            # We convert to 0-1 scale where 1 = most similar
            similarity_score = round(1 - (distance / 2), 4)

            # Add score to metadata for display
            metadata["score"] = similarity_score

            documents.append(Document(
                page_content=text,
                metadata=metadata
            ))

        return documents


    def get_by_source(self, source_filename: str) -> List[Document]:
        """
        Retrieve ALL chunks from a specific document.
        Used for summary generation.

        This is a FILTER query (exact match), not similarity search.
        """
        if self.collection.count() == 0:
            return []

        results = self.collection.get(
            where={"source": {"$eq": source_filename}},
            include=["documents", "metadatas"]
        )

        documents = []
        for text, metadata in zip(results["documents"], results["metadatas"]):
            documents.append(Document(page_content=text, metadata=metadata))

        return documents


    def delete_document(self, source_filename: str) -> int:
        """
        Delete all chunks from a specific document.

        RETURNS:
            int — Number of chunks deleted
        """
        # First find all IDs for this source
        results = self.collection.get(
            where={"source": {"$eq": source_filename}},
            include=[]  # We only need IDs, not content
        )

        if not results["ids"]:
            return 0

        # Delete by ID list
        self.collection.delete(ids=results["ids"])
        return len(results["ids"])


    def get_stats(self) -> dict:
        """
        Return statistics about the knowledge base.
        Displayed in the UI dashboard.
        """
        total_chunks = self.collection.count()

        # Get all metadata to count unique sources
        if total_chunks == 0:
            return {"total_chunks": 0, "total_documents": 0, "sources": []}

        all_results = self.collection.get(include=["metadatas"])
        sources = list(set(
            m.get("source", "unknown")
            for m in all_results["metadatas"]
        ))

        return {
            "total_chunks": total_chunks,
            "total_documents": len(sources),
            "sources": sources
        }


    def collection_exists_and_has_data(self) -> bool:
        """
        Quick check if the knowledge base has any documents.
        Used to show 'upload documents first' message in UI.
        """
        return self.collection.count() > 0
