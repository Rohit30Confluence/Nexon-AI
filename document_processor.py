# ============================================================
# core/document_processor.py — Multi-format Document Processor
#
# Handles ingestion of documents from multiple sources:
#   - PDF files (binary → text)
#   - Plain text / Markdown files
#   - Web URLs (scrape → clean text)
#
# KEY CONCEPTS:
#   - Abstract base class (interface pattern)
#   - Strategy pattern (swap processing logic at runtime)
#   - Async I/O for URL fetching
#   - BeautifulSoup for HTML parsing
#   - Regular expressions for text cleaning
# ============================================================

import asyncio
import re
import io
from abc import ABC, abstractmethod   # Abstract Base Classes
from typing import Optional

import httpx          # Modern async HTTP client (better than requests for async)
import PyPDF2
from bs4 import BeautifulSoup        # HTML parsing library


# ── ABSTRACT BASE CLASS (Interface) ───────────────────────────
# ABC = Abstract Base Class
# Think of it as a CONTRACT — any class that inherits from
# BaseProcessor MUST implement the process() method.
# This enforces consistency across all processor types.
#
# DESIGN PATTERN: Strategy Pattern
# Different processing strategies (PDF, text, URL) share the same interface.
# The caller doesn't need to know WHICH strategy — just calls .process()

class BaseProcessor(ABC):
    """Abstract interface for all document processors."""

    @abstractmethod
    async def process(self, content: bytes, **kwargs) -> str:
        """
        Process raw content and return clean text.

        @abstractmethod means subclasses MUST override this.
        If they don't, Python raises TypeError when you try to instantiate.
        """
        pass

    def clean_text(self, text: str) -> str:
        """
        Shared text cleaning logic used by all processors.

        Not abstract = subclasses can use this as-is OR override it.
        """
        if not text:
            return ""

        # Remove null bytes (common in PDFs)
        text = text.replace('\x00', '')

        # Replace multiple whitespace chars with single space
        # \s+ matches one or more whitespace characters
        text = re.sub(r'\s+', ' ', text)

        # Remove non-printable characters except newlines and tabs
        # [^\x20-\x7E\n\t] matches any char NOT in printable ASCII range
        text = re.sub(r'[^\x20-\x7E\n\t]', '', text)

        # Normalize multiple newlines to max 2
        text = re.sub(r'\n{3,}', '\n\n', text)

        return text.strip()


# ── PDF PROCESSOR ─────────────────────────────────────────────
class PDFProcessor(BaseProcessor):
    """
    Extracts text from PDF files.

    Implements the Strategy: PDF binary bytes → clean plain text

    Two-phase approach:
    1. PyPDF2 for text-based PDFs (fast)
    2. (Optional) pdfplumber for complex layouts (tables, columns)
    """

    async def process(self, content: bytes, **kwargs) -> str:
        """
        Process PDF bytes → extracted text.

        We use asyncio.to_thread() because PyPDF2 is SYNCHRONOUS (blocking).
        Running blocking code in an async function freezes the event loop.
        to_thread() runs it in a separate thread pool — non-blocking.
        """
        return await asyncio.to_thread(self._extract_pdf_sync, content)

    def _extract_pdf_sync(self, content: bytes) -> str:
        """
        Synchronous PDF extraction — runs in thread pool.

        The _ prefix = private method (convention, not enforced by Python).
        """
        try:
            # BytesIO wraps raw bytes into a file-like object
            # PyPDF2 needs a file-like object with .read(), .seek() etc.
            pdf_stream = io.BytesIO(content)
            reader = PyPDF2.PdfReader(pdf_stream)

            extracted_pages = []

            for page_num, page in enumerate(reader.pages):
                # extract_text() returns None for image-only pages
                page_text = page.extract_text()

                if page_text and page_text.strip():
                    # Add page marker for context
                    extracted_pages.append(
                        f"[Page {page_num + 1}]\n{page_text}"
                    )

            if not extracted_pages:
                return (
                    "This PDF appears to contain only images or scanned content. "
                    "Text extraction is not possible. "
                    "Please use a text-based PDF or TXT version."
                )

            raw_text = "\n\n".join(extracted_pages)
            return self.clean_text(raw_text)

        except PyPDF2.errors.PdfReadError:
            return "Error: Could not read PDF. File may be corrupted or password-protected."
        except Exception as e:
            return f"Error processing PDF: {str(e)}"


# ── TEXT PROCESSOR ────────────────────────────────────────────
class TextProcessor(BaseProcessor):
    """
    Processes plain text and Markdown files.

    For Markdown, we strip the syntax markers to get clean text.
    The semantic meaning is preserved — just without the formatting.
    """

    async def process(self, content: bytes, **kwargs) -> str:
        """Decode bytes → string, optionally strip Markdown syntax."""
        try:
            # Try UTF-8 first (most common)
            # errors='replace' substitutes unrecognized bytes with ?
            text = content.decode('utf-8', errors='replace')
        except Exception:
            # Fallback to latin-1 (handles most Western European text)
            text = content.decode('latin-1', errors='replace')

        # Check if it's Markdown (has common MD syntax)
        is_markdown = kwargs.get('is_markdown', False) or self._looks_like_markdown(text)

        if is_markdown:
            text = self._strip_markdown(text)

        return self.clean_text(text)

    def _looks_like_markdown(self, text: str) -> bool:
        """Heuristic: does this text look like Markdown?"""
        md_patterns = [r'^#{1,6}\s', r'\*\*\w', r'\[.+\]\(.+\)', r'^-\s', r'^>\s']
        for pattern in md_patterns:
            if re.search(pattern, text, re.MULTILINE):
                return True
        return False

    def _strip_markdown(self, text: str) -> str:
        """
        Remove Markdown syntax while preserving content.

        We remove: headers (##), bold (**), italic (*), links ([text](url)),
        code blocks (```), inline code (`code`), blockquotes (>)
        """
        # Remove code blocks (content between ``` markers)
        text = re.sub(r'```[\s\S]*?```', '[code block]', text)

        # Remove inline code
        text = re.sub(r'`[^`]+`', lambda m: m.group()[1:-1], text)

        # Convert headers to plain text (remove # prefix)
        text = re.sub(r'^#{1,6}\s+', '', text, flags=re.MULTILINE)

        # Remove bold/italic markers (**text** → text, *text* → text)
        text = re.sub(r'\*{1,3}([^*]+)\*{1,3}', r'\1', text)

        # Convert links [text](url) → text (url)
        text = re.sub(r'\[([^\]]+)\]\(([^)]+)\)', r'\1 (\2)', text)

        # Remove blockquote markers
        text = re.sub(r'^>\s+', '', text, flags=re.MULTILINE)

        # Remove horizontal rules
        text = re.sub(r'^[-*_]{3,}$', '', text, flags=re.MULTILINE)

        return text


# ── URL PROCESSOR ─────────────────────────────────────────────
class URLProcessor(BaseProcessor):
    """
    Fetches and extracts text content from web URLs.

    FLOW:
    URL → HTTP GET request → HTML response → BeautifulSoup parse → clean text

    Uses httpx (async HTTP) for non-blocking network requests.
    Uses BeautifulSoup for HTML → text extraction.
    """

    # Class-level timeout settings (seconds)
    TIMEOUT = 30
    MAX_CONTENT_SIZE = 5 * 1024 * 1024  # 5 MB max page size

    # Sites known to block scraping — we warn users about these
    BLOCKED_DOMAINS = {'linkedin.com', 'twitter.com', 'instagram.com', 'facebook.com'}

    async def process(self, content: bytes, **kwargs) -> str:
        """
        For URL processor, content is the URL as bytes.
        We ignore content and use the url kwarg instead.
        """
        url = kwargs.get('url', content.decode('utf-8') if content else '')
        if not url:
            return "Error: No URL provided"

        return await self._fetch_and_extract(url)

    async def _fetch_and_extract(self, url: str) -> str:
        """Async URL fetching and text extraction."""

        # Check for known blocked domains
        domain = re.sub(r'https?://(www\.)?', '', url).split('/')[0]
        if any(blocked in domain for blocked in self.BLOCKED_DOMAINS):
            return f"Note: {domain} typically blocks automated access. Content may be limited."

        try:
            # httpx.AsyncClient = async HTTP session
            # Similar to requests.Session but async
            async with httpx.AsyncClient(
                follow_redirects=True,    # Follow 301/302 redirects
                timeout=self.TIMEOUT,
                headers={
                    # Pretend to be a regular browser
                    'User-Agent': 'Mozilla/5.0 (compatible; NexusAI/1.0; Research Bot)'
                }
            ) as client:

                response = await client.get(url)

                # response.raise_for_status() raises exception for 4xx/5xx errors
                response.raise_for_status()

                # Limit content size to prevent memory issues
                html_content = response.text[:self.MAX_CONTENT_SIZE]

        except httpx.TimeoutException:
            return f"Error: Request to {url} timed out after {self.TIMEOUT}s"
        except httpx.HTTPStatusError as e:
            return f"Error: {url} returned status {e.response.status_code}"
        except Exception as e:
            return f"Error fetching URL: {str(e)}"

        # Parse HTML with BeautifulSoup
        # 'html.parser' = Python's built-in HTML parser (no extra install)
        # Alternative: 'lxml' (faster, but requires lxml package)
        soup = BeautifulSoup(html_content, 'html.parser')

        # Remove script and style tags (we don't want JS/CSS code in our text)
        for tag in soup(['script', 'style', 'nav', 'footer', 'header', 'aside']):
            tag.decompose()  # .decompose() removes the tag and its contents

        # Try to find main content (prioritize article content over nav/sidebar)
        # This is a heuristic — works for most news/blog/docs sites
        main_content = (
            soup.find('main') or
            soup.find('article') or
            soup.find('div', {'class': re.compile(r'content|article|post|body', re.I)}) or
            soup.find('body')
        )

        if main_content:
            # .get_text() extracts all text, separator adds newlines between elements
            text = main_content.get_text(separator='\n', strip=True)
        else:
            text = soup.get_text(separator='\n', strip=True)

        # Add source attribution at the top
        title_tag = soup.find('title')
        title = title_tag.get_text().strip() if title_tag else url
        text = f"Source: {url}\nTitle: {title}\n\n{text}"

        return self.clean_text(text)


# ── DOCUMENT PROCESSOR (ROUTER) ───────────────────────────────
class DocumentProcessor:
    """
    Routes documents to the correct processor based on file type.

    DESIGN PATTERN: Factory + Strategy
    - Factory: creates the right processor object
    - Strategy: all processors share the same interface

    This is the only class imported by RAGEngine.
    RAGEngine doesn't know about PDFProcessor, TextProcessor, etc.
    It just calls processor.process() and gets clean text back.
    """

    def __init__(self):
        # Registry mapping file types → processor instances
        # Dictionary as a dispatch table (better than long if/elif chains)
        self._processors = {
            'pdf':      PDFProcessor(),
            'text':     TextProcessor(),
            'txt':      TextProcessor(),
            'markdown': TextProcessor(),
            'md':       TextProcessor(),
            'url':      URLProcessor(),
        }

    async def process(self, content, file_type: str, **kwargs) -> str:
        """
        Route to correct processor and return clean text.

        PARAMETERS:
            content   — File bytes or URL string
            file_type — "pdf", "text", "url", etc.
            **kwargs  — Extra args passed to specific processors

        RETURNS:
            str — Clean extracted text ready for chunking + embedding
        """
        # Normalize file_type to lowercase
        file_type = file_type.lower().strip('.')

        # Look up the processor
        processor = self._processors.get(file_type)

        if not processor:
            # Fallback: try text processor for unknown types
            processor = self._processors['text']

        # Convert string content to bytes if needed
        if isinstance(content, str):
            content = content.encode('utf-8')

        # Delegate to the specific processor
        return await processor.process(content, **kwargs)

    def supported_types(self) -> list:
        """Return list of supported file types."""
        return list(self._processors.keys())
