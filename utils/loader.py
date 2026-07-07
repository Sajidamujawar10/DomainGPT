"""
Document loading + chunking utilities.
Supports PDF, DOCX, TXT, Markdown, and CSV files so users can drop domain
reference material straight into the app and have it indexed for RAG.
"""

import os
import io
import csv

from config.config import CHUNK_SIZE, CHUNK_OVERLAP


def load_file_text(file_name: str, file_bytes: bytes) -> str:
    """Extract raw text from an uploaded file based on its extension."""
    ext = os.path.splitext(file_name)[1].lower()

    if ext == ".pdf":
        return _load_pdf(file_bytes)
    if ext == ".docx":
        return _load_docx(file_bytes)
    if ext in (".txt", ".md"):
        return file_bytes.decode("utf-8", errors="ignore")
    if ext == ".csv":
        return _load_csv(file_bytes)

    raise ValueError(f"Unsupported file type: {ext}")


def _load_pdf(file_bytes: bytes) -> str:
    from pypdf import PdfReader
    reader = PdfReader(io.BytesIO(file_bytes))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def _load_docx(file_bytes: bytes) -> str:
    import docx
    document = docx.Document(io.BytesIO(file_bytes))
    return "\n".join(p.text for p in document.paragraphs)


def _load_csv(file_bytes: bytes) -> str:
    text_stream = io.StringIO(file_bytes.decode("utf-8", errors="ignore"))
    reader = csv.reader(text_stream)
    rows = [", ".join(row) for row in reader]
    return "\n".join(rows)


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Simple sliding-window chunker over raw text (character based)."""
    text = " ".join(text.split())  # normalise whitespace
    if not text:
        return []

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap
        if start < 0:
            start = 0
        if end >= len(text):
            break
    return chunks
