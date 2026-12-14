"""PDF ingestion, chunking, embedding generation, and ChromaDB persistence."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import List, Dict, Any

import chromadb
from google import genai
from google.genai.errors import ClientError
from pypdf import PdfReader

from config import (
    GEMINI_API_KEY,
    PDF_PATH,
    CHROMA_DIR,
    COLLECTION_NAME,
    EMBED_MODEL,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
)


def get_genai_client() -> genai.Client:
    if not GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY is not set. Please configure it in .env.")
    return genai.Client(api_key=GEMINI_API_KEY)


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """Split text into overlapping chunks, preferring newline/space boundaries."""
    cleaned = "\n".join(line.rstrip() for line in text.splitlines()).strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: List[str] = []
    start = 0
    length = len(cleaned)

    while start < length:
        end = min(start + chunk_size, length)
        if end < length:
            # Prefer breaking on a newline or space near the end of the window
            break_pos = cleaned.rfind("\n", start + chunk_size // 2, end)
            if break_pos == -1:
                break_pos = cleaned.rfind(" ", start + chunk_size // 2, end)
            if break_pos != -1 and break_pos > start:
                end = break_pos

        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= length:
            break
        start = max(end - overlap, start + 1)

    return chunks


def load_and_chunk_pdf(pdf_path: Path = PDF_PATH) -> List[Dict[str, Any]]:
    """Extract text per page from the PDF and split into chunks with metadata."""
    reader = PdfReader(str(pdf_path))
    records: List[Dict[str, Any]] = []

    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        page_chunks = chunk_text(text)
        for idx, chunk in enumerate(page_chunks):
            chunk_id = f"page_{page_num}_chunk_{idx}"
            records.append(
                {
                    "id": chunk_id,
                    "text": chunk,
                    "metadata": {"page": page_num, "chunk_index": idx, "chunk_id": chunk_id},
                }
            )
    return records


def embed_texts(client: genai.Client, texts: List[str], batch_size: int = 50) -> List[List[float]]:
    """Generate embeddings for a list of texts using Gemini with 429 retry handling."""
    embeddings: List[List[float]] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        for attempt in range(4):
            try:
                response = client.models.embed_content(model=EMBED_MODEL, contents=batch)
                embeddings.extend([emb.values for emb in response.embeddings])
                break
            except ClientError as exc:
                if exc.code == 429 and attempt < 3:
                    wait_secs = 60 if attempt == 0 else 65
                    print(f"Rate limit hit during embedding; waiting {wait_secs}s before retry...")
                    time.sleep(wait_secs)
                else:
                    raise
    return embeddings


def build_or_load_collection(force_rebuild: bool = False) -> chromadb.Collection:
    """Persist ChromaDB collection to disk, or reload without re-embedding if already populated."""
    chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    if force_rebuild:
        try:
            chroma_client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass

    collection = chroma_client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    if collection.count() > 0 and not force_rebuild:
        return collection

    records = load_and_chunk_pdf(PDF_PATH)
    genai_client = get_genai_client()
    embeddings = embed_texts(genai_client, [r["text"] for r in records])

    collection.add(
        ids=[r["id"] for r in records],
        documents=[r["text"] for r in records],
        metadatas=[r["metadata"] for r in records],
        embeddings=embeddings,
    )
    return collection


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest PDF into persisted ChromaDB.")
    parser.add_argument("--rebuild", action="store_true", help="Force rebuild of the ChromaDB index.")
    args = parser.parse_args()

    col = build_or_load_collection(force_rebuild=args.rebuild)
    print(f"ChromaDB collection '{COLLECTION_NAME}' ready with {col.count()} chunks at {CHROMA_DIR}.")
