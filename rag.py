"""RAG query engine with strict grounding and source attribution."""

from __future__ import annotations

import json
import time
from typing import List

from google.genai import types
from google.genai.errors import ClientError
from pydantic import BaseModel

from config import EMBED_MODEL, GEN_MODEL, TOP_K
from ingest import build_or_load_collection, get_genai_client


class GroundedAnswer(BaseModel):
    answer: str
    used_chunk_ids: List[str]


SYSTEM_INSTRUCTION = """You are a strict, factual policy advisor for the Mirai School of Technology.
Answer the user's question ONLY using the provided context excerpts from the official handbook.

Rules:
1. Do NOT use any external knowledge, assumptions, or extrapolations.
2. Keep your answer crisp, clear, and complete—addressing every part of the question directly.
3. If the provided context does NOT contain enough information to answer the question, set "answer" to exactly "[not found]" and "used_chunk_ids" to [].
4. When the answer IS found, list only the exact chunk IDs from the context that support your answer in "used_chunk_ids".
"""


_collection = None
_client = None


def _get_resources():
    global _collection, _client
    if _client is None:
        _client = get_genai_client()
    if _collection is None:
        _collection = build_or_load_collection(force_rebuild=False)
    return _client, _collection


def _call_with_retry(fn):
    for attempt in range(4):
        try:
            return fn()
        except ClientError as exc:
            if exc.code == 429 and attempt < 3:
                time.sleep(20 * (attempt + 1))
            else:
                raise


def answer(question: str) -> dict:
    """Returns {"answer": <str>, "sources": [<page_or_chunk_id>, ...]}"""
    client, collection = _get_resources()

    query_emb_resp = _call_with_retry(
        lambda: client.models.embed_content(model=EMBED_MODEL, contents=question)
    )
    query_embedding = query_emb_resp.embeddings[0].values

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=TOP_K,
        include=["documents", "metadatas", "distances"],
    )

    docs = results["documents"][0] if results["documents"] else []
    metas = results["metadatas"][0] if results["metadatas"] else []
    ids = results["ids"][0] if results["ids"] else []

    if not docs:
        return {"answer": "[not found]", "sources": []}

    context_blocks = []
    valid_ids = set(ids)
    for chunk_id, meta, doc in zip(ids, metas, docs):
        page = meta.get("page", "?")
        context_blocks.append(f"[Chunk ID: {chunk_id} | Page: {page}]\n{doc}")

    prompt = (
        "Context excerpts:\n\n"
        + "\n\n---\n\n".join(context_blocks)
        + f"\n\nQuestion: {question}"
    )

    response = _call_with_retry(
        lambda: client.models.generate_content(
            model=GEN_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                temperature=0.0,
                response_mime_type="application/json",
                response_schema=GroundedAnswer,
            ),
        )
    )

    parsed = json.loads(response.text)
    ans_text = parsed.get("answer", "").strip()
    used_ids = [cid for cid in parsed.get("used_chunk_ids", []) if cid in valid_ids]

    if ans_text == "[not found]" or not ans_text:
        return {"answer": "[not found]", "sources": []}

    # Format sources cleanly with both page number and chunk ID
    id_to_page = {cid: meta.get("page") for cid, meta in zip(ids, metas)}
    sources = [f"Page {id_to_page[cid]} ({cid})" for cid in used_ids]
    if not sources:
        sources = [f"Page {metas[0].get('page')} ({ids[0]})"]

    return {"answer": ans_text, "sources": sources}
