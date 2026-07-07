"""
Retrieve the most relevant chunks for a question from a domain's FAISS index.
"""

import os
import pickle
import numpy as np
import faiss

from config.config import VECTORSTORE_DIR, TOP_K
from embeddings.build_vector import get_embedder


def retrieve_context(domain_key: str, question: str, top_k: int = TOP_K) -> str:
    """Return a concatenated string of the top-k most relevant chunks, or ''."""
    domain_dir = os.path.join(VECTORSTORE_DIR, domain_key)
    index_path = os.path.join(domain_dir, "index.faiss")
    chunks_path = os.path.join(domain_dir, "chunks.pkl")

    if not (os.path.exists(index_path) and os.path.exists(chunks_path)):
        return ""

    index = faiss.read_index(index_path)
    with open(chunks_path, "rb") as f:
        stored_chunks = pickle.load(f)

    if index.ntotal == 0 or not stored_chunks:
        return ""

    embedder = get_embedder()
    q_vec = embedder.encode([question], normalize_embeddings=True)
    q_vec = np.array(q_vec, dtype="float32")

    k = min(top_k, index.ntotal)
    scores, indices = index.search(q_vec, k)

    selected = []
    for idx, score in zip(indices[0], scores[0]):
        if idx == -1:
            continue
        chunk = stored_chunks[idx]
        selected.append(f"[Source: {chunk['source']}]\n{chunk['text']}")

    return "\n\n---\n\n".join(selected)
