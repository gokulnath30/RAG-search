"""
search.py
---------
Step 5: Load the on-disk Qdrant vector store via LangChain and run a
        hybrid similarity search (dense + sparse) on a sample query.

Two search modes:
  A) LangChain QdrantVectorStore — dense-only similarity_search()
  B) Qdrant native query API     — hybrid RRF fusion (dense + sparse)

The embedding method (SentenceTransformer or LSA fallback) is detected
automatically from the metadata written by ingest.py.
"""

import pickle
from typing import List

import numpy as np
from langchain_core.embeddings import Embeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import (
    SparseVector,
    Prefetch,
    FusionQuery,
    Fusion,
)

# ── Config ─────────────────────────────────────────────────────────────────────
QDRANT_PATH     = "./qdrant_store"
COLLECTION_NAME = "shakespeare_hybrid"
DENSE_MODEL     = "all-MiniLM-L6-v2"
VECTORIZER_FILE = "tfidf_vectorizer.pkl"
SVD_FILE        = "lsa_svd.pkl"
META_FILE       = "embed_meta.pkl"
TOP_K           = 5
# ──────────────────────────────────────────────────────────────────────────────


# ── Embedding wrappers ─────────────────────────────────────────────────────────
class SentenceTransformerEmbeddings(Embeddings):
    """LangChain-compatible wrapper around SentenceTransformer."""

    def __init__(self, model_name: str = DENSE_MODEL):
        from sentence_transformers import SentenceTransformer
        self._model = SentenceTransformer(model_name)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self._model.encode(
            texts, normalize_embeddings=True, convert_to_numpy=True
        ).tolist()

    def embed_query(self, text: str) -> List[float]:
        return self._model.encode(
            text, normalize_embeddings=True, convert_to_numpy=True
        ).tolist()


class LSAEmbeddings(Embeddings):
    """
    LangChain-compatible wrapper that uses the same TF-IDF + SVD pipeline
    fitted during ingestion (offline / air-gapped fallback).
    """

    def __init__(self, vectorizer, svd):
        self._vectorizer = vectorizer
        self._svd        = svd

    def _encode(self, texts: List[str]) -> np.ndarray:
        from sklearn.preprocessing import normalize
        tfidf = self._vectorizer.transform(texts)
        dense = self._svd.transform(tfidf)
        return normalize(dense, norm="l2")

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self._encode(texts).tolist()

    def embed_query(self, text: str) -> List[float]:
        return self._encode([text])[0].tolist()


# ── Helpers ────────────────────────────────────────────────────────────────────
def load_embeddings(meta: dict, vectorizer, svd=None) -> Embeddings:
    method = meta.get("method", "lsa")
    if method == "sentence_transformer":
        try:
            print("[Load] Using SentenceTransformer embeddings …")
            return SentenceTransformerEmbeddings(DENSE_MODEL)
        except Exception as e:
            print(f"[Load] SentenceTransformer failed ({e}); using LSA …")
    print("[Load] Using LSA (TF-IDF + SVD) embeddings …")
    return LSAEmbeddings(vectorizer, svd)


def text_to_sparse_vector(text: str, vectorizer) -> SparseVector:
    """Project a query string into the sparse TF-IDF space."""
    mat = vectorizer.transform([text])
    row = mat.tocsr().getrow(0)
    return SparseVector(indices=row.indices.tolist(), values=row.data.tolist())


def load_artifacts():
    """Load all serialised artefacts produced by ingest.py."""
    with open(VECTORIZER_FILE, "rb") as f:
        vectorizer = pickle.load(f)
    with open(META_FILE, "rb") as f:
        meta = pickle.load(f)

    svd = None
    if meta.get("method") == "lsa":
        with open(SVD_FILE, "rb") as f:
            svd = pickle.load(f)

    return vectorizer, meta, svd


# ── Search functions ───────────────────────────────────────────────────────────
def langchain_dense_search(
    store: QdrantVectorStore,
    query: str,
    k: int = TOP_K,
):
    """Dense-only similarity search via LangChain's built-in interface."""
    return store.similarity_search(query, k=k)


def hybrid_search_rrf(
    query: str,
    client: QdrantClient,
    vectorizer,
    embeddings: Embeddings,
    top_k: int = TOP_K,
):
    """
    Hybrid search using Qdrant's native prefetch + RRF fusion:
      1. Dense prefetch (COSINE similarity)
      2. Sparse prefetch (dot-product / TF-IDF)
      3. Reciprocal Rank Fusion reranking
    """
    dense_vec  = embeddings.embed_query(query)
    sparse_vec = text_to_sparse_vector(query, vectorizer)

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        prefetch=[
            Prefetch(query=dense_vec,  using="dense",  limit=top_k * 2),
            Prefetch(query=sparse_vec, using="sparse", limit=top_k * 2),
        ],
        query=FusionQuery(fusion=Fusion.RRF),
        limit=top_k,
        with_payload=True,
    )
    return results.points


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    sample_query = "love is blind and lovers cannot see"

    print(f"\n{'='*60}")
    print(f"  QUERY : {sample_query!r}")
    print(f"{'='*60}")

    # Load artefacts
    print("\n[Load] Reading vectorizer, metadata, and SVD …")
    vectorizer, meta, svd = load_artifacts()
    print(f"[Load] Embedding method : {meta['method']}, dim : {meta['dense_dim']}")

    # Build embeddings object
    embeddings = load_embeddings(meta, vectorizer, svd)

    # Open Qdrant (on disk)
    print("[Load] Opening on-disk Qdrant …")
    client = QdrantClient(path=QDRANT_PATH)

    # Wrap in LangChain store
    # content_payload_key must match the key used in ingest.py ("text").
    # The full payload dict becomes doc.metadata, so line_number is accessible
    # via doc.metadata["line_number"].
    store = QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding=embeddings,
        vector_name="dense",
        content_payload_key="text",
    )

    # ── A) LangChain dense similarity search ─────────────────────────────────
    print("\n─── LangChain Dense Similarity Search ───────────────────────")
    lc_results = langchain_dense_search(store, sample_query)
    for rank, doc in enumerate(lc_results, 1):
        ln   = doc.metadata.get("line_number", "?")
        print(f"  [{rank}] (line {ln:>5}) {doc.page_content}")

    # ── B) Hybrid search (dense + sparse + RRF) ───────────────────────────────
    print("\n─── Hybrid Search: Dense + Sparse + RRF Fusion ──────────────")
    hybrid_results = hybrid_search_rrf(sample_query, client, vectorizer, embeddings)
    for rank, point in enumerate(hybrid_results, 1):
        ln    = point.payload.get("metadata", {}).get("line_number", "?")
        text  = point.payload.get("text", "")
        score = point.score
        print(f"  [{rank}] (line {ln:>5}, RRF={score:.4f}) {text}")

    print()


if __name__ == "__main__":
    main()
