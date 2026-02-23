"""
ingest.py
---------
Hybrid-search ingestion pipeline for Shakespeare's complete works.

Step 1 : Read shakespeare.txt line by line (skip blanks).
Step 2 : Compute dense embeddings.
         Primary  → SentenceTransformer('all-MiniLM-L6-v2') with batching.
         Fallback → TF-IDF + TruncatedSVD (LSA, 128-dim) when the
                    HuggingFace hub is unreachable (air-gapped / proxy env).
Step 3 : Generate sparse embeddings via a fitted TF-IDF vectorizer
         (BM25-style token-weight pairs → Qdrant SparseVector).
Step 4 : Write every point — dense vector, sparse vector, original line text,
         and line_number — into an on-disk Qdrant collection (./qdrant_store/).
         Nothing is kept in RAM after the upsert loop.
"""

import os
import pickle
from typing import List, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    SparseVectorParams,
    SparseIndexParams,
    PointStruct,
    SparseVector,
)

# ── Config ─────────────────────────────────────────────────────────────────────
DATA_FILE       = "shakespeare.txt"
QDRANT_PATH     = "./qdrant_store"
COLLECTION_NAME = "shakespeare_hybrid"
DENSE_MODEL     = "all-MiniLM-L6-v2"   # SentenceTransformer model id
DENSE_DIM_ST    = 384                   # SentenceTransformer output dim
DENSE_DIM_LSA   = 128                   # LSA fallback dim
BATCH_SIZE      = 64
# ──────────────────────────────────────────────────────────────────────────────


# ── Step 1: Read file line by line ─────────────────────────────────────────────
def load_lines(path: str) -> List[Tuple[int, str]]:
    """Return (1-based line_number, text) for every non-blank line."""
    results: List[Tuple[int, str]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, start=1):
            text = raw.strip()
            if text:
                results.append((lineno, text))
    print(f"[Step 1] Loaded {len(results)} non-blank lines from '{path}'")
    return results


# ── Step 2a: Dense embeddings — SentenceTransformer (primary) ──────────────────
def _encode_sentence_transformer(texts: List[str]) -> np.ndarray:
    from sentence_transformers import SentenceTransformer  # lazy import

    print(f"[Step 2] Loading SentenceTransformer model '{DENSE_MODEL}' …")
    model = SentenceTransformer(DENSE_MODEL)
    print(f"[Step 2] Encoding {len(texts)} lines in batches of {BATCH_SIZE} …")
    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    print(f"[Step 2] Dense embedding shape (SentenceTransformer): {embeddings.shape}")
    return embeddings


# ── Step 2b: Dense embeddings — TF-IDF + LSA (offline fallback) ───────────────
def _encode_lsa(texts: List[str], tfidf_vectorizer: TfidfVectorizer) -> np.ndarray:
    """
    Compute 128-dim L2-normalised LSA (latent semantic analysis) vectors.
    Uses the same TF-IDF vectorizer built in Step 3 so the vocabulary is shared.
    """
    print(f"[Step 2] Fitting TruncatedSVD (LSA) for {DENSE_DIM_LSA}-dim dense vectors …")
    tfidf_matrix = tfidf_vectorizer.transform(texts)
    svd = TruncatedSVD(n_components=DENSE_DIM_LSA, random_state=42, n_iter=7)
    dense = svd.fit_transform(tfidf_matrix)
    dense = normalize(dense, norm="l2")
    print(f"[Step 2] Dense embedding shape (LSA fallback): {dense.shape}")

    # Persist SVD so search.py can project query vectors into the same space
    with open("lsa_svd.pkl", "wb") as f:
        pickle.dump(svd, f)
    print("[Step 2] LSA SVD model saved to 'lsa_svd.pkl'")
    return dense


def compute_dense_embeddings(
    texts: List[str],
    tfidf_vectorizer: TfidfVectorizer,
) -> Tuple[np.ndarray, int, str]:
    """
    Returns (embeddings, vector_dim, method_name).
    Tries SentenceTransformer first; falls back to LSA if unavailable.
    """
    try:
        embs = _encode_sentence_transformer(texts)
        return embs, DENSE_DIM_ST, "sentence_transformer"
    except Exception as e:
        print(f"[Step 2] SentenceTransformer unavailable ({type(e).__name__}). "
              f"Falling back to TF-IDF + LSA …")
        embs = _encode_lsa(texts, tfidf_vectorizer)
        return embs, DENSE_DIM_LSA, "lsa"


# ── Step 3: Sparse embeddings via TF-IDF ──────────────────────────────────────
def compute_sparse_embeddings(texts: List[str]) -> Tuple[TfidfVectorizer, List[SparseVector]]:
    """
    Fit a TF-IDF vectorizer on all texts, then convert each row into a
    Qdrant SparseVector (non-zero indices + values only).
    """
    print(f"[Step 3] Fitting TF-IDF vectorizer on {len(texts)} documents …")
    vectorizer = TfidfVectorizer(
        lowercase=True,
        token_pattern=r"(?u)\b\w+\b",
        max_features=30_000,
        sublinear_tf=True,
    )
    tfidf_matrix = vectorizer.fit_transform(texts)
    print(f"[Step 3] Vocabulary size : {len(vectorizer.vocabulary_)}, "
          f"matrix shape : {tfidf_matrix.shape}")

    sparse_vectors: List[SparseVector] = []
    cx = tfidf_matrix.tocsr()
    for i in range(cx.shape[0]):
        row = cx.getrow(i)
        sparse_vectors.append(
            SparseVector(indices=row.indices.tolist(), values=row.data.tolist())
        )
    print(f"[Step 3] Generated {len(sparse_vectors)} sparse vectors")
    return vectorizer, sparse_vectors


# ── Step 4: Upsert into on-disk Qdrant ────────────────────────────────────────
def build_qdrant_store(
    line_data: List[Tuple[int, str]],
    dense_embs: np.ndarray,
    sparse_vecs: List[SparseVector],
    dense_dim: int,
    path: str = QDRANT_PATH,
    collection: str = COLLECTION_NAME,
) -> None:
    line_numbers = [ln for ln, _ in line_data]
    texts        = [t  for _, t in line_data]
    total        = len(texts)

    print(f"[Step 4] Opening on-disk Qdrant at '{path}' …")
    client = QdrantClient(path=path)

    # (Re)create collection
    if client.collection_exists(collection):
        print(f"[Step 4] Deleting existing collection '{collection}' …")
        client.delete_collection(collection)

    print(f"[Step 4] Creating collection '{collection}' (dense_dim={dense_dim}) …")
    client.create_collection(
        collection_name=collection,
        vectors_config={
            "dense": VectorParams(size=dense_dim, distance=Distance.COSINE),
        },
        sparse_vectors_config={
            "sparse": SparseVectorParams(
                index=SparseIndexParams(on_disk=True)
            ),
        },
    )

    # Batch upsert
    print(f"[Step 4] Upserting {total} points in batches of {BATCH_SIZE} …")
    for start in range(0, total, BATCH_SIZE):
        end    = min(start + BATCH_SIZE, total)
        points = [
            PointStruct(
                id=i,
                vector={
                    "dense":  dense_embs[i].tolist(),
                    "sparse": sparse_vecs[i],
                },
                payload={
                    # "text" is the content_payload_key consumed by LangChain
                    "text": texts[i],
                    # "metadata" is the metadata_payload_key consumed by LangChain
                    # (a nested dict so LangChain can add _id/_collection_name to it)
                    "metadata": {
                        "line_number": line_numbers[i],
                    },
                },
            )
            for i in range(start, end)
        ]
        client.upsert(collection_name=collection, points=points)
        print(f"  upserted {end}/{total}", end="\r")

    print(f"\n[Step 4] Done. Collection '{collection}' stored on disk at '{path}'")
    info = client.get_collection(collection)
    print(f"[Step 4] Points in collection: {info.points_count}")
    print(f"[Step 4] Dense dim stored    : {dense_dim}")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    # Step 1
    line_data = load_lines(DATA_FILE)
    texts     = [t for _, t in line_data]

    # Step 3 first — vectorizer is needed by the LSA fallback in Step 2
    vectorizer, sparse_vecs = compute_sparse_embeddings(texts)

    # Step 2
    dense_embs, dense_dim, method = compute_dense_embeddings(texts, vectorizer)

    # Persist vectorizer for search.py
    with open("tfidf_vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)
    print(f"[Saved] TF-IDF vectorizer → 'tfidf_vectorizer.pkl'")

    # Persist metadata so search.py knows which embedding method was used
    with open("embed_meta.pkl", "wb") as f:
        pickle.dump({"method": method, "dense_dim": dense_dim}, f)
    print(f"[Saved] Embedding metadata → 'embed_meta.pkl' (method={method})")

    # Step 4
    build_qdrant_store(line_data, dense_embs, sparse_vecs, dense_dim)

    print("\n[Ingest complete] Vector store is ready at './qdrant_store/'")


if __name__ == "__main__":
    main()
