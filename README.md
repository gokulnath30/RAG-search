# RAG Hybrid Search — Shakespeare Corpus

A hybrid search pipeline over Shakespeare's complete works, combining **dense semantic embeddings** and **sparse TF-IDF vectors** stored in an on-disk [Qdrant](https://qdrant.tech/) vector database. Search is powered by LangChain and Qdrant's native Reciprocal Rank Fusion (RRF).

---

## Architecture

```
shakespeare.txt
      │
      ▼
 ingest.py
  ├── Step 1: Read non-blank lines
  ├── Step 2: Dense embeddings
  │     ├── Primary  → SentenceTransformer (all-MiniLM-L6-v2, 384-dim)
  │     └── Fallback → TF-IDF + TruncatedSVD / LSA (128-dim)
  ├── Step 3: Sparse embeddings (TF-IDF → BM25-style SparseVector)
  └── Step 4: Upsert to on-disk Qdrant (./qdrant_store/)

 search.py  (Step 5)
  ├── Mode A: LangChain QdrantVectorStore — dense-only similarity_search()
  └── Mode B: Qdrant native query API    — hybrid RRF (dense + sparse)
```

---

## Features

| Feature | Detail |
|---|---|
| **Dense embeddings** | `all-MiniLM-L6-v2` via SentenceTransformers (384-dim, L2-normalised) |
| **Offline fallback** | TF-IDF + TruncatedSVD (LSA, 128-dim) — no internet required |
| **Sparse embeddings** | TF-IDF vectorizer (up to 30 k features, sublinear TF scaling) |
| **Vector store** | Qdrant on-disk collection with named dense + sparse vector slots |
| **Hybrid fusion** | Qdrant prefetch + Reciprocal Rank Fusion (RRF) |
| **LangChain integration** | `QdrantVectorStore` wrapper for drop-in similarity search |

---

## Project Structure

```
RAG-search/
├── shakespeare.txt        # Corpus (~94 k lines of Shakespeare)
├── ingest.py              # Ingestion pipeline (Steps 1–4)
├── search.py              # Search pipeline (Step 5)
├── requirements.txt       # Python dependencies
├── qdrant_store/          # On-disk Qdrant collection (generated)
├── tfidf_vectorizer.pkl   # Fitted TF-IDF vectorizer (generated)
├── lsa_svd.pkl            # TruncatedSVD model — LSA fallback (generated)
└── embed_meta.pkl         # Embedding method metadata (generated)
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run ingestion

```bash
python ingest.py
```

This will:
- Read every non-blank line from `shakespeare.txt`
- Compute dense embeddings (SentenceTransformer, or LSA if offline)
- Compute sparse TF-IDF vectors
- Write all vectors + payloads to `./qdrant_store/`
- Save `tfidf_vectorizer.pkl`, `lsa_svd.pkl`, and `embed_meta.pkl`

### 3. Run search

```bash
python search.py
```

Runs the sample query `"love is blind and lovers cannot see"` through both search modes and prints ranked results with line numbers.

---

## Search Modes

### A) Dense-only (LangChain)

Uses `QdrantVectorStore.similarity_search()` with cosine distance on the dense vector slot.

```python
store.similarity_search("to be or not to be", k=5)
```

### B) Hybrid RRF (Qdrant native)

Performs two prefetch passes (dense + sparse) and re-ranks with Reciprocal Rank Fusion:

```python
client.query_points(
    collection_name="shakespeare_hybrid",
    prefetch=[
        Prefetch(query=dense_vec,  using="dense",  limit=10),
        Prefetch(query=sparse_vec, using="sparse", limit=10),
    ],
    query=FusionQuery(fusion=Fusion.RRF),
    limit=5,
)
```

---

## Embedding Strategy

| Condition | Dense method | Dim |
|---|---|---|
| SentenceTransformer reachable | `all-MiniLM-L6-v2` | 384 |
| Air-gapped / HuggingFace hub unreachable | TF-IDF + TruncatedSVD (LSA) | 128 |

The chosen method and dimension are persisted in `embed_meta.pkl` so `search.py` automatically uses the same projection at query time.

---

## Dependencies

| Package | Purpose |
|---|---|
| `sentence-transformers` | Dense neural embeddings |
| `qdrant-client` | Vector store client & native hybrid search |
| `langchain` + `langchain-qdrant` | High-level retrieval interface |
| `scikit-learn` | TF-IDF vectorizer & TruncatedSVD (LSA fallback) |
| `numpy` | Vector arithmetic & normalisation |
| `model2vec` | Fast static embeddings (optional utility) |

---

## Configuration

Key constants are defined at the top of each script and can be adjusted without touching the logic:

| Constant | File | Default | Description |
|---|---|---|---|
| `DATA_FILE` | `ingest.py` | `shakespeare.txt` | Input corpus path |
| `QDRANT_PATH` | both | `./qdrant_store` | On-disk Qdrant location |
| `COLLECTION_NAME` | both | `shakespeare_hybrid` | Qdrant collection name |
| `DENSE_MODEL` | both | `all-MiniLM-L6-v2` | SentenceTransformer model ID |
| `DENSE_DIM_ST` | `ingest.py` | `384` | SentenceTransformer output dim |
| `DENSE_DIM_LSA` | `ingest.py` | `128` | LSA fallback dim |
| `BATCH_SIZE` | `ingest.py` | `64` | Encoding & upsert batch size |
| `TOP_K` | `search.py` | `5` | Number of results to return |
