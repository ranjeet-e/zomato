"""Part D & E callable support assistant: retrieval, triage, grounded answers, and judge."""

from functools import lru_cache
import json
from pathlib import Path
import re
import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CHROMA_DIR = "chroma_store"
COLLECTION_NAME = "help_center"
TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Split on non-alphanumeric characters so IDs like ZPOL-GC-04 become ['zpol', 'gc', '04']."""
    return TOKEN_RE.findall(text.lower())


@lru_cache(maxsize=1)
def get_corpus() -> list[dict]:
    docs = json.loads(Path("data/help_center.json").read_text(encoding="utf-8"))
    return [
        {"doc_id": d["doc_id"], "text": d["text"], "indexed": f"{d['doc_id']}: {d['text']}"}
        for d in docs
    ]


@lru_cache(maxsize=1)
def get_embedder() -> SentenceTransformer:
    return SentenceTransformer(EMBED_MODEL_NAME)


@lru_cache(maxsize=1)
def get_cross_encoder() -> CrossEncoder:
    return CrossEncoder(RERANK_MODEL_NAME)


@lru_cache(maxsize=1)
def get_chroma_collection():
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    return client.get_collection(COLLECTION_NAME)


@lru_cache(maxsize=1)
def get_bm25() -> BM25Okapi:
    corpus = get_corpus()
    tokenized = [tokenize(d["indexed"]) for d in corpus]
    return BM25Okapi(tokenized)


def retrieve_dense(question: str, top_k: int = 10) -> list[dict]:
    """Dense cosine similarity retrieval via ChromaDB."""
    col = get_chroma_collection()
    q_emb = get_embedder().encode([question], normalize_embeddings=True)[0].tolist()
    res = col.query(query_embeddings=[q_emb], n_results=min(top_k, col.count()))
    return [
        {"doc_id": did, "text": doc, "score": float(1.0 - dist)}
        for did, dist, doc in zip(res["ids"][0], res["distances"][0], res["documents"][0])
    ]


def retrieve_bm25(question: str, top_k: int = 10) -> list[dict]:
    """BM25 keyword retrieval keeping only documents with strictly positive score."""
    corpus = get_corpus()
    bm25 = get_bm25()
    scores = bm25.get_scores(tokenize(question))
    ranked = sorted(
        [(corpus[i]["doc_id"], corpus[i]["indexed"], float(s)) for i, s in enumerate(scores) if s > 0.0],
        key=lambda x: -x[2],
    )[:top_k]
    return [{"doc_id": did, "text": doc, "score": s} for did, doc, s in ranked]


def retrieve_hybrid(question: str, top_k: int = 10, k_rrf: int = 60) -> list[dict]:
    """Reciprocal Rank Fusion (k=60) over top 10 dense and top 10 BM25 rankings."""
    dense_hits = retrieve_dense(question, top_k=10)
    bm25_hits = retrieve_bm25(question, top_k=10)

    rrf_scores: dict[str, float] = {}
    doc_texts: dict[str, str] = {}
    for rank, item in enumerate(dense_hits, start=1):
        did = item["doc_id"]
        rrf_scores[did] = rrf_scores.get(did, 0.0) + 1.0 / (k_rrf + rank)
        doc_texts[did] = item["text"]
    for rank, item in enumerate(bm25_hits, start=1):
        did = item["doc_id"]
        rrf_scores[did] = rrf_scores.get(did, 0.0) + 1.0 / (k_rrf + rank)
        doc_texts[did] = item["text"]

    ranked = sorted(rrf_scores.items(), key=lambda kv: -kv[1])[:top_k]
    return [{"doc_id": did, "text": doc_texts[did], "score": float(sc)} for did, sc in ranked]


def retrieve_rerank(question: str, top_k: int = 10) -> list[dict]:
    """Re-order the top 10 hybrid candidates using a local cross-encoder."""
    hybrid_hits = retrieve_hybrid(question, top_k=10)
    if not hybrid_hits:
        return []
    pairs = [(question, item["text"]) for item in hybrid_hits]
    ce_scores = get_cross_encoder().predict(pairs)
    rescored = sorted(
        [
            {"doc_id": item["doc_id"], "text": item["text"], "score": float(sc)}
            for item, sc in zip(hybrid_hits, ce_scores)
        ],
        key=lambda x: -x["score"],
    )[:top_k]
    return rescored
