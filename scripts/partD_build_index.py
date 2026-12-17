"""Part D Task 2: Build and persist the ChromaDB cosine retrieval index for help_center.json."""

import json
from pathlib import Path
import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
import numpy as np
from sentence_transformers import SentenceTransformer

EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CHROMA_DIR = "chroma_store"
COLLECTION_NAME = "help_center"


def main() -> None:
    docs = json.loads(Path("data/help_center.json").read_text(encoding="utf-8"))
    raw_texts = [d["text"] for d in docs]
    indexed_texts = [f"{d['doc_id']}: {d['text']}" for d in docs]
    doc_ids = [d["doc_id"] for d in docs]
    metadatas = [{"doc_id": d["doc_id"], "category": d["doc_id"].split("-")[1]} for d in docs]

    # Report max lengths and verify chunk_size=300 leaves every policy intact
    max_raw_len = max(len(t) for t in raw_texts)
    max_idx_len = max(len(t) for t in indexed_texts)
    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=0)
    raw_chunks = splitter.create_documents(raw_texts)
    idx_chunks = splitter.create_documents(indexed_texts)
    assert len(raw_chunks) == len(docs) and len(idx_chunks) == len(docs)
    print(f"Max length -> policy text: {max_raw_len} chars | indexed string: {max_idx_len} chars")
    print(f"Recursive splitter (chunk_size=300): {len(raw_chunks)} raw chunks, {len(idx_chunks)} indexed chunks (18/18 intact)")

    # Embed with normalised 384-d embeddings
    model = SentenceTransformer(EMBED_MODEL_NAME)
    embs = model.encode(indexed_texts, normalize_embeddings=True)
    assert embs.shape == (len(docs), 384), f"Unexpected embedding shape: {embs.shape}"
    norms = np.linalg.norm(embs, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-6), f"Embeddings not unit length: {norms}"
    print(f"Embeddings verified -> shape: {embs.shape} | max |norm - 1|: {np.max(np.abs(norms - 1.0)):.2e}")

    # Persist into ChromaDB with cosine distance
    Path(CHROMA_DIR).mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    existing = [c.name for c in client.list_collections()]
    if COLLECTION_NAME in existing:
        client.delete_collection(COLLECTION_NAME)

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    collection.add(
        ids=doc_ids,
        documents=indexed_texts,
        embeddings=embs.tolist(),
        metadatas=metadatas,
    )
    print(f"ChromaDB collection '{COLLECTION_NAME}' count: {collection.count()}")

    # Metadata-filtered query (refund policies only: category == 'RF')
    q = "When do I get my money back for a cancelled order?"
    q_emb = model.encode([q], normalize_embeddings=True)[0].tolist()
    res = collection.query(
        query_embeddings=[q_emb],
        n_results=3,
        where={"category": "RF"},
    )
    print("\nMetadata-filtered query (category='RF'):")
    for did, dist, doc in zip(res["ids"][0], res["distances"][0], res["documents"][0]):
        print(f"  {did} | similarity={1.0 - dist:.4f} | {doc}")


if __name__ == "__main__":
    main()
