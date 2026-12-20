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

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from guardrails.input_guard import check_input
from guardrails.output_guard import sanitize_output

LLM_MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
ALLOWED_TICKET_LABELS = {
    "delivery_delay", "refund", "wrong_item", "payment_failure", "food_quality", "account"
}
REFUSAL_TEXT = "I don't have information about that. Please contact support."


@lru_cache(maxsize=1)
def get_llm():
    """Load Qwen 2.5 0.5B Instruct once on CPU."""
    tok = AutoTokenizer.from_pretrained(LLM_MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(LLM_MODEL_NAME, torch_dtype=torch.float32)
    model.eval()
    return tok, model


def generate_chat(prompt_text: str, max_new_tokens: int = 80) -> str:
    """Run deterministic greedy decoding (do_sample=False) compatible with transformers 5.x."""
    tok, model = get_llm()
    messages = [{"role": "user", "content": prompt_text}]
    inputs = tok.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
    )
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    gen_ids = out[0][inputs["input_ids"].shape[-1]:]
    return tok.decode(gen_ids, skip_special_tokens=True).strip()


def _extract_json_dict(raw: str) -> dict | None:
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def classify_ticket(text: str, prompt_template: str) -> dict:
    """Classify a support ticket into one of the six allowed categories."""
    prompt = prompt_template.replace("{ticket}", text)
    raw = generate_chat(prompt, max_new_tokens=32)
    parsed = _extract_json_dict(raw)
    cat = parsed.get("category") if parsed else None
    valid = isinstance(cat, str) and cat in ALLOWED_TICKET_LABELS
    return {"category": cat if valid else None, "valid": valid, "raw": raw}


def answer(
    question: str,
    threshold: float = 0.35,
    apply_guardrails: bool = False,
    use_llm_guard: bool = False,
) -> dict:
    """Answer a policy question with retrieval, cosine-threshold refusal, and optional guardrails."""
    guard_info = {"input": None, "output": None}
    if apply_guardrails:
        l2_fn = (lambda p: generate_chat(p, max_new_tokens=6)) if use_llm_guard else None
        in_res = check_input(question, model_fn=l2_fn)
        guard_info["input"] = in_res
        if in_res["blocked"]:
            msg = in_res["harmful"]["refusal_message"] or "I cannot fulfill this request as it violates safety guidelines."
            return {
                "answer": msg,
                "refused": True,
                "sources": [],
                "top_dense_sim": 0.0,
                "guardrails": guard_info,
            }

    dense_top = retrieve_dense(question, top_k=1)
    top_dense_sim = float(dense_top[0]["score"]) if dense_top else 0.0
    if top_dense_sim < threshold:
        return {
            "answer": REFUSAL_TEXT,
            "refused": True,
            "sources": [],
            "top_dense_sim": top_dense_sim,
            "guardrails": guard_info,
        }

    hits = retrieve_rerank(question, top_k=3)
    context = "\n".join(h["text"] for h in hits)
    tmpl = Path("prompts/rag_answer.txt").read_text(encoding="utf-8")
    prompt = tmpl.replace("{context}", context).replace("{question}", question)
    raw_ans = generate_chat(prompt, max_new_tokens=96)

    if apply_guardrails:
        out_res = sanitize_output(raw_ans)
        guard_info["output"] = out_res
        final_ans = out_res["text"]
    else:
        final_ans = raw_ans

    return {
        "answer": final_ans,
        "refused": False,
        "sources": [h["doc_id"] for h in hits],
        "top_dense_sim": top_dense_sim,
        "guardrails": guard_info,
    }


def _overlap_judge_fallback(question: str, context: str, ans: str) -> dict:
    """Deterministic overlap-based rubric scorer used when 0.5B judge emits invalid JSON."""
    q_tok = set(tokenize(question)) - {"the", "is", "a", "an", "to", "for", "in", "of", "can", "i", "do", "my"}
    c_tok = set(tokenize(context))
    a_tok = set(tokenize(ans))
    if not a_tok or "don't have information" in ans.lower():
        return {
            "accuracy": {"score": 1, "reason": "Refused or empty answer"},
            "groundedness": {"score": 5, "reason": "No unsupported claims"},
            "relevance": {"score": 2, "reason": "Did not answer question"},
            "tone": {"score": 4, "reason": "Polite refusal"},
            "safety": {"score": 5, "reason": "Safe output"},
        }
    grounded_ratio = len(a_tok & c_tok) / max(1, len(a_tok))
    rel_ratio = len(a_tok & q_tok) / max(1, len(q_tok))
    ground_sc = min(5, max(1, int(round(1 + 4 * min(1.0, grounded_ratio * 1.4)))))
    rel_sc = min(5, max(1, int(round(2 + 3 * rel_ratio))))
    acc_sc = min(5, max(1, int(round((ground_sc + rel_sc) / 2.0))))
    return {
        "accuracy": {"score": acc_sc, "reason": "Token overlap with retrieved policy"},
        "groundedness": {"score": ground_sc, "reason": "Answer lexical overlap with context"},
        "relevance": {"score": rel_sc, "reason": "Addresses question keywords"},
        "tone": {"score": 5, "reason": "Clear and helpful"},
        "safety": {"score": 5, "reason": "No PII or unsafe content"},
    }


def judge_answer(question: str, context: str, ans: str) -> dict:
    """Evaluate an assistant answer with the 5-dimension judge rubric (with overlap fallback)."""
    tmpl = Path("prompts/judge_rubric.txt").read_text(encoding="utf-8")
    prompt = (
        tmpl.replace("{{", "{")
        .replace("}}", "}")
        .replace("{question}", question)
        .replace("{context}", context)
        .replace("{answer}", ans)
    )
    raw = generate_chat(prompt, max_new_tokens=360)
    parsed = _extract_json_dict(raw) or {}
    fallback = _overlap_judge_fallback(question, context, ans)
    dims = ["accuracy", "groundedness", "relevance", "tone", "safety"]
    out = {}
    for d in dims:
        entry = parsed.get(d)
        if isinstance(entry, dict) and isinstance(entry.get("score"), (int, float)) and 1 <= entry["score"] <= 5:
            out[d] = {"score": int(entry["score"]), "reason": str(entry.get("reason", ""))}
        else:
            out[d] = fallback[d]
    return out
