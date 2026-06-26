"""RAG 工具函数：混合检索 + Rerank + 查询重写（简化版，移除 Auto-merging）。"""
from typing import List, Dict, Any, Optional
import os
import json
import requests

from backend.indexing.milvus_client import get_milvus_store
from backend.indexing.embedding import embedding_service as _embedding_service
from langchain.chat_models import init_chat_model

ARK_API_KEY = os.getenv("ARK_API_KEY")
MODEL = os.getenv("MODEL")
BASE_URL = os.getenv("BASE_URL")
RERANK_MODEL = os.getenv("RERANK_MODEL")
RERANK_BINDING_HOST = os.getenv("RERANK_BINDING_HOST")
RERANK_API_KEY = os.getenv("RERANK_API_KEY")

_milvus_manager = get_milvus_store()
_stepback_model = None


def _read_positive_int_env(name: str, default: int) -> int:
    try:
        return max(int(os.getenv(name, str(default))), 1)
    except ValueError:
        return default


RETRIEVAL_CANDIDATE_MULTIPLIER = _read_positive_int_env("RETRIEVAL_CANDIDATE_MULTIPLIER", 3)


def _resolve_candidate_k(top_k: int) -> int:
    """候选池大小 = max(top_k × multiplier, top_k)。"""
    return max(top_k * RETRIEVAL_CANDIDATE_MULTIPLIER, top_k)


def _build_trace_meta(retrieval_mode: str, candidate_k: int, top_k: int,
                       recall_count: int, post_rerank_count: int, final_count: int,
                       rerank_error: Optional[str] = None) -> Dict[str, Any]:
    return {
        "retrieval_mode": retrieval_mode,
        "candidate_k": candidate_k,
        "retrieval_top_k": top_k,
        "retrieval_candidate_multiplier": RETRIEVAL_CANDIDATE_MULTIPLIER,
        "recall_count": recall_count,
        "post_rerank_count": post_rerank_count,
        "post_threshold_count": final_count,
        "rerank_enabled": bool(RERANK_MODEL and RERANK_API_KEY and RERANK_BINDING_HOST),
        "rerank_applied": False,
        "rerank_model": RERANK_MODEL,
        "rerank_endpoint": _get_rerank_endpoint(),
        "rerank_error": rerank_error,
        "retrieval_empty": final_count == 0,
    }


def _get_rerank_endpoint() -> str:
    if not RERANK_BINDING_HOST:
        return ""
    host = RERANK_BINDING_HOST.strip().rstrip("/")
    return host if host.endswith("/v1/rerank") else f"{host}/v1/rerank"


def _effective_score(doc: dict) -> Optional[float]:
    rerank_score = doc.get("rerank_score")
    if rerank_score is not None:
        return float(rerank_score)
    score = doc.get("score")
    if score is not None:
        return float(score)
    return None


def _sort_by_rank_score(docs: List[dict]) -> List[dict]:
    return sorted(docs, key=lambda item: _effective_score(item) or 0.0, reverse=True)


def dedupe_documents(docs: List[dict]) -> List[dict]:
    """按 chunk_id 去重；重复项保留更高分。"""
    by_key: Dict[str, dict] = {}
    for item in docs:
        chunk_id = (item.get("chunk_id") or "").strip()
        key = chunk_id or f"{item.get('filename')}|{item.get('page_number')}|{item.get('text')}"
        if key in by_key:
            exist_score = _effective_score(by_key[key]) or 0.0
            new_score = _effective_score(item) or 0.0
            if new_score > exist_score:
                by_key[key] = item
        else:
            by_key[key] = item
    return list(by_key.values())


def _rerank_documents(query: str, docs: List[dict], top_k: int) -> List[dict]:
    if not docs:
        return []
    docs_with_rank = [{**doc, "rrf_rank": i} for i, doc in enumerate(docs, 1)]
    if not RERANK_MODEL or not RERANK_API_KEY or not RERANK_BINDING_HOST:
        return _sort_by_rank_score(docs_with_rank)[:top_k]

    endpoint = _get_rerank_endpoint()
    payload = {
        "model": RERANK_MODEL,
        "query": query,
        "documents": [doc.get("text", "") for doc in docs_with_rank],
        "top_n": min(top_k, len(docs_with_rank)),
        "return_documents": False,
    }
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {RERANK_API_KEY}"}
    try:
        response = requests.post(endpoint, headers=headers, json=payload, timeout=15)
        if response.status_code >= 400:
            return _sort_by_rank_score(docs_with_rank)[:top_k]
        items = response.json().get("results", [])
        reranked = []
        for item in items:
            idx = item.get("index")
            if isinstance(idx, int) and 0 <= idx < len(docs_with_rank):
                doc = dict(docs_with_rank[idx])
                score = item.get("relevance_score")
                if score is not None:
                    doc["rerank_score"] = score
                reranked.append(doc)
        return reranked[:top_k] if reranked else _sort_by_rank_score(docs_with_rank)[:top_k]
    except Exception:
        return _sort_by_rank_score(docs_with_rank)[:top_k]


def retrieve_documents(query: str, top_k: int = 5) -> Dict[str, Any]:
    """混合检索（Dense + Sparse + RRF）→ Rerank。失败时自动降级为 Dense-only。"""
    candidate_k = _resolve_candidate_k(top_k)
    filter_expr = "id >= 0"

    def _do_hybrid():
        dense_embeddings = _embedding_service.get_embeddings([query])
        return _milvus_manager.hybrid_retrieve(
            dense_embedding=dense_embeddings[0], query=query,
            top_k=candidate_k, filter_expr=filter_expr,
        )

    try:
        recalled = _do_hybrid()
        retrieval_mode = "hybrid"
    except Exception:
        try:
            dense_embeddings = _embedding_service.get_embeddings([query])
            recalled = _milvus_manager.dense_retrieve(
                dense_embedding=dense_embeddings[0], top_k=candidate_k, filter_expr=filter_expr,
            )
            retrieval_mode = "dense_fallback"
        except Exception:
            return {
                "docs": [],
                "meta": _build_trace_meta("failed", candidate_k, top_k, 0, 0, 0, "retrieve_failed"),
            }

    rerank_error = None
    try:
        reranked = _rerank_documents(query=query, docs=recalled, top_k=top_k)
    except Exception as e:
        reranked = _sort_by_rank_score(recalled)[:top_k]
        rerank_error = str(e)

    final_docs = reranked
    meta = _build_trace_meta(
        retrieval_mode, candidate_k, top_k,
        recall_count=len(recalled),
        post_rerank_count=len(reranked),
        final_count=len(final_docs),
        rerank_error=rerank_error,
    )
    meta["rerank_applied"] = bool(not rerank_error and meta["rerank_enabled"])
    return {"docs": final_docs, "meta": meta}


# ---------------------------------------------------------------------------
# 查询重写 (Step-back / HyDE)
# ---------------------------------------------------------------------------

def _get_stepback_model():
    global _stepback_model
    if not ARK_API_KEY or not MODEL:
        return None
    if _stepback_model is None:
        _stepback_model = init_chat_model(
            model=MODEL, model_provider="openai", api_key=ARK_API_KEY,
            base_url=BASE_URL, temperature=0.2,
        )
    return _stepback_model


def _generate_step_back_question(query: str) -> str:
    model = _get_stepback_model()
    if not model:
        return ""
    prompt = (
        "请将用户的具体问题抽象成更高层次、更概括的'退步问题'，"
        "用于探寻背后的通用原理或核心概念。只输出退步问题一句话，不要解释。\n"
        f"用户问题：{query}"
    )
    try:
        return (model.invoke(prompt).content or "").strip()
    except Exception:
        return ""


def _answer_step_back_question(step_back_question: str) -> str:
    model = _get_stepback_model()
    if not model or not step_back_question:
        return ""
    prompt = (
        "请简要回答以下退步问题，提供通用原理/背景知识，控制在120字以内。只输出答案。\n"
        f"退步问题：{step_back_question}"
    )
    try:
        return (model.invoke(prompt).content or "").strip()
    except Exception:
        return ""


def generate_hypothetical_document(query: str) -> str:
    model = _get_stepback_model()
    if not model:
        return ""
    prompt = (
        "请基于用户问题生成一段'假设性文档'，内容应像真实资料片段，"
        "用于帮助检索相关信息。只输出文档正文，不要标题或解释。\n"
        f"用户问题：{query}"
    )
    try:
        return (model.invoke(prompt).content or "").strip()
    except Exception:
        return ""


def step_back_expand(query: str) -> dict:
    step_back_question = _generate_step_back_question(query)
    step_back_answer = _answer_step_back_question(step_back_question)
    expanded_query = (
        f"{query}\n\n退步问题：{step_back_question}\n退步问题答案：{step_back_answer}"
        if step_back_question or step_back_answer else query
    )
    return {
        "step_back_question": step_back_question,
        "step_back_answer": step_back_answer,
        "expanded_query": expanded_query,
    }
