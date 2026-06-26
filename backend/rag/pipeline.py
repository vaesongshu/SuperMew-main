"""RAG Pipeline — 简化版（保留核心：检索→评分→重写→二次检索，移除复杂子图）。"""
from typing import Annotated, Literal, TypedDict, List, Optional
import operator
import os
from langchain.chat_models import init_chat_model
from langgraph.graph import StateGraph, END
from pydantic import BaseModel, Field

from backend.rag.utils import (
    retrieve_documents,
    step_back_expand,
    generate_hypothetical_document,
    dedupe_documents,
)
from backend.chat.streaming import emit_rag_step

API_KEY = os.getenv("ARK_API_KEY")
MODEL = os.getenv("MODEL")
BASE_URL = os.getenv("BASE_URL")
GRADE_MODEL = os.getenv("GRADE_MODEL", "gpt-4.1")

_grader_model = None
_router_model = None


def _get_grader_model():
    global _grader_model
    if not API_KEY or not GRADE_MODEL:
        return None
    if _grader_model is None:
        _grader_model = init_chat_model(
            model=GRADE_MODEL, model_provider="openai", api_key=API_KEY,
            base_url=BASE_URL, temperature=0, stream_usage=True,
        )
    return _grader_model


def _get_router_model():
    global _router_model
    if not API_KEY or not MODEL:
        return None
    if _router_model is None:
        _router_model = init_chat_model(
            model=MODEL, model_provider="openai", api_key=API_KEY,
            base_url=BASE_URL, temperature=0, stream_usage=True,
        )
    return _router_model


GRADE_PROMPT = (
    "You are a grader assessing relevance of a retrieved document to a user question.\n"
    "Here is the retrieved document:\n\n{context}\n\n"
    "Here is the user question: {question}\n"
    "If the document contains keyword(s) or semantic meaning related to the user question, grade it as relevant.\n"
    "Reply with exactly one word: 'yes' or 'no'. Do not output anything else."
)


class GradeDocuments(BaseModel):
    binary_score: str = Field(description="Relevance score: 'yes' if relevant, or 'no' if not relevant")


class RewriteStrategy(BaseModel):
    strategy: Literal["step_back", "hyde", "complex"]


class RAGState(TypedDict):
    question: str
    query: str
    context: str
    docs: List[dict]
    route: Optional[str]
    expansion_type: Optional[str]
    expanded_query: Optional[str]
    step_back_question: Optional[str]
    step_back_answer: Optional[str]
    hypothetical_doc: Optional[str]
    rag_trace: Optional[dict]


def _format_docs(docs: List[dict]) -> str:
    if not docs:
        return ""
    chunks = []
    for i, doc in enumerate(docs, 1):
        source = doc.get("filename", "Unknown")
        page = doc.get("page_number", "N/A")
        text = doc.get("text", "")
        chunks.append(f"[{i}] {source} (Page {page}):\n{text}")
    return "\n\n---\n\n".join(chunks)


# ---------------------------------------------------------------------------
# RAG 节点
# ---------------------------------------------------------------------------

def retrieve_initial(state: RAGState) -> RAGState:
    query = state["question"]
    emit_rag_step("🔍", "正在检索知识库...", f"查询: {query[:50]}")
    retrieved = retrieve_documents(query, top_k=5)
    results = retrieved.get("docs", [])
    retrieve_meta = retrieved.get("meta", {})
    context = _format_docs(results)
    emit_rag_step("✅", f"检索完成，找到 {len(results)} 个片段",
                   f"模式: {retrieve_meta.get('retrieval_mode', 'hybrid')}")
    if not results:
        emit_rag_step("⚠️", "无可用片段，将强制 step-back 扩展检索")
    rag_trace = {
        "tool_used": True, "tool_name": "search_knowledge_base",
        "query": query, "expanded_query": query,
        "retrieved_chunks": results, "initial_retrieved_chunks": results,
        "retrieval_stage": "initial", **retrieve_meta,
    }
    return {"query": query, "docs": results, "context": context, "rag_trace": rag_trace}


def _route_after_initial(state: RAGState) -> Literal["grade_documents", "rewrite_question"]:
    return "rewrite_question" if not state.get("docs") else "grade_documents"


def grade_documents_node(state: RAGState) -> RAGState:
    grader = _get_grader_model()
    emit_rag_step("📊", "正在评估文档相关性...")
    if not grader:
        emit_rag_step("⚠️", "评估模型不可用，跳过评估")
        return {"route": "rewrite_question", "rag_trace": {
            **(state.get("rag_trace") or {}),
            "grade_score": "unknown", "grade_route": "rewrite_question", "rewrite_needed": True,
        }}
    question = state["question"]
    context = state.get("context", "")
    prompt = GRADE_PROMPT.format(question=question, context=context)
    # 不用 structured_output（兼容性问题），用纯文本解析 + 超时兜底
    try:
        raw = grader.invoke([{"role": "user", "content": prompt}], config={"timeout": 30})
        raw_text = (raw.content or "").strip().lower()
        score = "yes" if "yes" in raw_text else "no"
    except Exception:
        emit_rag_step("⚠️", "评估超时，跳过评估")
        score = "no"
    route = "generate_answer" if score == "yes" else "rewrite_question"
    if route == "generate_answer":
        emit_rag_step("✅", "文档相关性评估通过", f"评分: {score}")
    else:
        emit_rag_step("⚠️", "文档相关性不足，将重写查询", f"评分: {score}")
    grade_update = {"grade_score": score, "grade_route": route, "rewrite_needed": route == "rewrite_question"}
    rag_trace = state.get("rag_trace", {}) or {}
    rag_trace.update(grade_update)
    return {"route": route, "rag_trace": rag_trace}


def rewrite_question_node(state: RAGState) -> RAGState:
    question = state["question"]
    force_step_back = not state.get("docs")
    emit_rag_step("✏️", "正在重写查询...")

    if force_step_back:
        strategy = "step_back"
    else:
        router = _get_router_model()
        strategy = "step_back"
        if router:
            prompt = (
                "请根据用户问题选择最合适的查询扩展策略，仅输出策略名。\n"
                "- step_back：包含具体名称、日期、代码等细节，需先理解通用概念。\n"
                "- hyde：模糊、概念性、需要解释或定义的问题。\n"
                "- complex：多步骤、需要分解或综合多种信息的复杂问题。\n"
                f"用户问题：{question}"
            )
            try:
                # 不用 structured_output，改用纯文本解析
                raw = router.invoke(
                    [{"role": "user", "content": prompt}],
                    config={"timeout": 30},
                )
                raw_text = (raw.content or "").strip().lower()
                if "hyde" in raw_text and "step_back" not in raw_text:
                    strategy = "hyde"
                elif "complex" in raw_text:
                    strategy = "complex"
                else:
                    strategy = "step_back"
            except Exception:
                strategy = "step_back"

    expanded_query = question
    step_back_question = ""
    step_back_answer = ""
    hypothetical_doc = ""

    if strategy in ("step_back", "complex"):
        emit_rag_step("🧠", f"使用策略: {strategy}", "生成退步问题")
        step_back = step_back_expand(question)
        step_back_question = step_back.get("step_back_question", "")
        step_back_answer = step_back.get("step_back_answer", "")
        expanded_query = step_back.get("expanded_query", question)

    if not force_step_back and strategy in ("hyde", "complex"):
        emit_rag_step("📝", "HyDE 假设性文档生成中...")
        hypothetical_doc = generate_hypothetical_document(question)

    rag_trace = state.get("rag_trace", {}) or {}
    rag_trace.update({
        "rewrite_strategy": strategy, "rewrite_query": expanded_query,
        "grade_skipped": force_step_back,
    })
    return {
        "expansion_type": strategy, "expanded_query": expanded_query,
        "step_back_question": step_back_question, "step_back_answer": step_back_answer,
        "hypothetical_doc": hypothetical_doc, "rag_trace": rag_trace,
    }


def retrieve_expanded(state: RAGState) -> RAGState:
    strategy = state.get("expansion_type") or "step_back"
    emit_rag_step("🔄", "使用扩展查询重新检索...", f"策略: {strategy}")
    results: List[dict] = []

    if strategy in ("hyde", "complex"):
        hypothetical_doc = state.get("hypothetical_doc") or generate_hypothetical_document(state["question"])
        retrieved_hyde = retrieve_documents(hypothetical_doc, top_k=5)
        results.extend(retrieved_hyde.get("docs", []))
        emit_rag_step("🧱", "HyDE 检索", f"找到 {len(retrieved_hyde.get('docs', []))} 个片段")

    if strategy in ("step_back", "complex"):
        expanded_query = state.get("expanded_query") or state["question"]
        retrieved_stepback = retrieve_documents(expanded_query, top_k=5)
        results.extend(retrieved_stepback.get("docs", []))
        emit_rag_step("🧱", "Step-back 检索", f"找到 {len(retrieved_stepback.get('docs', []))} 个片段")

    deduped = dedupe_documents(results)
    for idx, item in enumerate(deduped, 1):
        item["rrf_rank"] = idx

    context = _format_docs(deduped)
    emit_rag_step("✅", f"扩展检索完成，共 {len(deduped)} 个去重片段")
    rag_trace = state.get("rag_trace", {}) or {}
    rag_trace.update({
        "expanded_query": state.get("expanded_query") or state["question"],
        "step_back_question": state.get("step_back_question", ""),
        "step_back_answer": state.get("step_back_answer", ""),
        "hypothetical_doc": state.get("hypothetical_doc", ""),
        "expansion_type": strategy,
        "retrieved_chunks": deduped,
        "expanded_retrieved_chunks": deduped,
        "retrieval_stage": "expanded",
    })
    return {"docs": deduped, "context": context, "rag_trace": rag_trace}


# ---------------------------------------------------------------------------
# RAG 图构建
# ---------------------------------------------------------------------------

def build_rag_graph():
    graph = StateGraph(RAGState)
    graph.add_node("retrieve_initial", retrieve_initial)
    graph.add_node("grade_documents", grade_documents_node)
    graph.add_node("rewrite_question", rewrite_question_node)
    graph.add_node("retrieve_expanded", retrieve_expanded)

    graph.set_entry_point("retrieve_initial")
    graph.add_conditional_edges(
        "retrieve_initial", _route_after_initial,
        {"grade_documents": "grade_documents", "rewrite_question": "rewrite_question"},
    )
    graph.add_conditional_edges(
        "grade_documents", lambda state: state.get("route"),
        {"generate_answer": END, "rewrite_question": "rewrite_question"},
    )
    graph.add_edge("rewrite_question", "retrieve_expanded")
    graph.add_edge("retrieve_expanded", END)
    return graph.compile()


rag_graph = build_rag_graph()


def run_rag_graph(question: str) -> dict:
    return rag_graph.invoke({
        "question": question, "query": question,
        "context": "", "docs": [],
        "route": None, "expansion_type": None, "expanded_query": None,
        "step_back_question": None, "step_back_answer": None,
        "hypothetical_doc": None, "rag_trace": None,
    })
