"""RAG Agent — 知识库检索专业 Agent，内置冲突检测与 Verification 协作。"""
import os
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage

from backend.rag.pipeline import run_rag_graph
from backend.agents.state import MultiAgentState
from backend.chat.streaming import emit_rag_step

API_KEY = os.getenv("ARK_API_KEY")
MODEL = os.getenv("MODEL")
BASE_URL = os.getenv("BASE_URL")

RAG_SYSTEM_PROMPT = """你是一个知识库检索 Agent。你的任务是基于检索到的文档内容回答用户问题。

规则：
1. 回答时引用来源，用 [1]、[2] 等编号标注。
2. 若检索结果不足以回答问题，诚实告知。
3. 若发现来自不同文档的信息存在矛盾，请在回答中标注"⚠️ 来源冲突"，并说明冲突点。
4. 回答简洁准确，不要编造信息。"""


def _build_rag_prompt(query: str, context: str) -> list:
    return [
        SystemMessage(content=RAG_SYSTEM_PROMPT),
        HumanMessage(content=f"用户问题：{query}\n\n检索到的文档内容：\n{context}\n\n请基于以上文档内容回答问题。"),
    ]


def _detect_conflicts(context: str) -> bool:
    """简单冲突检测：检查上下文中是否存在冲突标记或矛盾陈述。"""
    if not context:
        return False
    indicators = ["与前述", "矛盾", "不一致", "不同说法", "冲突", "与此不同", "另一方面"]
    lines = [l.strip() for l in context.split("\n") if l.strip()]
    if len(lines) < 3:
        return False
    return any(ind in context for ind in indicators)


def rag_agent_node(state: MultiAgentState) -> MultiAgentState:
    """RAG Agent 节点：执行检索 → 生成回答 → 检测冲突 → 可能触发 Verification。"""
    query = state["user_query"]
    emit_rag_step("📚", "RAG Agent 启动", "正在执行知识库检索流水线")

    # Step 1: 执行 RAG 检索
    rag_result = run_rag_graph(query)
    docs = rag_result.get("docs", []) if isinstance(rag_result, dict) else []
    rag_trace = rag_result.get("rag_trace", {}) if isinstance(rag_result, dict) else {}
    context = rag_trace.get("context", "") or ""

    if not docs:
        return {
            "final_answer": "抱歉，在知识库中未找到相关信息。",
            "agent_output": {"agent": "rag_agent", "docs_found": 0, "rag_trace": rag_trace},
        }

    # Step 2: 冲突检测
    context_text = "\n\n".join(
        [f"[{i+1}] {d.get('filename','?')} (p{d.get('page_number','?')}): {d.get('text','')}"
         for i, d in enumerate(docs)]
    )
    has_conflict = _detect_conflicts(context_text)

    # Step 3: 生成回答
    model = init_chat_model(
        model=MODEL, model_provider="openai", api_key=API_KEY,
        base_url=BASE_URL, temperature=0.3,
    )
    messages = _build_rag_prompt(query, context_text)
    try:
        response = model.invoke(messages)
        answer = (response.content or "").strip()
    except Exception as e:
        answer = f"RAG Agent 生成回答失败: {str(e)}"

    if has_conflict:
        emit_rag_step("⚠️", "检测到文档冲突", "将调用 Verification Agent 进行事实核查")
        # 标记冲突，交由 Supervisor 决定是否调用 Verification Agent
        return {
            "final_answer": answer,
            "conflict_detected": True,
            "conflict_context": context_text,
            "agent_output": {
                "agent": "rag_agent", "docs_found": len(docs),
                "has_conflict": True, "rag_trace": rag_trace,
            },
        }

    emit_rag_step("✅", f"RAG Agent 完成", f"找到 {len(docs)} 个相关文档")
    return {
        "final_answer": answer,
        "agent_output": {
            "agent": "rag_agent", "docs_found": len(docs),
            "has_conflict": False, "rag_trace": rag_trace,
        },
    }
