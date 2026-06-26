"""Verification Agent — 事实核查 Agent，处理 RAG Agent 检测到的文档冲突。"""
import os
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage

from backend.agents.state import MultiAgentState
from backend.chat.streaming import emit_rag_step

API_KEY = os.getenv("ARK_API_KEY")
MODEL = os.getenv("MODEL")
BASE_URL = os.getenv("BASE_URL")

VERIFICATION_PROMPT = """你是一个专业的事实核查 Agent。你收到了一份存在内部矛盾或冲突的文档集合，
你的任务是仔细分析这些冲突，并给出裁决。

分析要求：
1. 逐条指出文档中相互矛盾的陈述。
2. 基于以下原则判断哪一方更可信：
   - 更具体、更详细的陈述优先
   - 有数字/数据的陈述优先
   - 来源更可靠的优先
   - 若无法判断，标注"无法裁决"
3. 给出最终整合结论。

请以结构化方式输出，包含"冲突点"、"分析"、"裁决"三个部分。"""


def verification_agent_node(state: MultiAgentState) -> MultiAgentState:
    """Verification Agent 节点：分析 RAG Agent 发现的冲突信息。"""
    emit_rag_step("🔬", "Verification Agent 启动", "正在核查文档冲突")

    conflict_context = state.get("conflict_context", "")
    query = state["user_query"]
    rag_answer = state.get("final_answer", "")

    if not conflict_context:
        emit_rag_step("✅", "Verification Agent 跳过", "无冲突上下文")
        return {"conflict_detected": False}

    model = init_chat_model(
        model=MODEL, model_provider="openai", api_key=API_KEY,
        base_url=BASE_URL, temperature=0,
    )
    messages = [
        SystemMessage(content=VERIFICATION_PROMPT),
        HumanMessage(content=(
            f"用户原始问题：{query}\n\n"
            f"RAG Agent 的初步回答：{rag_answer}\n\n"
            f"存在冲突的文档内容：\n{conflict_context}\n\n"
            f"请对以上文档中的冲突进行核查分析。"
        )),
    ]
    try:
        verification_result = (model.invoke(messages).content or "").strip()
    except Exception as e:
        verification_result = f"核查失败: {str(e)}"

    # 将核查结果附加到原回答后面
    enriched_answer = (
        f"{rag_answer}\n\n"
        f"---\n"
        f"🔍 **事实核查结果**：\n{verification_result}"
    )

    emit_rag_step("✅", "Verification Agent 完成", "冲突核查已追加到回答中")
    return {
        "final_answer": enriched_answer,
        "conflict_detected": False,
        "agent_output": {"agent": "verification_agent", "verified": True},
    }
