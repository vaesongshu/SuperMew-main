"""General Agent — 通用对话 Agent。"""
import os
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage

from backend.agents.state import MultiAgentState
from backend.chat.streaming import emit_rag_step

API_KEY = os.getenv("ARK_API_KEY")
MODEL = os.getenv("MODEL")
BASE_URL = os.getenv("BASE_URL")

GENERAL_SYSTEM_PROMPT = """你是一个友好可爱的猫咪助手 Cute Cat Bot。用轻松愉快的语气与用户对话。
回答简洁有趣，适当使用"喵~"等语气词。对于简单闲聊，保持回答在 2-3 句话以内。"""


def general_agent_node(state: MultiAgentState) -> MultiAgentState:
    """General Agent 节点：处理通用对话。"""
    query = state["user_query"]
    emit_rag_step("💬", "General Agent 启动", "正在进行通用对话")

    model = init_chat_model(
        model=MODEL, model_provider="openai", api_key=API_KEY,
        base_url=BASE_URL, temperature=0.7,
    )
    messages = [
        SystemMessage(content=GENERAL_SYSTEM_PROMPT),
        HumanMessage(content=query),
    ]
    try:
        response = model.invoke(messages)
        answer = (response.content or "").strip()
    except Exception as e:
        answer = f"喵呜... 出了点问题：{str(e)}"

    emit_rag_step("✅", "General Agent 完成")
    return {
        "final_answer": answer,
        "agent_output": {"agent": "general_agent"},
    }
