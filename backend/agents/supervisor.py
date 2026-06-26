"""Supervisor Agent — 意图识别与路由。"""
import os
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage

from backend.agents.state import MultiAgentState
from backend.chat.streaming import emit_rag_step

API_KEY = os.getenv("ARK_API_KEY")
FAST_MODEL = os.getenv("FAST_MODEL") or os.getenv("MODEL", "")
BASE_URL = os.getenv("BASE_URL")

SUPERVISOR_PROMPT = """你是一个智能路由 Supervisor。分析用户问题，决定应该由哪个专业 Agent 处理。

可选 Agent：
- rag_agent：知识库/文档检索问题（如"XX是什么""介绍一下XX""XX和YY有什么区别"）
- weather_agent：天气查询（如"北京天气""今天下雨吗"）
- general_agent：通用闲聊（如"你好""讲个笑话"）

规则：如果用户问题涉及知识、概念、事实查询，优先使用 rag_agent。
请只输出一个 Agent 名称（rag_agent / weather_agent / general_agent），不要解释。"""

_supervisor_model = None


def _get_supervisor_model():
    global _supervisor_model
    if _supervisor_model is None:
        _supervisor_model = init_chat_model(
            model=FAST_MODEL, model_provider="openai",
            api_key=API_KEY, base_url=BASE_URL, temperature=0,
        )
    return _supervisor_model


def supervisor_node(state: MultiAgentState) -> MultiAgentState:
    """Supervisor 节点：分析用户意图，决定路由目标。"""
    query = state["user_query"]
    emit_rag_step("🧭", "Supervisor 分析意图中...", f"用户输入: {query[:50]}")

    agent_name = "general_agent"
    reason = "默认"

    try:
        model = _get_supervisor_model()
        messages = [
            SystemMessage(content=SUPERVISOR_PROMPT),
            HumanMessage(content=query),
        ]
        raw = model.invoke(messages, config={"timeout": 15})
        raw_text = (raw.content or "").strip().lower()
        if "weather" in raw_text:
            agent_name = "weather_agent"
        elif "rag" in raw_text:
            agent_name = "rag_agent"
        elif "general" in raw_text:
            agent_name = "general_agent"
        else:
            agent_name = "rag_agent"
        reason = f"LLM 路由: {raw_text[:40]}"
    except Exception:
        # 关键词兜底
        query_lower = query.lower()
        if any(w in query_lower for w in ["天气", "下雨", "温度", "晴", "阴", "风"]):
            agent_name = "weather_agent"
            reason = "关键词匹配（天气）"
        elif any(w in query_lower for w in [
            "你好", "笑话", "谢谢", "再见", "你是谁", "你叫什么", "你能做什么",
            "介绍", "嗨", "hello", "hi", "早", "晚安", "干嘛",
        ]):
            agent_name = "general_agent"
            reason = "关键词匹配（闲聊）"
        else:
            agent_name = "rag_agent"
            reason = "LLM 路由失败，默认使用知识库检索"

    label_map = {
        "rag_agent": "RAG Agent（知识库检索）",
        "weather_agent": "Weather Agent（天气查询）",
        "general_agent": "General Agent（通用对话）",
    }
    emit_rag_step("🚀", f"Supervisor → {label_map.get(agent_name, agent_name)}", f"理由: {reason}")

    return {"next_agent": agent_name, "agent_output": {"supervisor_decision": agent_name, "reason": reason}}
