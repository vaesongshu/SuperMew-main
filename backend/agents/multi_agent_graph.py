"""Multi-Agent LangGraph 编排 — Supervisor 路由 + 专业 Agent + Verification 协作。"""
from langgraph.graph import StateGraph, END

from backend.agents.state import MultiAgentState
from backend.agents.supervisor import supervisor_node
from backend.agents.rag_agent import rag_agent_node
from backend.agents.weather_agent import weather_agent_node
from backend.agents.general_agent import general_agent_node
from backend.agents.verification_agent import verification_agent_node


def _route_to_agent(state: MultiAgentState) -> str:
    """根据 Supervisor 的决策路由到对应的专业 Agent。"""
    next_agent = state.get("next_agent", "general_agent")
    valid_agents = {"rag_agent", "weather_agent", "general_agent"}
    return next_agent if next_agent in valid_agents else "general_agent"


def _should_verify(state: MultiAgentState) -> str:
    """判定 RAG Agent 之后是否需要调用 Verification Agent。"""
    if state.get("conflict_detected"):
        return "verification_agent"
    return "finalize"


def _finalize_or_loop(state: MultiAgentState) -> str:
    """Verification 之后回到 Supervisor 决定是否继续。"""
    if state.get("final_answer"):
        return END
    return "supervisor"


def build_multi_agent_graph():
    """构建 Multi-Agent 协作图。"""
    graph = StateGraph(MultiAgentState)

    # 注册节点
    graph.add_node("supervisor", supervisor_node)
    graph.add_node("rag_agent", rag_agent_node)
    graph.add_node("weather_agent", weather_agent_node)
    graph.add_node("general_agent", general_agent_node)
    graph.add_node("verification_agent", verification_agent_node)

    # 入口：Supervisor
    graph.set_entry_point("supervisor")

    # Supervisor → 路由到专业 Agent
    graph.add_conditional_edges(
        "supervisor", _route_to_agent,
        {
            "rag_agent": "rag_agent",
            "weather_agent": "weather_agent",
            "general_agent": "general_agent",
        },
    )

    # RAG Agent → 冲突检测 → Verification
    graph.add_conditional_edges(
        "rag_agent", _should_verify,
        {"verification_agent": "verification_agent", "finalize": END},
    )

    # Verification → END（回到主流程输出）
    graph.add_edge("verification_agent", END)

    # Weather / General → END
    graph.add_edge("weather_agent", END)
    graph.add_edge("general_agent", END)

    return graph.compile()


multi_agent_graph = build_multi_agent_graph()


def run_multi_agent(user_query: str) -> dict:
    """运行 Multi-Agent 协作流程（非流式）。"""
    result = multi_agent_graph.invoke({
        "messages": [],
        "user_query": user_query,
        "next_agent": None,
        "agent_output": {},
        "final_answer": None,
        "conflict_detected": False,
        "conflict_context": None,
    })
    return {
        "response": result.get("final_answer", ""),
        "agent_output": result.get("agent_output", {}),
    }
