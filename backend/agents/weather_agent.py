"""Weather Agent — 天气查询专业 Agent。"""
import re
from backend.tools.weather import get_current_weather
from backend.agents.state import MultiAgentState
from backend.chat.streaming import emit_rag_step


def _extract_city(query: str) -> str:
    """从查询中智能提取城市名：去掉天气关键词，剩余即为城市。"""
    cleaned = re.sub(
        r"(今天|明天|后天|现在|今日|明后天|帮我|查一下|查询|一下|的|天气|怎么样|如何|怎样|了|吗|呢|吧|呀|请|问)",
        "", query
    ).strip()
    if len(cleaned) > 6:
        m = re.search(r"[一-鿿]{2,3}(?:市|县|区)?", cleaned)
        if m:
            cleaned = m.group()
    return cleaned or query


def weather_agent_node(state: MultiAgentState) -> MultiAgentState:
    """Weather Agent 节点：调用高德天气 API，失败时自动补"市"重试。"""
    query = state["user_query"]
    emit_rag_step("🌤️", "Weather Agent 启动", "正在查询天气信息")

    location = _extract_city(query)
    emit_rag_step("📍", f"识别城市: {location}")

    weather_result = ""
    # 尝试1: 直接使用提取的城市名
    try:
        weather_result = get_current_weather(location)
    except Exception as e:
        weather_result = f"查询失败: {str(e)}"

    # 尝试2: 失败时自动追加"市"重试
    if ("未查询到" in weather_result or "失败" in weather_result) and not location.endswith("市"):
        retry_location = location + "市"
        emit_rag_step("🔄", f"重试: {retry_location}", "追加'市'后缀")
        try:
            weather_result = get_current_weather(retry_location)
            if "未查询到" not in weather_result and "失败" not in weather_result:
                location = retry_location
        except Exception:
            pass

    success = not weather_result.startswith("错误") and "失败" not in weather_result and "未查询到" not in weather_result
    emit_rag_step("✅" if success else "❌", "Weather Agent 完成", f"查询城市: {location}")
    return {
        "final_answer": weather_result,
        "agent_output": {"agent": "weather_agent", "location": location, "success": success},
    }
