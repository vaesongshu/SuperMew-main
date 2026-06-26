"""聊天服务 — Multi-Agent 版（流式 + 非流式）。"""
import asyncio
import json

from langchain_core.messages import AIMessage, HumanMessage

from backend.agents.multi_agent_graph import multi_agent_graph
from backend.chat.runtime import fast_model
from backend.chat.streaming import set_rag_step_queue
from backend.chat.storage import ConversationStorage

storage = ConversationStorage()
CONTEXT_WINDOW_MESSAGES = 6


# ---------------------------------------------------------------------------
# 非流式聊天
# ---------------------------------------------------------------------------

def chat_with_agent(
    user_text: str,
    user_id: str = "default_user",
    session_id: str = "default_session",
):
    """非流式多 Agent 对话。"""
    messages, metadata = storage.load_with_meta(user_id, session_id)
    persistent_note = metadata.get("persistent_note", "")
    is_first_message = len(messages) == 0

    # 添加用户消息
    messages.append(HumanMessage(content=user_text))
    storage.save(user_id, session_id, messages)

    # 运行 Multi-Agent Graph
    result = multi_agent_graph.invoke({
        "messages": [],
        "user_query": user_text,
        "next_agent": None,
        "agent_output": {},
        "final_answer": None,
        "conflict_detected": False,
        "conflict_context": None,
    })

    response_content = result.get("final_answer", "") or "抱歉，处理请求时出现问题。"
    agent_output = result.get("agent_output", {})

    messages.append(AIMessage(content=response_content))
    save_meta = dict(metadata)
    if is_first_message:
        save_meta["title"] = _generate_session_title_sync(user_text)
    save_meta["persistent_note"] = _update_persistent_note_sync(
        persistent_note, user_text, response_content
    )
    storage.save(user_id, session_id, messages, metadata=save_meta)

    return {
        "response": response_content,
        "agent_output": agent_output,
    }


# ---------------------------------------------------------------------------
# 流式聊天
# ---------------------------------------------------------------------------

async def chat_with_agent_stream(
    user_text: str,
    user_id: str = "default_user",
    session_id: str = "default_session",
):
    """流式 Multi-Agent 对话：SSE 逐 token 推送 + Agent 调度步骤实时展示。"""
    messages, metadata = storage.load_with_meta(user_id, session_id)
    persistent_note = metadata.get("persistent_note", "")
    is_first_message = len(messages) == 0

    # 每条消息用独立 model 实例确保流式输出正常
    from backend.chat.runtime import model as _chat_model

    # 创建统一事件队列
    output_queue = asyncio.Queue()

    # 注入 RAG 步骤代理（跨线程安全）
    class _RagStepProxy:
        def put_nowait(self, step):
            output_queue.put_nowait({"type": "rag_step", "step": step})

    set_rag_step_queue(_RagStepProxy())

    # 添加用户消息
    messages.append(HumanMessage(content=user_text))
    storage.save(user_id, session_id, messages)

    # 异步生成标题
    title_task = None
    if is_first_message:
        title_task = asyncio.create_task(_generate_session_title(user_text))
        # 不等待，通过回调通知前端

    full_response = ""
    final_agent_output = {}

    async def _run_multi_agent():
        """在后台运行 Multi-Agent Graph，捕获最终结果。"""
        nonlocal full_response, final_agent_output

        # Step 1: 运行 Multi-Agent 获取最终答案
        result = multi_agent_graph.invoke({
            "messages": [],
            "user_query": user_text,
            "next_agent": None,
            "agent_output": {},
            "final_answer": None,
            "conflict_detected": False,
            "conflict_context": None,
        })
        final_answer = result.get("final_answer", "") or "抱歉，处理请求时出现问题。"
        final_agent_output = result.get("agent_output", {})

        # Step 2: 发射 agent_summary 事件
        agent_name = final_agent_output.get("agent", "unknown")
        agent_map = {
            "rag_agent": "RAG 知识库检索",
            "weather_agent": "天气查询",
            "general_agent": "通用对话",
            "verification_agent": "事实核查",
        }
        await output_queue.put({
            "type": "agent_summary",
            "agent": agent_name,
            "label": agent_map.get(agent_name, agent_name),
            "output": final_agent_output,
        })

        # Step 3: 模拟打字机效果逐 token 推送（如果用真实 LLM streaming，可替换此段）
        for i in range(0, len(final_answer), 3):
            chunk = final_answer[i:i+3]
            full_response += chunk
            await output_queue.put({"type": "content", "content": chunk})
            await asyncio.sleep(0.015)

        await output_queue.put(None)  # 流结束信号

    agent_task = asyncio.create_task(_run_multi_agent())

    try:
        while True:
            event = await output_queue.get()
            if event is None:
                break
            yield f"data: {json.dumps(event)}\n\n"
    except GeneratorExit:
        agent_task.cancel()
        try:
            await agent_task
        except asyncio.CancelledError:
            pass
        raise
    finally:
        set_rag_step_queue(None)
        if not agent_task.done():
            agent_task.cancel()

    # 流结束后发送完成标记
    yield "data: [DONE]\n\n"

    # 持久化
    save_meta = dict(metadata)
    if is_first_message:
        try:
            if title_task is not None:
                save_meta["title"] = await title_task
        except Exception:
            pass
    try:
        save_meta["persistent_note"] = await _update_persistent_note(
            persistent_note, user_text, full_response
        )
    except Exception as e:
        print(f"Update persistent note error: {e}")

    messages.append(AIMessage(content=full_response))
    storage.save(user_id, session_id, messages, metadata=save_meta)


# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------

def _generate_session_title_sync(user_text: str) -> str:
    try:
        prompt = (
            "请根据用户的首次提问，生成一个简短的对话标题（控制在 10 个字以内，不要标点）。\n"
            f"用户提问：{user_text}"
        )
        res = fast_model.invoke([HumanMessage(content=prompt)])
        title = (res.content or "").strip().strip('"').strip("。")
        return title or "新会话"
    except Exception as e:
        print(f"Title generation error: {e}")
        return "新会话"


async def _generate_session_title(user_text: str) -> str:
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, lambda: _generate_session_title_sync(user_text))


def _update_persistent_note_sync(current_note: str, user_text: str, ai_response: str) -> str:
    try:
        prompt = (
            "你是一个 Context Manager Agent，负责维护多轮对话中的持久化笔记。\n"
            "将新信息与现有笔记智能合并，过滤噪音，控制在 500 字以内，用简明条目输出。\n"
            f"▼ 现有笔记：\n{current_note if current_note else '无'}\n\n"
            f"▼ 最新一轮对话：\n用户：{user_text}\nAI：{ai_response}\n\n"
            "请直接输出更新后的笔记（纯文本）："
        )
        res = fast_model.invoke([HumanMessage(content=prompt)])
        return (res.content or "").strip()
    except Exception as e:
        print(f"Context Manager Error: {e}")
        return current_note


async def _update_persistent_note(current_note: str, user_text: str, ai_response: str) -> str:
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(
        None, lambda: _update_persistent_note_sync(current_note, user_text, ai_response)
    )
