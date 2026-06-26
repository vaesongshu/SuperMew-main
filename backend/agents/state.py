"""Multi-Agent 共享状态定义。"""
from typing import Annotated, Literal, Optional, List, TypedDict
import operator


class MultiAgentState(TypedDict):
    messages: Annotated[list, operator.add]
    user_query: str
    next_agent: Optional[str]
    agent_output: dict
    final_answer: Optional[str]
    conflict_detected: bool
    conflict_context: Optional[str]
