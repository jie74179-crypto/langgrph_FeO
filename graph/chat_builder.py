from __future__ import annotations

from functools import lru_cache
from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from graph.chat_nodes import (
    chat_agent_node,
    tool_executor_node,
)
from graph.chat_routes import (
    route_after_chat_agent,
    route_after_tool_executor,
)
from graph.chat_state import ChatState


def create_chat_config(
    thread_id: str,
) -> dict[str, dict[str, str]]:
    """创建LangGraph持久化所需的线程配置。"""

    normalized_thread_id = str(
        thread_id
    ).strip()

    if not normalized_thread_id:
        raise ValueError(
            "thread_id不能为空"
        )

    return {
        "configurable": {
            "thread_id": normalized_thread_id,
        }
    }


def build_chat_graph(
    checkpointer: Any | None = None,
):
    """构建支持工具循环和多轮记忆的问答图。"""

    builder = StateGraph(ChatState)

    builder.add_node(
        "chat_agent",
        chat_agent_node,
    )

    builder.add_node(
        "tool_executor",
        tool_executor_node,
    )

    builder.add_edge(
        START,
        "chat_agent",
    )

    builder.add_conditional_edges(
        "chat_agent",
        route_after_chat_agent,
        {
            "tool_executor": "tool_executor",
            "end": END,
        },
    )

    builder.add_conditional_edges(
        "tool_executor",
        route_after_tool_executor,
        {
            "chat_agent": "chat_agent",
            "end": END,
        },
    )

    saver = (
        checkpointer
        if checkpointer is not None
        else MemorySaver()
    )

    return builder.compile(
        checkpointer=saver
    )


@lru_cache(maxsize=1)
def get_chat_graph():
    """返回进程内共享的问答图和会话内存。"""

    return build_chat_graph()