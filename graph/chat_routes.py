from __future__ import annotations

from typing import Literal

from langchain_core.messages import AIMessage

from graph.chat_state import ChatState


def route_after_chat_agent(
    state: ChatState,
) -> Literal["tool_executor", "end"]:
    """根据模型是否生成工具调用决定下一步。"""

    if state.get("status") in {
        "completed",
        "failed",
    }:
        return "end"

    messages = list(
        state.get("messages", [])
    )

    if not messages:
        return "end"

    last_message = messages[-1]

    if not isinstance(last_message, AIMessage):
        return "end"

    tool_calls = getattr(
        last_message,
        "tool_calls",
        [],
    ) or []

    return (
        "tool_executor"
        if tool_calls
        else "end"
    )


def route_after_tool_executor(
    state: ChatState,
) -> Literal["chat_agent", "end"]:
    """工具执行完成后返回模型；节点失败时结束。"""

    if state.get("status") == "failed":
        return "end"

    return "chat_agent"