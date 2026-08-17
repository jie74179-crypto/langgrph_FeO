from __future__ import annotations

import json

import graph.chat_nodes as chat_nodes_module
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from graph.chat_nodes import (
    chat_agent_node,
    tool_executor_node,
)
from graph.chat_state import (
    create_initial_chat_state,
)


class FakeChatModel:
    def __init__(self, response):
        self.response = response
        self.received_messages = None

    def invoke(self, messages):
        self.received_messages = messages
        return self.response


class FakeTool:
    def __init__(self, function):
        self.func = function


def create_demo_state():
    return create_initial_chat_state(
        user_message="请预测当前批次的FeO",
        batch_data={
            "batch_id": "chat_node_batch_001",
            "jiaofen": 0.0368,
            "shengshihui": 0.0624,
            "fankuang": 0.2475,
        },
        max_loop_count=4,
    )


def test_chat_agent_can_answer_directly(
    monkeypatch,
):
    fake_model = FakeChatModel(
        AIMessage(
            content="这是一个直接回答。"
        )
    )

    monkeypatch.setattr(
        chat_nodes_module,
        "get_chat_model",
        lambda: fake_model,
    )

    result = chat_agent_node(
        create_demo_state()
    )

    assert result["status"] == "completed"
    assert len(result["messages"]) == 1
    assert result["messages"][0].content == (
        "这是一个直接回答。"
    )

    assert isinstance(
        fake_model.received_messages[0],
        SystemMessage,
    )

    assert isinstance(
        fake_model.received_messages[-1],
        HumanMessage,
    )


def test_chat_agent_can_request_tool(
    monkeypatch,
):
    tool_call = {
        "name": "predict_feo",
        "args": {},
        "id": "call_predict_001",
        "type": "tool_call",
    }

    fake_model = FakeChatModel(
        AIMessage(
            content="",
            tool_calls=[tool_call],
        )
    )

    monkeypatch.setattr(
        chat_nodes_module,
        "get_chat_model",
        lambda: fake_model,
    )

    result = chat_agent_node(
        create_demo_state()
    )

    assert result["status"] == (
        "executing_tools"
    )

    assert result["messages"][0].tool_calls[0][
        "name"
    ] == "predict_feo"


def test_chat_agent_stops_at_loop_limit(
    monkeypatch,
):
    def forbidden_model():
        raise AssertionError(
            "达到循环上限后不应调用模型"
        )

    monkeypatch.setattr(
        chat_nodes_module,
        "get_chat_model",
        forbidden_model,
    )

    state = create_demo_state()
    state["loop_count"] = 4

    result = chat_agent_node(state)

    assert result["status"] == "failed"
    assert "达到上限" in (
        result["messages"][0].content
    )
    assert result["errors"]


def test_tool_executor_runs_one_tool(
    monkeypatch,
):
    def fake_predict_feo(state):
        assert state["batch_data"][
            "batch_id"
        ] == "chat_node_batch_001"

        return {
            "tool_name": "predict_feo",
            "predicted_feo": 9.35,
        }

    monkeypatch.setitem(
        chat_nodes_module.CHAT_TOOLS_BY_NAME,
        "predict_feo",
        FakeTool(fake_predict_feo),
    )

    state = create_demo_state()
    state["messages"].append(
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "predict_feo",
                    "args": {},
                    "id": "call_predict_001",
                    "type": "tool_call",
                }
            ],
        )
    )

    result = tool_executor_node(state)

    assert result["status"] == "deciding"
    assert result["loop_count"] == 1

    assert result["tool_results"][
        "call_predict_001"
    ]["predicted_feo"] == 9.35

    assert isinstance(
        result["messages"][0],
        ToolMessage,
    )

    message_content = json.loads(
        result["messages"][0].content
    )

    assert message_content[
        "predicted_feo"
    ] == 9.35


def test_tool_executor_preserves_call_order(
    monkeypatch,
):
    def fake_predict_feo(state):
        return {
            "tool_name": "predict_feo",
            "predicted_feo": 9.35,
        }

    def fake_assess_confidence(state):
        saved_results = state[
            "tool_results"
        ]

        assert saved_results[
            "call_predict_001"
        ]["predicted_feo"] == 9.35

        return {
            "tool_name": "assess_confidence",
            "heuristic_score": 0.91,
        }

    monkeypatch.setitem(
        chat_nodes_module.CHAT_TOOLS_BY_NAME,
        "predict_feo",
        FakeTool(fake_predict_feo),
    )

    monkeypatch.setitem(
        chat_nodes_module.CHAT_TOOLS_BY_NAME,
        "assess_confidence",
        FakeTool(fake_assess_confidence),
    )

    state = create_demo_state()
    state["messages"].append(
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "predict_feo",
                    "args": {},
                    "id": "call_predict_001",
                    "type": "tool_call",
                },
                {
                    "name": "assess_confidence",
                    "args": {},
                    "id": "call_confidence_001",
                    "type": "tool_call",
                },
            ],
        )
    )

    result = tool_executor_node(state)

    assert list(result["tool_results"]) == [
        "call_predict_001",
        "call_confidence_001",
    ]

    assert len(result["messages"]) == 2

    assert all(
        isinstance(message, ToolMessage)
        for message in result["messages"]
    )


def test_unknown_tool_returns_error_message():
    state = create_demo_state()

    state["messages"].append(
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "unknown_tool",
                    "args": {},
                    "id": "call_unknown_001",
                    "type": "tool_call",
                }
            ],
        )
    )

    result = tool_executor_node(state)

    error_result = result["tool_results"][
        "call_unknown_001"
    ]

    assert error_result["status"] == "error"
    assert "未知工具" in error_result["error"]
    assert result["errors"]


def test_model_failure_is_recorded(
    monkeypatch,
):
    class FailingModel:
        def invoke(self, messages):
            raise RuntimeError(
                "模拟DeepSeek接口失败"
            )

    monkeypatch.setattr(
        chat_nodes_module,
        "get_chat_model",
        lambda: FailingModel(),
    )

    result = chat_agent_node(
        create_demo_state()
    )

    assert result["status"] == "failed"
    assert result["errors"]

    assert "RuntimeError" in (
        result["errors"][0]
    )