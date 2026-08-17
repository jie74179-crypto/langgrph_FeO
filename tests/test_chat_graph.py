from __future__ import annotations

import graph.chat_nodes as chat_nodes_module
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    ToolMessage,
)

from graph.chat_builder import (
    build_chat_graph,
    create_chat_config,
)
from graph.chat_routes import (
    route_after_chat_agent,
    route_after_tool_executor,
)
from graph.chat_state import (
    create_follow_up_input,
    create_initial_chat_state,
)


class SequenceChatModel:
    def __init__(self, responses):
        self.responses = list(responses)
        self.received_messages = []

    def invoke(self, messages):
        self.received_messages.append(
            list(messages)
        )

        if not self.responses:
            raise AssertionError(
                "Fake模型没有剩余响应"
            )

        return self.responses.pop(0)


class FakeTool:
    def __init__(self, function):
        self.func = function


def create_demo_batch():
    return {
        "batch_id": "chat_graph_batch_001",
        "jiaofen": 0.0368,
        "shengshihui": 0.0624,
        "fankuang": 0.2475,
    }


def create_tool_call(
    call_id: str = "call_predict_001",
):
    return {
        "name": "predict_feo",
        "args": {},
        "id": call_id,
        "type": "tool_call",
    }


def test_route_after_chat_agent_selects_tool_node():
    state = {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[
                    create_tool_call()
                ],
            )
        ],
        "status": "executing_tools",
    }

    assert route_after_chat_agent(state) == (
        "tool_executor"
    )


def test_route_after_chat_agent_can_end():
    state = {
        "messages": [
            AIMessage(
                content="预测结果已经生成。"
            )
        ],
        "status": "completed",
    }

    assert route_after_chat_agent(state) == "end"


def test_route_after_failed_tool_executor_can_end():
    assert route_after_tool_executor(
        {"status": "failed"}
    ) == "end"


def test_chat_graph_can_answer_without_tool(
    monkeypatch,
):
    fake_model = SequenceChatModel(
        [
            AIMessage(
                content="FeO是烧结矿中的氧化亚铁。"
            )
        ]
    )

    monkeypatch.setattr(
        chat_nodes_module,
        "get_chat_model",
        lambda: fake_model,
    )

    graph = build_chat_graph()

    result = graph.invoke(
        create_initial_chat_state(
            user_message="FeO是什么？"
        ),
        config=create_chat_config(
            "thread_direct_answer"
        ),
    )

    assert result["status"] == "completed"
    assert len(result["messages"]) == 2

    assert isinstance(
        result["messages"][0],
        HumanMessage,
    )

    assert result["messages"][-1].content == (
        "FeO是烧结矿中的氧化亚铁。"
    )


def test_chat_graph_completes_one_tool_cycle(
    monkeypatch,
):
    fake_model = SequenceChatModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    create_tool_call()
                ],
            ),
            AIMessage(
                content="当前批次预测FeO为9.35。"
            ),
        ]
    )

    def fake_predict_feo(state):
        return {
            "tool_name": "predict_feo",
            "predicted_feo": 9.35,
        }

    monkeypatch.setattr(
        chat_nodes_module,
        "get_chat_model",
        lambda: fake_model,
    )

    monkeypatch.setitem(
        chat_nodes_module.CHAT_TOOLS_BY_NAME,
        "predict_feo",
        FakeTool(fake_predict_feo),
    )

    graph = build_chat_graph()

    result = graph.invoke(
        create_initial_chat_state(
            user_message="预测当前批次的FeO",
            batch_data=create_demo_batch(),
        ),
        config=create_chat_config(
            "thread_tool_cycle"
        ),
    )

    assert result["status"] == "completed"
    assert result["loop_count"] == 1

    assert result["tool_results"][
        "call_predict_001"
    ]["predicted_feo"] == 9.35

    assert any(
        isinstance(message, ToolMessage)
        for message in result["messages"]
    )

    assert result["messages"][-1].content == (
        "当前批次预测FeO为9.35。"
    )


def test_same_thread_keeps_previous_messages_and_batch(
    monkeypatch,
):
    fake_model = SequenceChatModel(
        [
            AIMessage(
                content="第一轮回答。"
            ),
            AIMessage(
                content="第二轮回答。"
            ),
        ]
    )

    monkeypatch.setattr(
        chat_nodes_module,
        "get_chat_model",
        lambda: fake_model,
    )

    graph = build_chat_graph()

    config = create_chat_config(
        "thread_multi_turn"
    )

    first_result = graph.invoke(
        create_initial_chat_state(
            user_message="分析当前批次。",
            batch_data=create_demo_batch(),
        ),
        config=config,
    )

    second_result = graph.invoke(
        create_follow_up_input(
            "继续解释上一轮结果。"
        ),
        config=config,
    )

    assert len(first_result["messages"]) == 2
    assert len(second_result["messages"]) == 4

    assert second_result["batch_data"] == (
        first_result["batch_data"]
    )

    assert second_result["messages"][0].content == (
        "分析当前批次。"
    )

    assert second_result["messages"][2].content == (
        "继续解释上一轮结果。"
    )

    assert len(
        fake_model.received_messages[1]
    ) > len(
        fake_model.received_messages[0]
    )


def test_maximum_loop_count_stops_graph(
    monkeypatch,
):
    fake_model = SequenceChatModel(
        [
            AIMessage(
                content="",
                tool_calls=[
                    create_tool_call(
                        "call_loop_001"
                    )
                ],
            )
        ]
    )

    def fake_predict_feo(state):
        return {
            "tool_name": "predict_feo",
            "predicted_feo": 9.35,
        }

    monkeypatch.setattr(
        chat_nodes_module,
        "get_chat_model",
        lambda: fake_model,
    )

    monkeypatch.setitem(
        chat_nodes_module.CHAT_TOOLS_BY_NAME,
        "predict_feo",
        FakeTool(fake_predict_feo),
    )

    graph = build_chat_graph()

    result = graph.invoke(
        create_initial_chat_state(
            user_message="持续调用工具测试。",
            batch_data=create_demo_batch(),
            max_loop_count=1,
        ),
        config=create_chat_config(
            "thread_loop_limit"
        ),
    )

    assert result["status"] == "failed"
    assert result["loop_count"] == 1

    assert "达到上限" in (
        result["messages"][-1].content
    )

    assert result["errors"]


def test_empty_thread_id_is_rejected():
    try:
        create_chat_config("   ")

    except ValueError as exc:
        assert "thread_id不能为空" in str(exc)

    else:
        raise AssertionError(
            "空thread_id应当被拒绝"
        )