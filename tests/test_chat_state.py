import json

import pytest
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
)
from langgraph.graph import (
    END,
    START,
    StateGraph,
)
from pydantic import ValidationError

from graph.chat_state import (
    ChatState,
    chat_state_to_dict,
    create_follow_up_input,
    create_initial_chat_state,
    keep_existing_batch,
    merge_tool_results,
)


def create_demo_batch() -> dict:
    """创建测试使用的烧结批次。"""

    return {
        "batch_id": "chat_batch_001",
        "jiaofen": 0.0368,
        "shengshihui": 0.0624,
        "fankuang": 0.2475,
        "v_shaojie": 2.37,
        "thickness": 779.0,
    }


def test_initial_chat_state_creation():
    """测试新会话状态。"""

    state = create_initial_chat_state(
        user_message="请预测这一批次的FeO",
        batch_data=create_demo_batch(),
    )

    assert state["status"] == "ready"
    assert state["loop_count"] == 0
    assert state["max_loop_count"] == 8

    assert len(state["messages"]) == 1

    assert isinstance(
        state["messages"][0],
        HumanMessage,
    )

    assert state["messages"][0].content == (
        "请预测这一批次的FeO"
    )

    assert state["batch_data"]["batch_id"] == (
        "chat_batch_001"
    )

    assert "FeO_value" not in (
        state["batch_data"]
    )

    assert state["tool_results"] == {}
    assert state["errors"] == []


def fake_answer_node(
    state: ChatState,
) -> dict:
    """
    模拟后续问答节点。

    当前阶段还没有接入DeepSeek，
    因此使用固定AIMessage测试消息追加。
    """

    return {
        "messages": [
            AIMessage(
                content="预测工具已经执行。"
            )
        ],
        "batch_data": {},
        "tool_results": {
            "call_predict_001": {
                "tool_name": "predict_feo",
                "predicted_feo": 9.35,
            }
        },
        "tool_trace": [
            {
                "tool_call_id": (
                    "call_predict_001"
                ),
                "tool_name": "predict_feo",
            }
        ],
        "status": "completed",
    }


def test_message_reducer_and_batch_reducer():
    """
    测试消息追加以及批次保护。
    """

    builder = StateGraph(ChatState)

    builder.add_node(
        "fake_answer",
        fake_answer_node,
    )

    builder.add_edge(
        START,
        "fake_answer",
    )

    builder.add_edge(
        "fake_answer",
        END,
    )

    graph = builder.compile()

    initial_state = (
        create_initial_chat_state(
            user_message=(
                "请给出当前批次的预测结果"
            ),
            batch_data=create_demo_batch(),
        )
    )

    result = graph.invoke(
        initial_state
    )

    assert len(result["messages"]) == 2

    assert isinstance(
        result["messages"][0],
        HumanMessage,
    )

    assert isinstance(
        result["messages"][1],
        AIMessage,
    )

    assert result["batch_data"] == (
        initial_state["batch_data"]
    )

    assert result["tool_results"][
        "call_predict_001"
    ]["predicted_feo"] == 9.35

    assert result["status"] == "completed"


def test_follow_up_input():
    """测试后续提问。"""

    update = create_follow_up_input(
        "为什么这个预测可信度较高？"
    )

    assert len(update["messages"]) == 1

    assert isinstance(
        update["messages"][0],
        HumanMessage,
    )

    assert "batch_data" not in update
    assert "tool_results" not in update

    assert update["loop_count"] == 0
    assert update["status"] == "ready"


def test_existing_batch_cannot_be_replaced():
    """测试同一会话不能更换批次。"""

    old_batch = create_demo_batch()

    unchanged_batch = keep_existing_batch(
        old_batch,
        {},
    )

    assert unchanged_batch == old_batch

    with pytest.raises(
        ValueError,
        match="不能在同一个thread_id中更换批次",
    ):
        keep_existing_batch(
            old_batch,
            {
                "batch_id": "another_batch",
                "jiaofen": 0.0500,
            },
        )


def test_feo_target_is_rejected():
    """
    测试FeO_value不能进入在线输入。
    """

    invalid_batch = create_demo_batch()

    invalid_batch["FeO_value"] = 9.35

    with pytest.raises(
        ValidationError
    ):
        create_initial_chat_state(
            user_message=(
                "请预测这一批次的FeO"
            ),
            batch_data=invalid_batch,
        )


def test_tool_results_are_merged():
    """测试不同工具结果可以累积。"""

    old_results = {
        "call_predict_001": {
            "predicted_feo": 9.35,
        }
    }

    new_results = {
        "call_rule_001": {
            "triggered_rule_ids": [
                "M003"
            ],
        }
    }

    merged_results = (
        merge_tool_results(
            old_results,
            new_results,
        )
    )

    assert set(merged_results) == {
        "call_predict_001",
        "call_rule_001",
    }


def test_state_can_be_saved_as_json():
    """测试状态能否转换成JSON。"""

    state = create_initial_chat_state(
        user_message="请综合分析当前批次",
        batch_data=create_demo_batch(),
    )

    state["tool_results"] = {
        "call_predict_001": {
            "predicted_feo": 9.35,
            "neighbors": [],
        }
    }

    plain_state = chat_state_to_dict(
        state
    )

    json_text = json.dumps(
        plain_state,
        ensure_ascii=False,
    )

    assert "请综合分析当前批次" in (
        json_text
    )

    assert plain_state["messages"][0][
        "type"
    ] == "human"


def test_invalid_loop_limit_is_rejected():
    """测试非法循环上限。"""

    with pytest.raises(
        ValueError,
        match="max_loop_count",
    ):
        create_initial_chat_state(
            user_message="请查询烧结机理",
            max_loop_count=0,
        )