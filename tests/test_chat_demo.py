from __future__ import annotations

import json

import pandas as pd
import pytest
from langchain_core.messages import (
    AIMessage,
)

from config.features import (
    MODEL_FEATURE_COLUMNS,
    ROW_ID_COLUMN,
    TARGET_COLUMN,
)
from scripts.run_chat_demo import (
    build_chat_batch,
    create_thread_id,
    get_latest_ai_text,
    get_new_list_items,
    invoke_chat_turn,
    save_chat_session,
)


class FakeGraph:
    def __init__(self):
        self.calls = []

    def invoke(self, graph_input, config):
        self.calls.append(
            {
                "graph_input": graph_input,
                "config": config,
            }
        )

        return {
            **graph_input,
            "messages": [
                *graph_input.get(
                    "messages",
                    [],
                ),
                AIMessage(
                    content="模拟回答"
                ),
            ],
            "status": "completed",
        }


def create_demo_row() -> pd.Series:
    values = {
        ROW_ID_COLUMN: (
            "20211209223322.717218"
        ),
        TARGET_COLUMN: 9.35,
    }

    for position, feature_name in enumerate(
        MODEL_FEATURE_COLUMNS,
        start=1,
    ):
        values[feature_name] = (
            float(position) / 100.0
        )

    return pd.Series(values)


def test_build_chat_batch_excludes_target():
    batch_data = build_chat_batch(
        create_demo_row()
    )

    assert TARGET_COLUMN not in batch_data

    assert batch_data["batch_id"] == (
        "20211209223322.717218"
    )

    assert len(
        [
            name
            for name in MODEL_FEATURE_COLUMNS
            if name.replace("#", "_")
            in batch_data
            or name in batch_data
        ]
    ) == len(MODEL_FEATURE_COLUMNS)

def test_first_turn_contains_batch_and_thread():
    graph = FakeGraph()

    batch_data = build_chat_batch(
        create_demo_row()
    )

    config = {
        "configurable": {
            "thread_id": "thread_demo"
        }
    }

    result = invoke_chat_turn(
        graph=graph,
        config=config,
        user_message="预测当前批次FeO",
        first_turn=True,
        batch_data=batch_data,
        max_loop_count=5,
    )

    graph_input = graph.calls[0][
        "graph_input"
    ]

    graph_config = graph.calls[0][
        "config"
    ]

    assert graph_input["batch_data"]
    assert graph_input["max_loop_count"] == 5

    assert graph_config["configurable"][
        "thread_id"
    ] == "thread_demo"

    assert result["status"] == "completed"

def test_follow_up_turn_does_not_resend_batch():
    graph = FakeGraph()

    invoke_chat_turn(
        graph=graph,
        config={
            "configurable": {
                "thread_id": "thread_demo"
            }
        },
        user_message="为什么可信度较高？",
        first_turn=False,
    )

    graph_input = graph.calls[0][
        "graph_input"
    ]

    assert "batch_data" not in graph_input
    assert graph_input["loop_count"] == 0
    assert graph_input["status"] == "ready"


def test_first_turn_rejects_missing_batch():
    with pytest.raises(
        ValueError,
        match="首轮问答缺少批次数据",
    ):
        invoke_chat_turn(
            graph=FakeGraph(),
            config={
                "configurable": {
                    "thread_id": "thread_demo"
                }
            },
            user_message="预测当前批次FeO",
            first_turn=True,
            batch_data=None,
        )


def test_latest_answer_and_new_trace_are_extracted():
    state = {
        "messages": [
            AIMessage(
                content="第一轮回答"
            ),
            AIMessage(
                content="第二轮回答"
            ),
        ],
        "tool_trace": [
            {
                "tool_name": "predict_feo"
            },
            {
                "tool_name": (
                    "check_sintering_rules"
                )
            },
        ],
    }

    assert get_latest_ai_text(state) == (
        "第二轮回答"
    )

    assert get_new_list_items(
        state=state,
        field_name="tool_trace",
        previous_count=1,
    ) == [
        {
            "tool_name": (
                "check_sintering_rules"
            )
        }
    ]


def test_save_chat_session_writes_json(
    tmp_path,
):
    output_path = save_chat_session(
        payload={
            "session_metadata": {
                "thread_id": "thread_demo"
            },
            "chat_state": {},
        },
        output_directory=tmp_path,
    )

    assert output_path.exists()

    assert output_path.name.startswith(
        "chat_session_"
    )

    with output_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        saved = json.load(file)

    assert saved["session_metadata"][
        "thread_id"
    ] == "thread_demo"


def test_create_thread_id_uses_given_value():
    assert create_thread_id(
        "  fixed_thread  "
    ) == "fixed_thread"

    assert create_thread_id("").startswith(
        "chat_"
    )