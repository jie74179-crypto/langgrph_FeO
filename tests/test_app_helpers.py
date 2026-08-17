from __future__ import annotations

import json

import pandas as pd
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
)

from app_helpers import (
    build_download_payload,
    create_page_session,
    extract_evidence_sources,
    get_latest_ai_text,
    get_new_items,
    payload_to_json_bytes,
)
from config.features import (
    MODEL_FEATURE_COLUMNS,
    ROW_ID_COLUMN,
    TARGET_COLUMN,
)


def create_demo_row() -> pd.Series:
    values = {
        ROW_ID_COLUMN: (
            "20211209223322.717218"
        ),
        TARGET_COLUMN: 9.35,
    }

    for index, feature_name in enumerate(
        MODEL_FEATURE_COLUMNS,
        start=1,
    ):
        values[feature_name] = (
            float(index) / 100.0
        )

    return pd.Series(values)


def test_create_page_session_excludes_target():
    session = create_page_session(
        row=create_demo_row(),
        row_index=2378,
        thread_id="web_test_001",
        max_loop_count=6,
    )

    assert session["thread_id"] == (
        "web_test_001"
    )

    assert session["row_index"] == 2378
    assert session["actual_feo"] == 9.35
    assert session["max_loop_count"] == 6
    assert session["first_turn"] is True

    assert TARGET_COLUMN not in (
        session["batch_data"]
    )


def test_latest_ai_text_and_new_items():
    state = {
        "messages": [
            HumanMessage(
                content="问题"
            ),
            AIMessage(
                content="回答"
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

    assert get_latest_ai_text(
        state
    ) == "回答"

    assert get_new_items(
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


def test_extracts_direct_retrieval_evidence():
    tool_results = {
        "call_001": {
            "tool_name": (
                "retrieve_mechanism"
            ),
            "rule_id": "M003",
            "evidences": [
                {
                    "source_id": (
                        "ZHA2012_CO_FEO"
                    ),
                    "source_title": (
                        "Test Paper"
                    ),
                    "page": 4,
                    "distance": 1.02,
                    "content": (
                        "Evidence text"
                    ),
                }
            ],
        }
    }

    sources = (
        extract_evidence_sources(
            tool_results
        )
    )

    assert len(sources) == 1

    assert sources[0][
        "rule_id"
    ] == "M003"

    assert sources[0][
        "source_id"
    ] == "ZHA2012_CO_FEO"


def test_extracts_analyze_batch_evidence():
    tool_results = {
        "call_002": {
            "tool_name": (
                "analyze_batch"
            ),
            "analysis_result": {
                "mechanism_results": [
                    {
                        "rule_id": "M005",
                        "evidences": [
                            {
                                "source_id": (
                                    "WU2013_RETURN"
                                ),
                                "source_title": (
                                    "Return Fines Study"
                                ),
                                "page": 2,
                                "distance": 0.95,
                                "content": (
                                    "Return fines evidence"
                                ),
                            }
                        ],
                    }
                ]
            },
        }
    }

    sources = (
        extract_evidence_sources(
            tool_results
        )
    )

    assert len(sources) == 1

    assert sources[0][
        "rule_id"
    ] == "M005"

    assert sources[0][
        "source_id"
    ] == "WU2013_RETURN"


def test_download_payload_is_json_serializable():
    session = create_page_session(
        row=create_demo_row(),
        row_index=2378,
        thread_id="web_test_002",
    )

    session["turn_records"] = [
        {
            "turn_number": 1,
            "user_message": (
                "预测FeO"
            ),
            "assistant_message": (
                "预测值为9.35"
            ),
            "status": "completed",
            "new_tool_trace": [],
            "new_warnings": [],
            "new_errors": [],
        }
    ]

    session["last_state"] = {
        "messages": [
            HumanMessage(
                content="预测FeO"
            ),
            AIMessage(
                content="预测值为9.35"
            ),
        ],
        "batch_data": (
            session["batch_data"]
        ),
        "tool_results": {},
        "tool_trace": [],
        "warnings": [],
        "errors": [],
        "loop_count": 1,
        "max_loop_count": 8,
        "status": "completed",
    }

    payload = build_download_payload(
        session
    )

    encoded = payload_to_json_bytes(
        payload
    )

    decoded = json.loads(
        encoded.decode("utf-8")
    )

    assert decoded[
        "session_metadata"
    ]["thread_id"] == "web_test_002"

    assert decoded[
        "session_metadata"
    ][
        "target_excluded_from_input"
    ] is True

    assert decoded[
        "evaluation_only"
    ]["actual_feo"] == 9.35

    assert len(
        decoded["turn_records"]
    ) == 1