from __future__ import annotations

import json
from datetime import datetime
from typing import Any, Mapping

import pandas as pd
from langchain_core.messages import AIMessage

from config.features import (
    ROW_ID_COLUMN,
    TARGET_COLUMN,
)
from graph.chat_state import (
    chat_state_to_dict,
)
from scripts.run_chat_demo import (
    build_chat_batch,
)


def create_page_session(
    row: pd.Series,
    row_index: int,
    thread_id: str,
    max_loop_count: int = 8,
) -> dict[str, Any]:
    """为选中的历史批次创建新的页面会话。"""

    normalized_thread_id = str(
        thread_id
    ).strip()

    if not normalized_thread_id:
        raise ValueError(
            "thread_id不能为空"
        )

    if max_loop_count < 1:
        raise ValueError(
            "max_loop_count必须大于或等于1"
        )

    batch_data = build_chat_batch(
        row
    )

    if TARGET_COLUMN in batch_data:
        raise RuntimeError(
            "真实FeO被错误写入页面Agent输入"
        )

    return {
        "thread_id": normalized_thread_id,
        "row_index": int(row_index),
        "batch_id": str(
            row[ROW_ID_COLUMN]
        ),
        "batch_data": batch_data,
        "actual_feo": float(
            row[TARGET_COLUMN]
        ),
        "max_loop_count": int(
            max_loop_count
        ),
        "first_turn": True,
        "last_state": {},
        "turn_records": [],
    }


def get_latest_ai_text(
    state: Mapping[str, Any],
) -> str:
    """读取状态中最近一条AI文字消息。"""

    for message in reversed(
        list(state.get("messages", []))
    ):
        if not isinstance(
            message,
            AIMessage,
        ):
            continue

        if isinstance(
            message.content,
            str,
        ):
            return message.content.strip()

        return json.dumps(
            message.content,
            ensure_ascii=False,
            default=str,
        )

    return ""


def get_new_items(
    state: Mapping[str, Any],
    field_name: str,
    previous_count: int,
) -> list[Any]:
    """取得LangGraph累积列表中本轮新增的部分。"""

    values = state.get(
        field_name,
        [],
    )

    if not isinstance(values, list):
        return []

    start = max(
        0,
        min(
            int(previous_count),
            len(values),
        ),
    )

    return values[start:]


def _collect_evidence(
    mechanism_results: Any,
    output: list[dict[str, Any]],
) -> None:
    """从机理检索结果中收集文献来源。"""

    if not isinstance(
        mechanism_results,
        list,
    ):
        return

    for result in mechanism_results:
        if not isinstance(
            result,
            Mapping,
        ):
            continue

        rule_id = str(
            result.get(
                "rule_id",
                "",
            )
        ).strip().upper()

        evidences = result.get(
            "evidences",
            [],
        ) or []

        if not isinstance(
            evidences,
            list,
        ):
            continue

        for evidence in evidences:
            if not isinstance(
                evidence,
                Mapping,
            ):
                continue

            output.append(
                {
                    "rule_id": rule_id,
                    "source_id": (
                        evidence.get(
                            "source_id"
                        )
                    ),
                    "source_title": (
                        evidence.get(
                            "source_title"
                        )
                    ),
                    "page": evidence.get(
                        "page"
                    ),
                    "distance": evidence.get(
                        "distance"
                    ),
                    "content": evidence.get(
                        "content",
                        "",
                    ),
                }
            )


def extract_evidence_sources(
    tool_results: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    """
    提取问答图中的文献证据。

    支持：
    1. 直接调用retrieve_mechanism；
    2. analyze_batch内部固定图返回的机理结果。
    """

    if not isinstance(
        tool_results,
        Mapping,
    ):
        return []

    sources: list[
        dict[str, Any]
    ] = []

    for result in tool_results.values():
        if not isinstance(
            result,
            Mapping,
        ):
            continue

        tool_name = result.get(
            "tool_name"
        )

        if tool_name == "retrieve_mechanism":
            _collect_evidence(
                [result],
                sources,
            )

        elif tool_name == "analyze_batch":
            analysis_result = result.get(
                "analysis_result",
                {},
            )

            if isinstance(
                analysis_result,
                Mapping,
            ):
                _collect_evidence(
                    analysis_result.get(
                        "mechanism_results",
                        [],
                    ),
                    sources,
                )

    deduplicated: list[
        dict[str, Any]
    ] = []

    seen: set[
        tuple[Any, Any, Any, Any]
    ] = set()

    for source in sources:
        key = (
            source.get("rule_id"),
            source.get("source_id"),
            source.get("page"),
            source.get("content"),
        )

        if key in seen:
            continue

        seen.add(key)
        deduplicated.append(
            source
        )

    return deduplicated


def build_download_payload(
    page_session: Mapping[str, Any],
) -> dict[str, Any]:
    """构建供页面下载的完整会话JSON。"""

    last_state = page_session.get(
        "last_state",
        {},
    )

    return {
        "exported_at": (
            datetime.now().isoformat()
        ),
        "session_metadata": {
            "thread_id": (
                page_session.get(
                    "thread_id"
                )
            ),
            "row_index": (
                page_session.get(
                    "row_index"
                )
            ),
            "batch_id": (
                page_session.get(
                    "batch_id"
                )
            ),
            "max_loop_count": (
                page_session.get(
                    "max_loop_count"
                )
            ),
            "target_excluded_from_input": (
                TARGET_COLUMN
                not in page_session.get(
                    "batch_data",
                    {},
                )
            ),
        },
        "evaluation_only": {
            "actual_feo": (
                page_session.get(
                    "actual_feo"
                )
            ),
            "note": (
                "真实FeO仅供图外评价，"
                "未传入ChatState。"
            ),
        },
        "turn_records": list(
            page_session.get(
                "turn_records",
                [],
            )
        ),
        "evidence_sources": (
            extract_evidence_sources(
                last_state.get(
                    "tool_results",
                    {},
                )
                if isinstance(
                    last_state,
                    Mapping,
                )
                else {}
            )
        ),
        "chat_state": (
            chat_state_to_dict(
                last_state
            )
            if isinstance(
                last_state,
                Mapping,
            )
            and last_state
            else {}
        ),
    }


def payload_to_json_bytes(
    payload: Mapping[str, Any],
) -> bytes:
    """将下载内容编码为UTF-8 JSON。"""

    text = json.dumps(
        dict(payload),
        ensure_ascii=False,
        indent=2,
        default=str,
    )

    return text.encode(
        "utf-8"
    )