from __future__ import annotations

from copy import deepcopy
from operator import add
from typing import Annotated, Any, Literal

from langchain_core.messages import (
    AnyMessage,
    HumanMessage,
    messages_to_dict,
)
from langgraph.graph.message import add_messages
from pydantic import BaseModel
from typing_extensions import TypedDict

from schemas.batch import SinterBatchInput


# ============================================================
# 问答图运行状态
# ============================================================

ChatStatus = Literal[
    "ready",
    "deciding",
    "executing_tools",
    "responding",
    "completed",
    "failed",
]


# ============================================================
# 自定义状态合并函数
# ============================================================

def keep_existing_batch(
    old_batch: dict[str, Any] | None,
    new_batch: dict[str, Any] | None,
) -> dict[str, Any]:
    """
    保留当前会话已经绑定的烧结批次。

    处理规则：
    1. 当前还没有批次时，允许写入新批次；
    2. 后续没有再次传入批次时，保留原批次；
    3. 后续传入相同批次时，保留原批次；
    4. 后续传入不同批次时，拒绝覆盖。
    """

    old_data = dict(old_batch or {})
    new_data = dict(new_batch or {})

    if not old_data:
        return deepcopy(new_data)

    if not new_data:
        return deepcopy(old_data)

    if old_data == new_data:
        return deepcopy(old_data)

    raise ValueError(
        "当前对话已经绑定了一个烧结批次，"
        "不能在同一个thread_id中更换批次。"
        "分析新批次时应创建新的thread_id。"
    )


def merge_tool_results(
    old_results: dict[str, Any] | None,
    new_results: dict[str, Any] | None,
) -> dict[str, Any]:
    """
    合并不同工具产生的结构化结果。

    后续每次工具调用使用tool_call_id作为键，
    从而避免预测结果、规则结果和文献结果互相覆盖。
    """

    merged_results = deepcopy(
        old_results or {}
    )

    merged_results.update(
        deepcopy(new_results or {})
    )

    return merged_results


# ============================================================
# 问答图状态
# ============================================================

class ChatState(TypedDict, total=False):
    """
    FeO烧结机理问答Agent的共享状态。

    total=False表示：
    每个LangGraph节点只需要返回自己修改的字段，
    不需要每次返回完整状态。
    """

    # 多轮对话消息
    messages: Annotated[
        list[AnyMessage],
        add_messages,
    ]

    # 当前会话绑定的烧结批次
    batch_data: Annotated[
        dict[str, Any],
        keep_existing_batch,
    ]

    # 已经执行过的工具结果
    tool_results: Annotated[
        dict[str, Any],
        merge_tool_results,
    ]

    # 工具调用轨迹
    tool_trace: Annotated[
        list[dict[str, Any]],
        add,
    ]

    # 累积警告
    warnings: Annotated[
        list[str],
        add,
    ]

    # 累积错误
    errors: Annotated[
        list[str],
        add,
    ]

    # 当前一轮中，模型与工具往返的次数
    loop_count: int

    # 最大允许往返次数
    max_loop_count: int

    # 当前问答图状态
    status: ChatStatus


# ============================================================
# 输入处理函数
# ============================================================

def normalize_user_message(
    user_message: str,
) -> str:
    """检查并清理用户问题。"""

    cleaned_message = str(
        user_message
    ).strip()

    if len(cleaned_message) < 2:
        raise ValueError(
            "用户问题至少需要两个字符"
        )

    return cleaned_message


def normalize_batch_data(
    batch_data: (
        SinterBatchInput
        | dict[str, Any]
        | None
    ),
) -> dict[str, Any]:
    """
    使用现有SinterBatchInput校验批次数据。

    这样可以继续使用已有的数据字段定义，
    并阻止FeO_value进入在线输入。
    """

    if batch_data is None:
        return {}

    if isinstance(
        batch_data,
        SinterBatchInput,
    ):
        validated_batch = batch_data

    else:
        validated_batch = (
            SinterBatchInput.model_validate(
                batch_data
            )
        )

    return validated_batch.model_dump(
        exclude_none=True,
    )


# ============================================================
# 状态创建函数
# ============================================================

def create_initial_chat_state(
    user_message: str,
    batch_data: (
        SinterBatchInput
        | dict[str, Any]
        | None
    ) = None,
    max_loop_count: int = 8,
) -> ChatState:
    """
    创建一个新问答会话的初始状态。
    """

    if max_loop_count < 1:
        raise ValueError(
            "max_loop_count必须大于或等于1"
        )

    cleaned_message = (
        normalize_user_message(
            user_message
        )
    )

    validated_batch = (
        normalize_batch_data(
            batch_data
        )
    )

    return ChatState(
        messages=[
            HumanMessage(
                content=cleaned_message
            )
        ],
        batch_data=validated_batch,
        tool_results={},
        tool_trace=[],
        warnings=[],
        errors=[],
        loop_count=0,
        max_loop_count=max_loop_count,
        status="ready",
    )


def create_follow_up_input(
    user_message: str,
) -> ChatState:
    """
    创建后续一轮提问的状态更新。

    后续提问只增加新消息。
    已有批次和工具结果由LangGraph的checkpointer保存。
    """

    cleaned_message = (
        normalize_user_message(
            user_message
        )
    )

    return ChatState(
        messages=[
            HumanMessage(
                content=cleaned_message
            )
        ],
        loop_count=0,
        status="ready",
    )


# ============================================================
# JSON序列化
# ============================================================

def to_jsonable(
    value: Any,
) -> Any:
    """
    将常见Python对象转换成JSON可以保存的对象。
    """

    if isinstance(value, BaseModel):
        return value.model_dump(
            mode="json"
        )

    if isinstance(value, dict):
        return {
            str(key): to_jsonable(item)
            for key, item in value.items()
        }

    if isinstance(
        value,
        (list, tuple, set),
    ):
        return [
            to_jsonable(item)
            for item in value
        ]

    return value


def chat_state_to_dict(
    state: ChatState,
) -> dict[str, Any]:
    """
    将完整问答状态转换成普通字典。

    LangChain消息对象不能直接使用json.dump保存，
    因此需要先转换成消息字典。
    """

    result = {
        key: to_jsonable(value)
        for key, value in state.items()
        if key != "messages"
    }

    result["messages"] = messages_to_dict(
        state.get("messages", [])
    )

    return result