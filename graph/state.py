from __future__ import annotations

from operator import add
from typing import Annotated, Any, Literal
from uuid import uuid4

from typing_extensions import TypedDict

from schemas.batch import AgentRequest


ExecutionStatus = Literal[
    "received",
    "predicting",
    "checking_rules",
    "retrieving_knowledge",
    "assessing_confidence",
    "generating_answer",
    "completed",
    "failed",
]


class AgentState(TypedDict, total=False):
    """
    FeO烧结机理Agent的共享状态。

    total=False表示每个LangGraph节点只需要返回
    本节点需要更新的字段。
    """

    # ========================================================
    # 请求信息
    # ========================================================

    request_id: str
    user_query: str
    batch_data: dict[str, Any]

    # ========================================================
    # 案例预测节点输出
    # ========================================================

    prediction_result: dict[str, Any]

    # ========================================================
    # 规则检查节点输出
    # ========================================================

    rule_results: list[dict[str, Any]]
    triggered_rule_ids: list[str]

    # ========================================================
    # 机理知识检索节点输出
    # ========================================================

    retrieval_queries: list[dict[str, str]]
    mechanism_results: list[dict[str, Any]]

    # ========================================================
    # 可信度评估节点输出
    # ========================================================

    confidence_result: dict[str, Any]

    # ========================================================
    # 最终回答节点输出
    # ========================================================

    final_answer: str

    # ========================================================
    # 执行状态
    # ========================================================

    status: ExecutionStatus

    # ========================================================
    # 累积型字段
    #
    # add是LangGraph reducer。
    # 节点返回的新列表会追加到已有列表中。
    # ========================================================

    warnings: Annotated[
        list[str],
        add,
    ]

    errors: Annotated[
        list[str],
        add,
    ]

    execution_trace: Annotated[
        list[str],
        add,
    ]


def create_initial_state(
    request: AgentRequest,
    request_id: str | None = None,
) -> AgentState:
    """
    将通过Pydantic校验的AgentRequest转换成
    LangGraph工作流的初始状态。
    """

    actual_request_id = (
        request_id or str(uuid4())
    )

    batch_data = (
        request.batch_data.model_dump(
            exclude_none=True,
        )
    )

    return AgentState(
        # 请求信息
        request_id=actual_request_id,
        user_query=request.user_query.strip(),
        batch_data=batch_data,

        # 案例预测初始结果
        prediction_result={},

        # 规则检查初始结果
        rule_results=[],
        triggered_rule_ids=[],

        # RAG检索初始结果
        retrieval_queries=[],
        mechanism_results=[],

        # 可信度评估初始结果
        confidence_result={},

        # 最终回答初始值
        final_answer="",

        # 执行控制
        status="received",

        # 累积型字段
        warnings=[],
        errors=[],
        execution_trace=[
            "request_received"
        ],
    )