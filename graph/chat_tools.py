from __future__ import annotations

from functools import lru_cache
from typing import Annotated, Any

from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState
from pydantic import BaseModel

from graph.builder import run_feo_graph
from schemas.batch import (
    AgentRequest,
    SinterBatchInput,
)
from services.case_predictor import (
    CasePredictor,
)
from services.confidence_calculator import (
    ConfidenceCalculator,
)
from services.mechanism_retriever import (
    MechanismRetriever,
)
from services.rule_engine import RuleEngine


# 这些状态代表规则已经触发
TRIGGERED_STATUSES = {
    "warning",
    "critical",
    "abnormal",
    "risk",
    "triggered",
    "alert",
}


# 当前规则库允许使用的规则编号
VALID_RULE_IDS = {
    "M001",
    "M002",
    "M003",
    "M004",
    "M005",
}


# ============================================================
# 通用辅助函数
# ============================================================

def _to_plain_data(
    value: Any,
) -> Any:
    """
    将Pydantic对象递归转换成普通Python对象。

    工具返回值需要能够保存到ChatState，
    并能够进一步转换成JSON。
    """

    if isinstance(value, BaseModel):
        return value.model_dump()

    if isinstance(value, dict):
        return {
            str(key): _to_plain_data(item)
            for key, item in value.items()
        }

    if isinstance(
        value,
        (list, tuple),
    ):
        return [
            _to_plain_data(item)
            for item in value
        ]

    return value


def _batch_from_state(
    state: dict[str, Any],
) -> SinterBatchInput:
    """
    从ChatState中读取并校验当前批次。

    DeepSeek不需要生成batch_data。
    LangGraph会把当前状态自动注入工具。
    """

    batch_data = state.get(
        "batch_data",
        {},
    )

    if not batch_data:
        raise ValueError(
            "当前会话没有烧结批次数据，"
            "无法执行该工具。"
        )

    return SinterBatchInput.model_validate(
        batch_data
    )


def _latest_tool_result(
    state: dict[str, Any],
    tool_name: str,
) -> dict[str, Any] | None:
    """
    查找指定工具最近一次保存的结果。

    主要供可信度工具读取已有预测和规则结果。
    """

    tool_results = state.get(
        "tool_results",
        {},
    )

    if not isinstance(
        tool_results,
        dict,
    ):
        return None

    for result in reversed(
        list(tool_results.values())
    ):
        if not isinstance(result, dict):
            continue

        if (
            result.get("tool_name")
            == tool_name
        ):
            return result

    return None


def _all_tool_results(
    state: dict[str, Any],
    tool_name: str,
) -> list[dict[str, Any]]:
    """
    返回指定工具已经保存的全部结果。

    同一问题可能针对不同规则多次检索文献，
    因此机理检索结果需要全部保留。
    """

    tool_results = state.get(
        "tool_results",
        {},
    )

    if not isinstance(
        tool_results,
        dict,
    ):
        return []

    return [
        result
        for result
        in tool_results.values()
        if isinstance(result, dict)
        and result.get("tool_name")
        == tool_name
    ]


# ============================================================
# Service加载函数
# ============================================================

@lru_cache(maxsize=1)
def get_chat_case_predictor(
) -> CasePredictor:
    """
    每个Python进程只加载一次KNN模型。
    """

    return CasePredictor()


@lru_cache(maxsize=1)
def get_chat_rule_engine(
) -> RuleEngine:
    """
    每个Python进程只加载一次规则引擎。
    """

    return RuleEngine()


@lru_cache(maxsize=1)
def get_chat_mechanism_retriever(
) -> MechanismRetriever:
    """
    每个Python进程只加载一次向量库。
    """

    return MechanismRetriever()


@lru_cache(maxsize=1)
def get_chat_confidence_calculator(
) -> ConfidenceCalculator:
    """
    每个Python进程只创建一次可信度计算器。
    """

    return ConfidenceCalculator()


# ============================================================
# 工具1：FeO预测与历史案例检索
# ============================================================

@tool
def predict_feo(
    state: Annotated[
        dict,
        InjectedState,
    ],
) -> dict[str, Any]:
    """
    预测当前烧结批次的FeO，并返回加权KNN相似案例。

    当用户询问FeO预测值、相似历史案例、案例距离
    或当前批次是否属于分布外样本时，应调用本工具。
    批次数据由系统自动提供。
    """

    batch = _batch_from_state(
        state
    )

    predictor = (
        get_chat_case_predictor()
    )

    prediction = predictor.predict(
        batch
    )

    return {
        "tool_name": "predict_feo",
        **_to_plain_data(
            prediction
        ),
    }


# ============================================================
# 工具2：机理规则检查
# ============================================================

@tool
def check_sintering_rules(
    state: Annotated[
        dict,
        InjectedState,
    ],
) -> dict[str, Any]:
    """
    检查当前烧结批次是否触发M001至M005机理规则。

    当用户询问过程参数是否异常、触发了哪些规则、
    某条规则为何触发或当前工况是否符合机理约束时，
    应调用本工具。
    """

    batch = _batch_from_state(
        state
    )

    engine = (
        get_chat_rule_engine()
    )

    raw_results = engine.evaluate(
        batch
    )

    rule_results = _to_plain_data(
        raw_results
    )

    triggered_rule_ids: list[str] = []

    for result in rule_results:
        status = str(
            result.get(
                "status",
                "",
            )
        ).strip().lower()

        rule_id = str(
            result.get(
                "rule_id",
                "",
            )
        ).strip().upper()

        if (
            status
            in TRIGGERED_STATUSES
            and rule_id
        ):
            triggered_rule_ids.append(
                rule_id
            )

    # 去重并保持原顺序
    triggered_rule_ids = list(
        dict.fromkeys(
            triggered_rule_ids
        )
    )

    return {
        "tool_name": (
            "check_sintering_rules"
        ),
        "rule_results": rule_results,
        "triggered_rule_ids": (
            triggered_rule_ids
        ),
    }


# ============================================================
# 工具3：机理文献检索
# ============================================================

@tool
def retrieve_mechanism(
    query: str,
    rule_id: str | None = None,
    k: int = 4,
) -> dict[str, Any]:
    """
    检索与烧结现象或机理规则相关的文献证据。

    query应明确描述需要解释的烧结现象。
    rule_id可以填写M001至M005，用于限定文献范围；
    不指定rule_id时执行一般机理检索。
    """

    normalized_rule_id = None

    if rule_id is not None:
        normalized_rule_id = (
            rule_id.strip().upper()
        )

        if not normalized_rule_id:
            normalized_rule_id = None

        elif (
            normalized_rule_id
            not in VALID_RULE_IDS
        ):
            raise ValueError(
                "rule_id必须是"
                "M001至M005之一"
            )

    retriever = (
        get_chat_mechanism_retriever()
    )

    result = retriever.retrieve(
        query=query,
        rule_id=normalized_rule_id,
        k=k,
    )

    return {
        "tool_name": (
            "retrieve_mechanism"
        ),
        **_to_plain_data(result),
    }


# ============================================================
# 工具4：可信度评估
# ============================================================

@tool
def assess_confidence(
    state: Annotated[
        dict,
        InjectedState,
    ],
) -> dict[str, Any]:
    """
    评价当前FeO预测、规则结果和文献证据的工程可信度。

    调用前必须已经执行predict_feo和
    check_sintering_rules。

    返回值是启发式工程评分，
    不能解释为预测正确概率。
    """

    prediction_result = (
        _latest_tool_result(
            state=state,
            tool_name="predict_feo",
        )
    )

    if prediction_result is None:
        raise ValueError(
            "可信度评估前必须先调用"
            "predict_feo"
        )

    rule_result = (
        _latest_tool_result(
            state=state,
            tool_name=(
                "check_sintering_rules"
            ),
        )
    )

    if rule_result is None:
        raise ValueError(
            "可信度评估前必须先调用"
            "check_sintering_rules"
        )

    mechanism_results = (
        _all_tool_results(
            state=state,
            tool_name=(
                "retrieve_mechanism"
            ),
        )
    )

    # 删除工具名称，只保留预测器原始输出
    prediction_data = {
        key: value
        for key, value
        in prediction_result.items()
        if key != "tool_name"
    }

    calculator = (
        get_chat_confidence_calculator()
    )

    confidence = calculator.calculate(
        prediction_result=(
            prediction_data
        ),
        rule_results=rule_result.get(
            "rule_results",
            [],
        ),
        triggered_rule_ids=(
            rule_result.get(
                "triggered_rule_ids",
                [],
            )
        ),
        mechanism_results=[
            {
                key: value
                for key, value
                in result.items()
                if key != "tool_name"
            }
            for result
            in mechanism_results
        ],
    )

    return {
        "tool_name": (
            "assess_confidence"
        ),
        **_to_plain_data(
            confidence
        ),
    }


# ============================================================
# 工具5：完整批次分析
# ============================================================

@tool
def analyze_batch(
    user_query: str,
    state: Annotated[
        dict,
        InjectedState,
    ],
) -> dict[str, Any]:
    """
    对当前烧结批次执行完整分析。

    本工具会运行现有固定LangGraph，包括KNN预测、
    规则检查、机理文献检索、可信度评估和最终专家报告。

    只有用户明确要求完整、综合或全流程分析时，
    才应调用本工具。
    """

    batch = _batch_from_state(
        state
    )

    request = AgentRequest(
        user_query=user_query,
        batch_data=batch,
    )

    result = run_feo_graph(
        request=request
    )

    return {
        "tool_name": "analyze_batch",
        "analysis_result": (
            _to_plain_data(
                result
            )
        ),
    }


# ============================================================
# 工具注册表
# ============================================================

CHAT_TOOLS = [
    predict_feo,
    check_sintering_rules,
    retrieve_mechanism,
    assess_confidence,
    analyze_batch,
]


CHAT_TOOLS_BY_NAME = {
    current_tool.name: current_tool
    for current_tool in CHAT_TOOLS
}