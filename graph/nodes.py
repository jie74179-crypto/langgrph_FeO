from __future__ import annotations

from functools import lru_cache
from typing import Any

from pydantic import BaseModel

from graph.state import AgentState
from schemas.batch import SinterBatchInput
from services.case_predictor import CasePredictor
from services.confidence_calculator import (
    ConfidenceCalculator,
)
from services.mechanism_retriever import (
    MechanismRetriever,
)
from services.rule_engine import RuleEngine

from services.answer_generator import (
    AnswerGenerator,
)


# ============================================================
# 规则对应的知识库检索问题
# ============================================================

RULE_RETRIEVAL_QUERIES = {
    "M001": (
        "Effects of moisture, water addition and quicklime "
        "binder on granulation, permeability and iron ore sintering"
    ),
    "M002": (
        "Burn through point, windbox temperature profile and "
        "sintering endpoint control in iron ore sintering"
    ),
    "M003": (
        "Effects of excessive carbon monoxide, reducing atmosphere, "
        "coke breeze dosage and oxygen potential on FeO content "
        "during iron ore sintering"
    ),
    "M004": (
        "Effects of uneven airflow, pressure imbalance and "
        "temperature distribution on iron ore sintering bed"
    ),
    "M005": (
        "Effects of return fines ratio and recirculation load on "
        "granulation, permeability and iron ore sintering performance"
    ),
}


# 规则引擎中代表规则已触发的状态
TRIGGERED_STATUSES = {
    "warning",
    "abnormal",
    "risk",
    "triggered",
    "alert",
}


# ============================================================
# 通用辅助函数
# ============================================================

def _to_plain_data(value: Any) -> Any:
    """
    将Pydantic对象转换为LangGraph状态和JSON可以保存的普通对象。
    """

    if isinstance(value, BaseModel):
        return value.model_dump()

    if isinstance(value, list):
        return [
            _to_plain_data(item)
            for item in value
        ]

    if isinstance(value, tuple):
        return [
            _to_plain_data(item)
            for item in value
        ]

    if isinstance(value, dict):
        return {
            key: _to_plain_data(item)
            for key, item in value.items()
        }

    return value


def _safe_float(
    value: Any,
    default: float | None = None,
) -> float | None:
    """
    安全地将输入转换成浮点数。
    """

    try:
        if value is None:
            return default

        return float(value)

    except (TypeError, ValueError):
        return default


def _format_float(
    value: Any,
    digits: int = 4,
) -> str:
    """
    将数值转换成适合报告显示的字符串。
    """

    number = _safe_float(value)

    if number is None:
        return "无法计算"

    return f"{number:.{digits}f}"


# ============================================================
# 服务对象加载
# ============================================================

@lru_cache(maxsize=1)
def get_case_predictor() -> CasePredictor:
    """
    每个Python进程只加载一次案例预测器。
    """

    return CasePredictor()


@lru_cache(maxsize=1)
def get_rule_engine() -> RuleEngine:
    """
    每个Python进程只加载一次规则引擎。
    """

    return RuleEngine()


@lru_cache(maxsize=1)
def get_mechanism_retriever() -> MechanismRetriever:
    """
    每个Python进程只加载一次Chroma和Embedding客户端。
    """

    return MechanismRetriever()


@lru_cache(maxsize=1)
def get_confidence_calculator() -> ConfidenceCalculator:
    """
    每个Python进程只加载一次可信度计算器。
    """

    return ConfidenceCalculator()

@lru_cache(maxsize=1)
def get_answer_generator() -> AnswerGenerator:
    """
    每个Python进程只创建一次大模型回答生成器。
    """

    return AnswerGenerator()

# ============================================================
# 节点1：案例预测
# ============================================================

def case_prediction_node(
    state: AgentState,
) -> dict[str, Any]:
    """
    使用KNN历史案例模块预测当前批次FeO。
    """

    try:
        batch = SinterBatchInput.model_validate(
            state["batch_data"]
        )

        predictor = get_case_predictor()
        prediction = predictor.predict(batch)

        return {
            "prediction_result": _to_plain_data(
                prediction
            ),
            "status": "checking_rules",
            "execution_trace": [
                "case_prediction_completed"
            ],
        }

    except Exception as exc:
        return {
            "status": "failed",
            "errors": [
                (
                    "案例预测失败："
                    f"{type(exc).__name__}: {exc}"
                )
            ],
            "execution_trace": [
                "case_prediction_failed"
            ],
        }


# ============================================================
# 节点2：规则检查
# ============================================================

def rule_check_node(
    state: AgentState,
) -> dict[str, Any]:
    """
    调用规则引擎检查当前批次的机理一致性。
    """

    try:
        batch = SinterBatchInput.model_validate(
            state["batch_data"]
        )

        engine = get_rule_engine()
        raw_results = engine.evaluate(batch)

        rule_results = _to_plain_data(
            raw_results
        )

        triggered_rule_ids: list[str] = []

        for result in rule_results:
            status = str(
                result.get("status", "")
            ).strip().lower()

            rule_id = str(
                result.get("rule_id", "")
            ).strip().upper()

            if (
                status in TRIGGERED_STATUSES
                and rule_id
            ):
                triggered_rule_ids.append(
                    rule_id
                )

        # 去除重复规则，同时保持原顺序
        triggered_rule_ids = list(
            dict.fromkeys(triggered_rule_ids)
        )

        return {
            "rule_results": rule_results,
            "triggered_rule_ids": triggered_rule_ids,
            "status": "retrieving_knowledge",
            "execution_trace": [
                "rule_check_completed"
            ],
        }

    except Exception as exc:
        return {
            "status": "failed",
            "errors": [
                (
                    "规则检查失败："
                    f"{type(exc).__name__}: {exc}"
                )
            ],
            "execution_trace": [
                "rule_check_failed"
            ],
        }


# ============================================================
# 节点3：机理知识检索
# ============================================================

def mechanism_retrieval_node(
    state: AgentState,
) -> dict[str, Any]:
    """
    根据被触发的规则检索对应机理文献。
    """

    triggered_rule_ids = state.get(
        "triggered_rule_ids",
        [],
    )

    # 没有规则触发时，不需要调用Embedding接口
    if not triggered_rule_ids:
        return {
            "retrieval_queries": [],
            "mechanism_results": [],
            "status": "assessing_confidence",
            "execution_trace": [
                "mechanism_retrieval_skipped"
            ],
        }

    try:
        retriever = get_mechanism_retriever()

        retrieval_queries: list[
            dict[str, str]
        ] = []

        mechanism_results: list[
            dict[str, Any]
        ] = []

        warnings: list[str] = []

        for rule_id in triggered_rule_ids:
            query = RULE_RETRIEVAL_QUERIES.get(
                rule_id,
                state.get(
                    "user_query",
                    "iron ore sintering mechanism",
                ),
            )

            retrieval_queries.append(
                {
                    "rule_id": rule_id,
                    "query": query,
                }
            )

            try:
                result = retriever.retrieve(
                    query=query,
                    rule_id=rule_id,
                    k=4,
                )

                plain_result = _to_plain_data(
                    result
                )

                # 确保检索结果保留对应规则编号
                if isinstance(plain_result, dict):
                    plain_result.setdefault(
                        "rule_id",
                        rule_id,
                    )

                mechanism_results.append(
                    plain_result
                )

            except Exception as exc:
                warnings.append(
                    (
                        f"{rule_id}机理检索失败："
                        f"{type(exc).__name__}: {exc}"
                    )
                )

        return {
            "retrieval_queries": retrieval_queries,
            "mechanism_results": mechanism_results,
            "warnings": warnings,
            "status": "assessing_confidence",
            "execution_trace": [
                "mechanism_retrieval_completed"
            ],
        }

    except Exception as exc:
        return {
            "status": "failed",
            "errors": [
                (
                    "机理检索服务加载失败："
                    f"{type(exc).__name__}: {exc}"
                )
            ],
            "execution_trace": [
                "mechanism_retrieval_failed"
            ],
        }


# ============================================================
# 节点4：可信度评估
# ============================================================

def confidence_assessment_node(
    state: AgentState,
) -> dict[str, Any]:
    """
    综合预测结果、规则结果和文献覆盖情况，
    生成工程可信度判断。
    """

    try:
        calculator = get_confidence_calculator()

        result = calculator.calculate(
            prediction_result=state.get(
                "prediction_result",
                {},
            ),
            rule_results=state.get(
                "rule_results",
                [],
            ),
            triggered_rule_ids=state.get(
                "triggered_rule_ids",
                [],
            ),
            mechanism_results=state.get(
                "mechanism_results",
                [],
            ),
        )

        return {
            "confidence_result": (
                result.model_dump()
            ),
            # 可信度评估完成后进入最终回答阶段
            "status": "generating_answer",
            "execution_trace": [
                "confidence_assessment_completed"
            ],
        }

    except Exception as exc:
        return {
            "status": "failed",
            "errors": [
                (
                    "可信度评估失败："
                    f"{type(exc).__name__}: {exc}"
                )
            ],
            "execution_trace": [
                "confidence_assessment_failed"
            ],
        }


# ============================================================
# 最终回答辅助函数
# ============================================================

def _extract_evidence_summary(
    mechanism_results: list[dict[str, Any]],
) -> list[str]:
    """
    从RAG检索结果中提取文献来源摘要。

    这里只输出来源信息，不直接把整段PDF文本放入最终回答。
    """

    summaries: list[str] = []

    for result in mechanism_results:
        if not isinstance(result, dict):
            continue

        rule_id = str(
            result.get("rule_id", "")
        ).strip()

        evidences = result.get(
            "evidences",
            [],
        )

        if not isinstance(evidences, list):
            continue

        for evidence in evidences[:2]:
            if not isinstance(evidence, dict):
                continue

            title = str(
                evidence.get(
                    "source_title",
                    "未知文献",
                )
            ).strip()

            source_id = str(
                evidence.get(
                    "source_id",
                    "",
                )
            ).strip()

            page = evidence.get("page")
            distance = _safe_float(
                evidence.get("distance")
            )

            source_label = title

            if source_id:
                source_label += (
                    f"（{source_id}）"
                )

            if page is not None:
                source_label += (
                    f"，第{page}页"
                )

            if distance is not None:
                source_label += (
                    f"，向量距离{distance:.4f}"
                )

            if rule_id:
                source_label = (
                    f"{rule_id}：{source_label}"
                )

            summaries.append(source_label)

    return summaries


def _build_final_answer_text(
    state: AgentState,
) -> str:
    """
    将各工具输出整理成人员可读的最终回答。

    这里采用确定性模板，避免测试阶段调用大模型API。
    """

    prediction = state.get(
        "prediction_result",
        {},
    )

    confidence = state.get(
        "confidence_result",
        {},
    )

    triggered_rule_ids = state.get(
        "triggered_rule_ids",
        [],
    )

    mechanism_results = state.get(
        "mechanism_results",
        [],
    )

    warnings = state.get(
        "warnings",
        [],
    )

    predicted_feo = _format_float(
        prediction.get("predicted_feo")
    )

    k_value = prediction.get("k", "未知")

    neighbor_std = _format_float(
        prediction.get(
            "neighbor_feo_std"
        )
    )

    mean_distance = _format_float(
        prediction.get(
            "mean_neighbor_distance"
        )
    )

    out_of_distribution = bool(
        prediction.get(
            "out_of_distribution",
            False,
        )
    )

    confidence_level = str(
        confidence.get(
            "level",
            "unknown",
        )
    )

    heuristic_score = _format_float(
        confidence.get(
            "heuristic_score"
        ),
        digits=2,
    )

    logical_consistency = str(
        confidence.get(
            "logical_consistency",
            "indeterminate",
        )
    )

    lines = [
        "FeO烧结过程综合分析结果",
        "",
        (
            f"案例预测FeO为{predicted_feo}，"
            f"使用{k_value}个历史相似案例。"
        ),
        (
            f"相似案例FeO标准差为{neighbor_std}，"
            f"平均邻居距离为{mean_distance}。"
        ),
    ]

    if out_of_distribution:
        lines.append(
            "当前输入被案例预测器标记为分布外样本，"
            "预测结果应谨慎使用。"
        )
    else:
        lines.append(
            "当前输入未被案例预测器标记为分布外样本。"
        )

    lines.extend(
        [
            "",
            "规则检查结果",
        ]
    )

    if triggered_rule_ids:
        lines.append(
            "触发的机理规则："
            + "、".join(triggered_rule_ids)
            + "。"
        )
    else:
        lines.append(
            "当前批次没有触发已配置的异常机理规则。"
        )

    lines.extend(
        [
            "",
            "可信度评估",
            (
                f"可信度等级为{confidence_level}，"
                f"启发式评分为{heuristic_score}，"
                f"逻辑一致性为{logical_consistency}。"
            ),
        ]
    )

    reasons = confidence.get(
        "reasons",
        [],
    )

    if reasons:
        lines.append("主要判断依据：")

        for reason in reasons:
            lines.append(
                f"• {reason}"
            )

    evidence_summaries = (
        _extract_evidence_summary(
            mechanism_results
        )
    )

    lines.extend(
        [
            "",
            "机理文献依据",
        ]
    )

    if evidence_summaries:
        for summary in evidence_summaries:
            lines.append(
                f"• {summary}"
            )
    elif triggered_rule_ids:
        lines.append(
            "存在规则触发，但当前没有获得有效文献证据。"
        )
    else:
        lines.append(
            "当前没有异常规则触发，未执行针对性文献检索。"
        )

    limitations = confidence.get(
        "limitations",
        [],
    )

    if limitations:
        lines.extend(
            [
                "",
                "使用限制",
            ]
        )

        for limitation in limitations:
            lines.append(
                f"• {limitation}"
            )

    if warnings:
        lines.extend(
            [
                "",
                "运行警告",
            ]
        )

        for warning in warnings:
            lines.append(
                f"• {warning}"
            )

    return "\n".join(lines)


# ============================================================
# 节点5：最终回答
# ============================================================
def final_answer_node(
    state: AgentState,
) -> dict[str, Any]:
    """
    使用大模型综合案例预测、规则结果、
    机理文献和可信度结果。
    """

    try:
        generator = (
            get_answer_generator()
        )

        final_answer = generator.generate(
            user_query=state.get(
                "user_query",
                "",
            ),
            batch_data=state.get(
                "batch_data",
                {},
            ),
            prediction_result=state.get(
                "prediction_result",
                {},
            ),
            rule_results=state.get(
                "rule_results",
                [],
            ),
            triggered_rule_ids=state.get(
                "triggered_rule_ids",
                [],
            ),
            mechanism_results=state.get(
                "mechanism_results",
                [],
            ),
            confidence_result=state.get(
                "confidence_result",
                {},
            ),
        )

        return {
            "final_answer": final_answer,
            "status": "completed",
            "execution_trace": [
                "final_answer_completed"
            ],
        }

    except Exception as exc:
        return {
            "status": "failed",
            "errors": [
                (
                    "最终回答生成失败："
                    f"{type(exc).__name__}: {exc}"
                )
            ],
            "execution_trace": [
                "final_answer_failed"
            ],
        }