from __future__ import annotations

from typing import Any

import graph.chat_tools as chat_tools_module

import pytest
from pydantic import BaseModel

from graph.chat_tools import (
    CHAT_TOOLS,
    CHAT_TOOLS_BY_NAME,
    analyze_batch,
    assess_confidence,
    check_sintering_rules,
    predict_feo,
    retrieve_mechanism,
)
from schemas.results import (
    ConfidenceResult,
)


# ============================================================
# Fake预测服务
# ============================================================

class FakePredictionResult(
    BaseModel
):
    predicted_feo: float
    k: int
    neighbors: list[dict[str, Any]]
    neighbor_feo_std: float
    mean_neighbor_distance: float
    out_of_distribution: bool
    missing_features: list[str]


class FakeCasePredictor:
    def predict(
        self,
        batch,
    ):
        return FakePredictionResult(
            predicted_feo=9.35,
            k=5,
            neighbors=[],
            neighbor_feo_std=0.04,
            mean_neighbor_distance=0.20,
            out_of_distribution=False,
            missing_features=[],
        )


# ============================================================
# Fake规则服务
# ============================================================

class FakeRuleResult(
    BaseModel
):
    rule_id: str
    status: str
    message: str


class FakeRuleEngine:
    def evaluate(
        self,
        batch,
    ):
        return [
            FakeRuleResult(
                rule_id="M001",
                status="normal",
                message="M001未触发",
            ),
            FakeRuleResult(
                rule_id="M003",
                status="warning",
                message="M003已触发",
            ),
        ]


# ============================================================
# Fake文献检索服务
# ============================================================

class FakeRetrievalResult(
    BaseModel
):
    query: str
    rule_id: str | None
    requested_k: int
    retrieved_count: int
    evidences: list[
        dict[str, Any]
    ]


class FakeMechanismRetriever:
    def retrieve(
        self,
        query,
        rule_id=None,
        k=4,
    ):
        return FakeRetrievalResult(
            query=query,
            rule_id=rule_id,
            requested_k=k,
            retrieved_count=1,
            evidences=[
                {
                    "source_id": (
                        "paper_001"
                    ),
                    "content": (
                        "测试文献证据"
                    ),
                }
            ],
        )


# ============================================================
# Fake可信度服务
# ============================================================

class FakeConfidenceCalculator:
    def calculate(
        self,
        prediction_result,
        rule_results,
        triggered_rule_ids,
        mechanism_results,
    ):
        assert prediction_result[
            "predicted_feo"
        ] == 9.35

        assert triggered_rule_ids == [
            "M003"
        ]

        assert len(
            rule_results
        ) == 2

        assert len(
            mechanism_results
        ) == 1

        return ConfidenceResult(
            heuristic_score=0.92,
            level="high",
            prediction_reliability=0.95,
            mechanism_coverage=1.0,
            rule_completeness=1.0,
            logical_consistency=(
                "supported_by_retrieved_evidence"
            ),
            covered_rule_ids=[
                "M003"
            ],
            uncovered_rule_ids=[],
            reasons=[
                "测试可信度结果"
            ],
            limitations=[
                "启发式评分"
            ],
        )


# ============================================================
# 测试状态
# ============================================================

def create_demo_state(
) -> dict[str, Any]:
    return {
        "batch_data": {
            "batch_id": (
                "tool_batch_001"
            ),
            "jiaofen": 0.0368,
            "shengshihui": 0.0624,
            "fankuang": 0.2475,
        },
        "tool_results": {},
    }


# ============================================================
# 测试1：工具注册
# ============================================================

def test_tool_registry_contains_five_tools():
    expected_names = {
        "predict_feo",
        "check_sintering_rules",
        "retrieve_mechanism",
        "assess_confidence",
        "analyze_batch",
    }

    assert len(
        CHAT_TOOLS
    ) == 5

    assert set(
        CHAT_TOOLS_BY_NAME
    ) == expected_names


# ============================================================
# 测试2：预测工具
# ============================================================

def test_predict_feo_uses_existing_service(
    monkeypatch,
):
    monkeypatch.setattr(
        chat_tools_module,
        "get_chat_case_predictor",
        lambda: FakeCasePredictor(),
    )

    result = predict_feo.func(
        state=create_demo_state()
    )

    assert result["tool_name"] == (
        "predict_feo"
    )

    assert result[
        "predicted_feo"
    ] == 9.35

    assert result["k"] == 5


# ============================================================
# 测试3：规则工具
# ============================================================

def test_check_rules_returns_triggered_ids(
    monkeypatch,
):
    monkeypatch.setattr(
        chat_tools_module,
        "get_chat_rule_engine",
        lambda: FakeRuleEngine(),
    )

    result = (
        check_sintering_rules.func(
            state=create_demo_state()
        )
    )

    assert result["tool_name"] == (
        "check_sintering_rules"
    )

    assert result[
        "triggered_rule_ids"
    ] == ["M003"]

    assert len(
        result["rule_results"]
    ) == 2


# ============================================================
# 测试4：文献检索工具
# ============================================================

def test_retrieve_mechanism_normalizes_rule_id(
    monkeypatch,
):
    monkeypatch.setattr(
        chat_tools_module,
        "get_chat_mechanism_retriever",
        lambda: (
            FakeMechanismRetriever()
        ),
    )

    result = retrieve_mechanism.func(
        query=(
            "焦粉为什么可能影响FeO？"
        ),
        rule_id="m003",
        k=3,
    )

    assert result["tool_name"] == (
        "retrieve_mechanism"
    )

    assert result[
        "rule_id"
    ] == "M003"

    assert result[
        "retrieved_count"
    ] == 1


def test_invalid_rule_id_is_rejected():
    with pytest.raises(
        ValueError,
        match="M001至M005",
    ):
        retrieve_mechanism.func(
            query="测试问题",
            rule_id="M999",
            k=3,
        )


# ============================================================
# 测试5：可信度工具
# ============================================================

def test_assess_confidence_uses_saved_results(
    monkeypatch,
):
    monkeypatch.setattr(
        chat_tools_module,
        "get_chat_confidence_calculator",
        lambda: (
            FakeConfidenceCalculator()
        ),
    )

    state = create_demo_state()

    state["tool_results"] = {
        "call_predict_001": {
            "tool_name": (
                "predict_feo"
            ),
            "predicted_feo": 9.35,
            "neighbor_feo_std": 0.04,
            "mean_neighbor_distance": 0.20,
            "out_of_distribution": False,
            "missing_features": [],
        },

        "call_rule_001": {
            "tool_name": (
                "check_sintering_rules"
            ),
            "rule_results": [
                {
                    "rule_id": "M001",
                    "status": "normal",
                },
                {
                    "rule_id": "M003",
                    "status": "warning",
                },
            ],
            "triggered_rule_ids": [
                "M003"
            ],
        },

        "call_rag_001": {
            "tool_name": (
                "retrieve_mechanism"
            ),
            "query": "M003机理",
            "rule_id": "M003",
            "retrieved_count": 1,
            "evidences": [
                {
                    "source_id": (
                        "paper_001"
                    ),
                    "content": (
                        "测试证据"
                    ),
                }
            ],
        },
    }

    result = assess_confidence.func(
        state=state
    )

    assert result["tool_name"] == (
        "assess_confidence"
    )

    assert result[
        "heuristic_score"
    ] == 0.92

    assert result[
        "level"
    ] == "high"


def test_confidence_requires_previous_tools():
    with pytest.raises(
        ValueError,
        match="predict_feo",
    ):
        assess_confidence.func(
            state=create_demo_state()
        )


# ============================================================
# 测试6：完整分析工具
# ============================================================

def test_analyze_batch_reuses_fixed_graph(
    monkeypatch,
):
    def fake_run_feo_graph(
        request,
        request_id=None,
    ):
        assert request.user_query == (
            "请完整分析当前批次"
        )

        assert (
            request.batch_data.batch_id
            == "tool_batch_001"
        )

        return {
            "status": "completed",
            "prediction_result": {
                "predicted_feo": 9.35,
            },
            "final_answer": (
                "测试完整报告"
            ),
        }

    monkeypatch.setattr(
        chat_tools_module,
        "run_feo_graph",
        fake_run_feo_graph,
    )

    result = analyze_batch.func(
        user_query=(
            "请完整分析当前批次"
        ),
        state=create_demo_state(),
    )

    assert result["tool_name"] == (
        "analyze_batch"
    )

    assert result[
        "analysis_result"
    ]["status"] == "completed"

    assert result[
        "analysis_result"
    ]["final_answer"] == (
        "测试完整报告"
    )