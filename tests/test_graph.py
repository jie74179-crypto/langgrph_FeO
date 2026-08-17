import graph.nodes as nodes_module
from langgraph.graph import END, START, StateGraph

from graph.builder import build_feo_graph
from graph.nodes import (
    case_prediction_node,
    mechanism_retrieval_node,
    rule_check_node,
)
from services.confidence_calculator import (
    ConfidenceCalculator,
)
from graph.state import AgentState, create_initial_state
from schemas.batch import AgentRequest


def create_demo_request() -> AgentRequest:
    return AgentRequest(
        user_query="请分析这一批烧结过程数据",
        batch_data={
            "batch_id": "graph_demo_001",
            "jiaofen": 0.0368,
            "shengshihui": 0.0624,
            "fankuang": 0.2475,
            "v_shaojie": 2.37,
            "thickness": 779.0,
            "pressure_flue_sul": -14.09,
            "pressure_flue_nor": -14.03,
        },
    )


def test_initial_state_creation():
    request = create_demo_request()

    state = create_initial_state(
        request=request,
        request_id="request_001",
    )

    assert state["request_id"] == "request_001"
    assert state["status"] == "received"
    assert state["user_query"] == "请分析这一批烧结过程数据"

    assert (
        state["batch_data"]["batch_id"]
        == "graph_demo_001"
    )

    assert "FeO_value" not in state["batch_data"]
    assert state["warnings"] == []
    assert state["errors"] == []

    assert state["execution_trace"] == [
        "request_received"
    ]


def prediction_demo_node(
    state: AgentState,
) -> dict:
    return {
        "prediction_result": {
            "predicted_feo": 9.35,
            "k": 5,
        },
        "status": "checking_rules",
        "execution_trace": [
            "case_prediction_completed"
        ],
    }


def rule_demo_node(
    state: AgentState,
) -> dict:
    return {
        "rule_results": [
            {
                "rule_id": "M003",
                "status": "warning",
            }
        ],
        "triggered_rule_ids": ["M003"],
        "status": "retrieving_knowledge",
        "warnings": [
            "检测到M003机理风险"
        ],
        "execution_trace": [
            "rule_check_completed"
        ],
    }


def test_state_updates_and_reducers():
    builder = StateGraph(AgentState)

    builder.add_node(
        "prediction_demo",
        prediction_demo_node,
    )

    builder.add_node(
        "rule_demo",
        rule_demo_node,
    )

    builder.add_edge(
        START,
        "prediction_demo",
    )

    builder.add_edge(
        "prediction_demo",
        "rule_demo",
    )

    builder.add_edge(
        "rule_demo",
        END,
    )

    graph = builder.compile()

    initial_state = create_initial_state(
        request=create_demo_request(),
        request_id="request_002",
    )

    result = graph.invoke(initial_state)

    assert result["prediction_result"]["predicted_feo"] == 9.35
    assert result["triggered_rule_ids"] == ["M003"]

    assert result["execution_trace"] == [
        "request_received",
        "case_prediction_completed",
        "rule_check_completed",
    ]

    assert result["warnings"] == [
        "检测到M003机理风险"
    ]

    assert result["status"] == "retrieving_knowledge"


class FakeCasePredictor:
    def predict(self, batch):
        return {
            "predicted_feo": 9.42,
            "k": 5,
            "neighbors": [],
            "neighbor_feo_std": 0.08,
            "mean_neighbor_distance": 0.31,
            "out_of_distribution": False,
            "missing_features": [],
        }


class FakeRuleEngine:
    def evaluate(self, batch):
        return [
            {
                "rule_id": "M001",
                "rule_name": "水分与生石灰配合异常",
                "status": "normal",
            },
            {
                "rule_id": "M003",
                "rule_name": "高焦粉与强热状态导致FeO升高风险",
                "status": "warning",
            },
        ]


class FakeAnswerGenerator:
    def generate(self, **kwargs):
        return (
            "这是测试环境生成的FeO专家分析报告。"
        )


class FakeMechanismRetriever:
    def retrieve(
        self,
        query,
        rule_id=None,
        k=4,
    ):
        return {
            "query": query,
            "rule_id": rule_id,
            "requested_k": k,
            "retrieved_count": 1,
            "evidences": [
                {
                    "rank": 1,
                    "content": (
                        "An excess amount of CO would result "
                        "in the increase of FeO content."
                    ),
                    "distance": 1.04,
                    "source_id": "ZHA2012_CO_FEO",
                    "source_title": (
                        "Effects of Circulated Flue Gas "
                        "Components on Iron Ore Sintering"
                    ),
                    "page": 4,
                    "rule_ids": ["M003"],
                    "mechanism_topic": (
                        "fuel_reduction_feo"
                    ),
                }
            ],
        }


def test_real_nodes_with_fake_services(
    monkeypatch,
):
    monkeypatch.setattr(
        nodes_module,
        "get_case_predictor",
        lambda: FakeCasePredictor(),
    )

    monkeypatch.setattr(
        nodes_module,
        "get_rule_engine",
        lambda: FakeRuleEngine(),
    )

    monkeypatch.setattr(
        nodes_module,
        "get_mechanism_retriever",
        lambda: FakeMechanismRetriever(),
    )

    builder = StateGraph(AgentState)

    builder.add_node(
        "case_prediction",
        case_prediction_node,
    )

    builder.add_node(
        "rule_check",
        rule_check_node,
    )

    builder.add_node(
        "mechanism_retrieval",
        mechanism_retrieval_node,
    )

    builder.add_edge(
        START,
        "case_prediction",
    )

    builder.add_edge(
        "case_prediction",
        "rule_check",
    )

    builder.add_edge(
        "rule_check",
        "mechanism_retrieval",
    )

    builder.add_edge(
        "mechanism_retrieval",
        END,
    )

    graph = builder.compile()

    initial_state = create_initial_state(
        request=create_demo_request(),
        request_id="node_test_001",
    )

    result = graph.invoke(initial_state)

    assert result["prediction_result"][
        "predicted_feo"
    ] == 9.42

    assert result["triggered_rule_ids"] == [
        "M003"
    ]

    assert len(
        result["mechanism_results"]
    ) == 1

    assert result["mechanism_results"][0][
        "rule_id"
    ] == "M003"

    assert result["status"] == (
        "assessing_confidence"
    )

    assert result["execution_trace"] == [
        "request_received",
        "case_prediction_completed",
        "rule_check_completed",
        "mechanism_retrieval_completed",
    ]


def test_compiled_graph_success_route(
    monkeypatch,
):
    monkeypatch.setattr(
        nodes_module,
        "get_case_predictor",
        lambda: FakeCasePredictor(),
    )

    monkeypatch.setattr(
        nodes_module,
        "get_rule_engine",
        lambda: FakeRuleEngine(),
    )

    monkeypatch.setattr(
        nodes_module,
        "get_mechanism_retriever",
        lambda: FakeMechanismRetriever(),
    )

    monkeypatch.setattr(
        nodes_module,
        "get_answer_generator",
        lambda: FakeAnswerGenerator(),
    )

    graph = build_feo_graph()

    initial_state = create_initial_state(
        request=create_demo_request(),
        request_id="route_success_001",
    )

    result = graph.invoke(initial_state)

    assert result["status"] == "completed"

    assert result["final_answer"] == (
        "这是测试环境生成的FeO专家分析报告。"
    )

    assert result["prediction_result"][
        "predicted_feo"
    ] == 9.42

    assert result["triggered_rule_ids"] == [
        "M003"
    ]

    assert len(
        result["mechanism_results"]
    ) == 1

    assert result["execution_trace"] == [
        "request_received",
        "case_prediction_completed",
        "rule_check_completed",
        "mechanism_retrieval_completed",
        "confidence_assessment_completed",
        "final_answer_completed",
    ]

    assert "confidence_result" in result

    assert result["confidence_result"][
               "level"
           ] in {
               "high",
               "medium",
               "low",
           }
class FailingCasePredictor:
    def predict(self, batch):
        raise RuntimeError(
            "模拟KNN模型加载失败"
        )


class ForbiddenRuleEngine:
    def evaluate(self, batch):
        raise AssertionError(
            "预测失败后不应继续调用规则引擎"
        )


def test_compiled_graph_stops_after_prediction_failure(
    monkeypatch,
):
    monkeypatch.setattr(
        nodes_module,
        "get_case_predictor",
        lambda: FailingCasePredictor(),
    )

    monkeypatch.setattr(
        nodes_module,
        "get_rule_engine",
        lambda: ForbiddenRuleEngine(),
    )

    graph = build_feo_graph()

    initial_state = create_initial_state(
        request=create_demo_request(),
        request_id="route_failure_001",
    )

    result = graph.invoke(initial_state)

    assert result["status"] == "failed"

    assert len(result["errors"]) == 1

    assert "案例预测失败" in result["errors"][0]

    assert result["execution_trace"] == [
        "request_received",
        "case_prediction_failed",
    ]

    assert result["rule_results"] == []
    assert result["mechanism_results"] == []


def test_confidence_calculator_high():
    calculator = ConfidenceCalculator()

    result = calculator.calculate(
        prediction_result={
            "predicted_feo": 9.42,
            "neighbor_feo_std": 0.06,
            "mean_neighbor_distance": 0.30,
            "out_of_distribution": False,
            "missing_features": [],
        },
        rule_results=[
            {
                "rule_id": "M003",
                "status": "warning",
            }
        ],
        triggered_rule_ids=["M003"],
        mechanism_results=[
            {
                "rule_id": "M003",
                "retrieved_count": 1,
                "evidences": [
                    {
                        "content": (
                            "Excess CO increases FeO."
                        )
                    }
                ],
            }
        ],
    )

    assert result.level == "high"
    assert result.heuristic_score >= 0.80

    assert result.logical_consistency == (
        "supported_by_retrieved_evidence"
    )


def test_confidence_calculator_low_for_ood():
    calculator = ConfidenceCalculator()

    result = calculator.calculate(
        prediction_result={
            "predicted_feo": 9.70,
            "neighbor_feo_std": 0.20,
            "mean_neighbor_distance": 4.50,
            "out_of_distribution": True,
            "missing_features": [
                "jiaofen",
                "shengshihui",
                "fankuang",
            ],
        },
        rule_results=[
            {
                "rule_id": "M003",
                "status": "warning",
            }
        ],
        triggered_rule_ids=["M003"],
        mechanism_results=[],
    )

    assert result.level == "low"
    assert result.heuristic_score < 0.55

    assert result.logical_consistency == (
        "insufficient_evidence"
    )