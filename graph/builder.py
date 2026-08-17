from __future__ import annotations

from langgraph.graph import (
    END,
    START,
    StateGraph,
)

from graph.nodes import (
    case_prediction_node,
    confidence_assessment_node,
    final_answer_node,
    mechanism_retrieval_node,
    rule_check_node,
)
from graph.routes import (
    route_after_case_prediction,
    route_after_confidence_assessment,
    route_after_mechanism_retrieval,
    route_after_rule_check,
)
from graph.state import (
    AgentState,
    create_initial_state,
)
from schemas.batch import AgentRequest


def build_feo_graph():
    """
    构建FeO烧结机理分析工作流。

    执行顺序：
    1. 历史案例预测；
    2. 机理规则检查；
    3. 相关文献检索；
    4. 工程可信度评估；
    5. 最终回答生成。
    """

    builder = StateGraph(AgentState)

    # ========================================================
    # 注册节点
    # ========================================================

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

    builder.add_node(
        "confidence_assessment",
        confidence_assessment_node,
    )

    builder.add_node(
        "final_answer",
        final_answer_node,
    )

    # ========================================================
    # 设置入口
    # ========================================================

    builder.add_edge(
        START,
        "case_prediction",
    )

    # ========================================================
    # 案例预测之后的路由
    # ========================================================

    builder.add_conditional_edges(
        "case_prediction",
        route_after_case_prediction,
        {
            "rule_check": "rule_check",
            "end": END,
        },
    )

    # ========================================================
    # 规则检查之后的路由
    # ========================================================

    builder.add_conditional_edges(
        "rule_check",
        route_after_rule_check,
        {
            "mechanism_retrieval": (
                "mechanism_retrieval"
            ),
            "end": END,
        },
    )

    # ========================================================
    # 机理检索之后的路由
    # ========================================================

    builder.add_conditional_edges(
        "mechanism_retrieval",
        route_after_mechanism_retrieval,
        {
            "confidence_assessment": (
                "confidence_assessment"
            ),
            "end": END,
        },
    )

    # ========================================================
    # 可信度评估之后的路由
    # ========================================================

    builder.add_conditional_edges(
        "confidence_assessment",
        route_after_confidence_assessment,
        {
            "final_answer": "final_answer",
            "end": END,
        },
    )

    # ========================================================
    # 最终回答完成后结束
    # ========================================================

    builder.add_edge(
        "final_answer",
        END,
    )

    return builder.compile()


def run_feo_graph(
    request: AgentRequest,
    request_id: str | None = None,
) -> AgentState:
    """
    根据AgentRequest创建初始状态并执行完整工作流。
    """

    graph = build_feo_graph()

    initial_state = create_initial_state(
        request=request,
        request_id=request_id,
    )

    result = graph.invoke(
        initial_state
    )

    return result