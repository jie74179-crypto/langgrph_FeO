from __future__ import annotations

from typing import Literal

from graph.state import AgentState


def _state_has_failed(
    state: AgentState,
) -> bool:
    """
    判断当前执行状态是否已经失败。
    """

    return (
        state.get("status") == "failed"
        or bool(state.get("errors"))
    )


def route_after_case_prediction(
    state: AgentState,
) -> Literal["rule_check", "end"]:
    """
    案例预测成功后进入规则检查。
    预测失败时终止工作流。
    """

    if _state_has_failed(state):
        return "end"

    return "rule_check"


def route_after_rule_check(
    state: AgentState,
) -> Literal["mechanism_retrieval", "end"]:
    """
    规则检查成功后进入机理检索。
    规则检查失败时终止工作流。
    """

    if _state_has_failed(state):
        return "end"

    return "mechanism_retrieval"

def route_after_mechanism_retrieval(
    state: AgentState,
) -> Literal[
    "confidence_assessment",
    "end",
]:
    if _state_has_failed(state):
        return "end"

    return "confidence_assessment"

def route_after_confidence_assessment(
    state: AgentState,
) -> Literal[
    "final_answer",
    "end",
]:
    if _state_has_failed(state):
        return "end"

    return "final_answer"