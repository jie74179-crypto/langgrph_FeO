from types import SimpleNamespace

import pytest

from services.answer_generator import (
    AnswerGenerator,
)


class FakeLLM:
    """
    模拟大模型，避免测试消耗API。
    """

    def __init__(self) -> None:
        self.received_messages = []

    def invoke(self, messages):
        self.received_messages = messages

        return SimpleNamespace(
            content=(
                "一、FeO预测结果\n"
                "当前批次预测FeO为9.35。\n\n"
                "二、过程状态与规则判断\n"
                "当前没有触发已有异常规则。\n\n"
                "三、烧结机理分析\n"
                "现有信息不足以确认具体异常机理。\n\n"
                "四、可信度与局限性\n"
                "当前可信度为high。\n\n"
                "五、建议关注事项\n"
                "建议持续关注过程变量变化。"
            )
        )


class EmptyFakeLLM:
    def invoke(self, messages):
        return SimpleNamespace(
            content=""
        )


def create_generator(
    llm=None,
) -> AnswerGenerator:
    return AnswerGenerator(
        llm=llm or FakeLLM()
    )


def test_answer_generator_returns_text():
    fake_llm = FakeLLM()

    generator = create_generator(
        fake_llm
    )

    result = generator.generate(
        user_query="请分析当前批次",
        batch_data={
            "jiaofen": 0.0368,
            "shengshihui": 0.0623,
        },
        prediction_result={
            "predicted_feo": 9.35,
            "k": 5,
            "out_of_distribution": False,
        },
        rule_results=[],
        triggered_rule_ids=[],
        mechanism_results=[],
        confidence_result={
            "level": "high",
            "heuristic_score": 0.97,
        },
    )

    assert isinstance(result, str)
    assert result
    assert "FeO" in result
    assert len(
        fake_llm.received_messages
    ) == 2


def test_prompt_contains_tool_results():
    fake_llm = FakeLLM()

    generator = create_generator(
        fake_llm
    )

    generator.generate(
        user_query="分析M003风险",
        batch_data={
            "jiaofen": 0.039,
        },
        prediction_result={
            "predicted_feo": 9.42,
        },
        rule_results=[
            {
                "rule_id": "M003",
                "status": "warning",
            }
        ],
        triggered_rule_ids=[
            "M003"
        ],
        mechanism_results=[],
        confidence_result={
            "level": "medium",
        },
    )

    human_message = (
        fake_llm
        .received_messages[1]
        .content
    )

    assert "M003" in human_message
    assert "9.42" in human_message
    assert "jiaofen" in human_message


def test_evidence_is_truncated():
    generator = create_generator()

    long_content = "烧结机理" * 1000

    prepared = (
        generator
        ._prepare_mechanism_evidence(
            [
                {
                    "rule_id": "M003",
                    "evidences": [
                        {
                            "source_id":
                                "TEST001",
                            "content":
                                long_content,
                        }
                    ],
                }
            ]
        )
    )

    content = prepared[0][
        "evidences"
    ][0]["content"]

    assert len(content) < len(
        long_content
    )
    assert content.endswith("……")


def test_empty_llm_response_rejected():
    generator = AnswerGenerator(
        llm=EmptyFakeLLM()
    )

    with pytest.raises(
        ValueError,
        match="大模型返回了空回答",
    ):
        generator.generate(
            user_query="测试",
            batch_data={},
            prediction_result={},
            rule_results=[],
            triggered_rule_ids=[],
            mechanism_results=[],
            confidence_result={},
        )