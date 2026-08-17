import json

from schemas import SinterBatchInput
from services import RuleEngine


def build_normal_batch(
) -> SinterBatchInput:
    """
    构造一条位于历史中间范围附近的批次。
    """

    return SinterBatchInput.model_validate({
        "hun1_water": 7.038,
        "hun2_water": 5.789,
        "shengshihui": 0.06238,

        "jiaofen": 0.03682,
        "fankuang": 0.24763,

        "pressure_flue_sul": -14.0854,
        "pressure_flue_nor": -14.0270,

        "temp_20#bellow_sul": 428.0,
        "temp_21#bellow_sul": 440.0,
        "temp_22#bellow_sul": 416.4,
        "temp_23#bellow_sul": 436.0,
        "temp_24#bellow_sul": 442.8,

        "temp_20#bellow_nor": 401.6,
        "temp_21#bellow_nor": 468.0,
        "temp_22#bellow_nor": 480.0,
        "temp_23#bellow_nor": 499.0,
        "temp_24#bellow_nor": 454.2,
    })


def build_abnormal_batch(
) -> SinterBatchInput:
    """
    构造一条用于触发多条规则的异常批次。

    该数据仅用于测试代码逻辑，
    不代表真实烧结事故工况。
    """

    return SinterBatchInput.model_validate({
        "hun1_water": 9.0,
        "hun2_water": 8.0,
        "shengshihui": 0.070,

        "jiaofen": 0.050,
        "fankuang": 0.300,

        "pressure_flue_sul": -25.0,
        "pressure_flue_nor": -10.0,

        "temp_20#bellow_sul": 700.0,
        "temp_21#bellow_sul": 700.0,
        "temp_22#bellow_sul": 700.0,
        "temp_23#bellow_sul": 700.0,
        "temp_24#bellow_sul": 700.0,

        "temp_20#bellow_nor": 400.0,
        "temp_21#bellow_nor": 400.0,
        "temp_22#bellow_nor": 400.0,
        "temp_23#bellow_nor": 400.0,
        "temp_24#bellow_nor": 400.0,
    })


def result_dictionary(
    results,
) -> dict:
    """按rule_id组织结果。"""

    return {
        result.rule_id: result
        for result in results
    }


def test_rule_engine_loads_five_rules(
) -> None:
    """测试规则配置能否正常加载。"""

    engine = RuleEngine()

    assert engine.rule_ids == [
        "M001",
        "M002",
        "M003",
        "M004",
        "M005",
    ]


def test_normal_batch(
) -> None:
    """测试正常范围附近的批次。"""

    engine = RuleEngine()

    results = engine.evaluate(
        build_normal_batch()
    )

    result_map = result_dictionary(
        results
    )

    assert len(results) == 5

    assert (
        result_map["M001"].status
        == "normal"
    )

    assert (
        result_map["M003"].status
        == "normal"
    )

    assert (
        result_map["M004"].status
        == "normal"
    )

    assert (
        result_map["M005"].status
        == "normal"
    )

    # 风箱映射尚未得到现场确认
    assert (
        result_map["M002"].status
        == "unknown"
    )


def test_abnormal_batch_triggers_rules(
) -> None:
    """测试异常批次是否触发规则。"""

    engine = RuleEngine()

    results = engine.evaluate(
        build_abnormal_batch()
    )

    result_map = result_dictionary(
        results
    )

    assert (
        result_map["M001"].status
        == "warning"
    )

    assert (
        result_map["M003"].status
        == "warning"
    )

    assert (
        result_map["M004"].status
        == "warning"
    )

    assert (
        result_map["M005"].status
        == "warning"
    )

    assert (
        result_map["M002"].status
        == "unknown"
    )


def test_missing_variables_return_unknown(
) -> None:
    """缺少必要字段时应返回unknown。"""

    engine = RuleEngine()

    incomplete_batch = (
        SinterBatchInput(
            fankuang=0.25
        )
    )

    results = engine.evaluate(
        incomplete_batch
    )

    result_map = result_dictionary(
        results
    )

    assert (
        result_map["M003"].status
        == "unknown"
    )

    assert (
        result_map["M005"].status
        == "unknown"
    )


def test_rule_results_are_json_serializable(
) -> None:
    """规则结果应能够转换为JSON。"""

    engine = RuleEngine()

    results = engine.evaluate(
        build_normal_batch()
    )

    output = [
        result.model_dump()
        for result in results
    ]

    json_text = json.dumps(
        output,
        ensure_ascii=False,
        indent=2,
    )

    print(json_text)

    assert '"rule_id": "M001"' in (
        json_text
    )

    assert '"rule_id": "M005"' in (
        json_text
    )


def test_feo_not_used_by_rules(
) -> None:
    """检查规则变量中没有FeO_value。"""

    engine = RuleEngine()

    for rule in engine.rules.values():
        assert (
            "FeO_value"
            not in rule[
                "required_variables"
            ]
        )