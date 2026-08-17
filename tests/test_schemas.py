from pydantic import ValidationError

from schemas import (
    AgentRequest,
    NeighborCase,
    PredictionResult,
    SinterBatchInput,
)


def test_valid_batch() -> None:
    """测试正常批次输入。"""

    raw_data = {
        "batch_id": "demo_001",
        "temp_24#bellow_sul": 350.2,
        "temp_24#bellow_nor": 342.8,
        "pressure_flue_sul": -13.4,
        "pressure_flue_nor": -12.9,
        "v_shaojie": 2.7,
        "thickness": 720.0,
        "jiaofen": 4.2,
        "shengshihui": 3.1,
        "fankuang": 28.5,
    }

    batch = SinterBatchInput.model_validate(raw_data)

    print("1. Schema校验成功")
    print(batch)

    print("\n2. 当前提供的过程字段")
    print(batch.available_process_fields())

    print("\n3. 当前缺失的过程字段")
    print(batch.missing_process_fields())

    print("\n4. 恢复成原始CSV字段名")
    print(batch.to_original_column_dict())


def test_agent_request() -> None:
    """测试一次完整用户请求。"""

    request = AgentRequest(
        user_query="请综合分析这一批烧结过程数据",
        batch_data={
            "jiaofen": 4.2,
            "shengshihui": 3.1,
            "fankuang": 28.5,
        },
    )

    print("\n5. AgentRequest校验成功")
    print(request.model_dump())


def test_prediction_result() -> None:
    """测试KNN预测结果的标准格式。"""

    result = PredictionResult(
        predicted_feo=8.37,
        k=3,
        neighbors=[
            NeighborCase(
                case_id="case_1001",
                distance=0.18,
                weight=0.52,
                feo_value=8.20,
            ),
            NeighborCase(
                case_id="case_1002",
                distance=0.25,
                weight=0.31,
                feo_value=8.55,
            ),
            NeighborCase(
                case_id="case_1003",
                distance=0.39,
                weight=0.17,
                feo_value=8.40,
            ),
        ],
        neighbor_feo_std=0.14,
        mean_neighbor_distance=0.27,
        out_of_distribution=False,
        missing_features=[],
    )

    print("\n6. PredictionResult校验成功")
    print(result.model_dump_json(indent=2))


def test_target_leakage_rejected() -> None:
    """
    测试FeO_value是否会被拒绝。

    FeO_value属于预测目标。
    它不应出现在在线输入中。
    """

    invalid_data = {
        "jiaofen": 4.2,
        "shengshihui": 3.1,
        "fankuang": 28.5,
        "FeO_value": 8.6,
    }

    try:
        SinterBatchInput.model_validate(invalid_data)
    except ValidationError as error:
        print("\n7. FeO_value已被正确拒绝")
        print(error)
    else:
        raise AssertionError("错误：FeO_value没有被Schema拒绝")


def test_empty_batch_rejected() -> None:
    """测试空批次是否会被拒绝。"""

    try:
        SinterBatchInput.model_validate({
            "batch_id": "empty_batch"
        })
    except ValidationError as error:
        print("\n8. 空批次已被正确拒绝")
        print(error)
    else:
        raise AssertionError("错误：空批次没有被Schema拒绝")


if __name__ == "__main__":
    test_valid_batch()
    test_agent_request()
    test_prediction_result()
    test_target_leakage_rejected()
    test_empty_batch_rejected()

    print("\n全部Schema测试通过。")