from pathlib import Path

import pandas as pd
import pytest

from config.features import (
    MODEL_FEATURE_COLUMNS,
    TARGET_COLUMN,
)
from schemas import SinterBatchInput
from services import CasePredictor


PROJECT_ROOT = Path(
    __file__
).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "historical_cases.csv"
)


def load_first_valid_batch(
) -> SinterBatchInput:
    """从历史CSV读取一条有效批次。"""

    dataframe = pd.read_csv(
        DATA_PATH,
        encoding="utf-8-sig",
        nrows=1,
    )

    row = dataframe.iloc[0]

    batch_dictionary = {
        column: float(row[column])
        for column
        in MODEL_FEATURE_COLUMNS
    }

    batch_dictionary["batch_id"] = (
        str(row["Frame_index"])
    )

    return SinterBatchInput.model_validate(
        batch_dictionary
    )


def test_case_predictor_loads() -> None:
    """测试模型能否正常加载。"""

    predictor = CasePredictor()

    assert predictor.k >= 1
    assert len(
        predictor.feature_names
    ) > 0

    assert TARGET_COLUMN not in (
        predictor.feature_names
    )


def test_case_prediction() -> None:
    """测试是否能够返回有效预测结果。"""

    predictor = CasePredictor()

    batch = load_first_valid_batch()

    result = predictor.predict(batch)

    print(
        result.model_dump_json(
            indent=2
        )
    )

    assert result.predicted_feo > 0

    assert result.k == len(
        result.neighbors
    )

    assert len(result.neighbors) == (
        predictor.k
    )

    total_weight = sum(
        neighbor.weight
        for neighbor
        in result.neighbors
    )

    assert total_weight == pytest.approx(
        1.0,
        abs=1e-8,
    )

    assert all(
        neighbor.distance >= 0
        for neighbor
        in result.neighbors
    )


def test_prediction_is_deterministic(
) -> None:
    """相同输入应得到相同结果。"""

    predictor = CasePredictor()

    batch = load_first_valid_batch()

    result_1 = predictor.predict(
        batch
    )

    result_2 = predictor.predict(
        batch
    )

    assert (
        result_1.predicted_feo
        == pytest.approx(
            result_2.predicted_feo,
            abs=1e-12,
        )
    )


def test_missing_features_rejected(
) -> None:
    """缺少模型字段时必须拒绝预测。"""

    predictor = CasePredictor()

    incomplete_batch = (
        SinterBatchInput(
            jiaofen=0.036,
            shengshihui=0.062,
            fankuang=0.247,
        )
    )

    with pytest.raises(
        ValueError,
        match="案例预测缺少必要字段",
    ):
        predictor.predict(
            incomplete_batch
        )


def test_feo_not_used_as_feature(
) -> None:
    """再次检查FeO没有进入模型输入。"""

    predictor = CasePredictor()

    assert TARGET_COLUMN not in (
        predictor.feature_names
    )