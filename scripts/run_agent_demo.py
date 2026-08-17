from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from config.features import (  # noqa: E402
    MODEL_FEATURE_COLUMNS,
    ROW_ID_COLUMN,
    TARGET_COLUMN,
    TEST_RATIO,
)
from graph.builder import run_feo_graph  # noqa: E402
from schemas.batch import AgentRequest  # noqa: E402


DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "historical_cases.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs"


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "从FeO历史数据测试区间选择一条记录，"
            "运行LangGraph真实端到端流程。"
        )
    )

    parser.add_argument(
        "--row-index",
        type=int,
        default=-1,
        help=(
            "清洗并按时间排序后的绝对行索引；"
            "默认-1表示最后一行。"
        ),
    )

    parser.add_argument(
        "--query",
        type=str,
        default=(
            "请综合分析当前批次的FeO预测结果、"
            "过程状态、机理风险和可信度。"
        ),
        help="提交给Agent的用户问题。",
    )

    return parser.parse_args()


def parse_frame_time(
    frame_index: pd.Series,
) -> pd.Series:
    """按照训练脚本相同方式解析Frame_index时间。"""

    frame_text = (
        frame_index
        .astype("string")
        .str.strip()
    )

    timestamp_text = frame_text.str.extract(
        r"^(\d{14})",
        expand=False,
    )

    return pd.to_datetime(
        timestamp_text,
        format="%Y%m%d%H%M%S",
        errors="coerce",
    )


def load_demo_dataframe() -> pd.DataFrame:
    """按训练阶段相同方式读取、排序和清洗数据。"""

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "没有找到历史案例数据：\n"
            f"{DATA_PATH}"
        )

    dataframe = pd.read_csv(
        DATA_PATH,
        encoding="utf-8-sig",
        low_memory=False,
        dtype={
            ROW_ID_COLUMN: "string",
        },
    )

    required_columns = {
        ROW_ID_COLUMN,
        TARGET_COLUMN,
        *MODEL_FEATURE_COLUMNS,
    }

    missing_columns = sorted(
        required_columns
        - set(dataframe.columns)
    )

    if missing_columns:
        raise ValueError(
            "历史数据缺少必要字段："
            f"{missing_columns}"
        )

    dataframe["_event_time"] = (
        parse_frame_time(
            dataframe[ROW_ID_COLUMN]
        )
    )

    invalid_time_count = int(
        dataframe["_event_time"]
        .isna()
        .sum()
    )

    if invalid_time_count:
        raise ValueError(
            "存在无法解析的Frame_index："
            f"{invalid_time_count}条"
        )

    dataframe = (
        dataframe
        .sort_values(
            "_event_time",
            kind="stable",
        )
        .reset_index(drop=True)
    )

    numeric_columns = [
        *MODEL_FEATURE_COLUMNS,
        TARGET_COLUMN,
    ]

    for column in numeric_columns:
        dataframe[column] = pd.to_numeric(
            dataframe[column],
            errors="coerce",
        )

    dataframe[numeric_columns] = (
        dataframe[numeric_columns]
        .replace(
            [np.inf, -np.inf],
            np.nan,
        )
    )

    dataframe = (
        dataframe
        .dropna(subset=numeric_columns)
        .reset_index(drop=True)
    )

    if dataframe.empty:
        raise ValueError(
            "清洗后没有可用于演示的数据"
        )

    return dataframe


def normalize_row_index(
    row_index: int,
    row_count: int,
) -> int:
    """将负数索引转换成实际绝对索引。"""

    actual_index = row_index

    if row_index < 0:
        actual_index = row_count + row_index

    if not 0 <= actual_index < row_count:
        raise IndexError(
            "row-index超出范围："
            f"{row_index}；有效范围为"
            f"{-row_count}至{row_count - 1}"
        )

    return actual_index


def build_request(
    row: pd.Series,
    user_query: str,
) -> AgentRequest:
    """
    构建Agent输入。

    TARGET_COLUMN只在图外用于评价，绝不写入batch_data。
    """

    batch_data: dict[str, Any] = {
        "batch_id": str(
            row[ROW_ID_COLUMN]
        ),
    }

    for feature_name in MODEL_FEATURE_COLUMNS:
        batch_data[feature_name] = float(
            row[feature_name]
        )

    if TARGET_COLUMN in batch_data:
        raise RuntimeError(
            "目标变量被错误写入Agent输入"
        )

    return AgentRequest(
        user_query=user_query.strip(),
        batch_data=batch_data,
    )


def to_json_safe(value: Any) -> Any:
    """递归转换NumPy、Pandas和Pydantic对象。"""

    if hasattr(value, "model_dump"):
        return to_json_safe(
            value.model_dump()
        )

    if isinstance(value, dict):
        return {
            str(key): to_json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [
            to_json_safe(item)
            for item in value
        ]

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()

    return value


def format_number(
    value: Any,
    digits: int = 4,
) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "无法计算"


def save_result(
    payload: dict[str, Any],
) -> Path:
    """使用时间戳保存结果，避免覆盖已有文件。"""

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output_path = (
        OUTPUT_DIR
        / f"agent_demo_{timestamp}.json"
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            to_json_safe(payload),
            file,
            ensure_ascii=False,
            indent=2,
        )

    return output_path


def main() -> None:
    args = parse_arguments()
    dataframe = load_demo_dataframe()

    actual_row_index = normalize_row_index(
        row_index=args.row_index,
        row_count=len(dataframe),
    )

    split_index = int(
        len(dataframe)
        * (1.0 - TEST_RATIO)
    )

    row = dataframe.iloc[
        actual_row_index
    ]

    request = build_request(
        row=row,
        user_query=args.query,
    )

    batch_id = str(
        row[ROW_ID_COLUMN]
    )

    actual_feo = float(
        row[TARGET_COLUMN]
    )

    input_batch_data = (
        request.batch_data.model_dump(
            by_alias=True,
            exclude_none=True,
        )
    )

    print("=" * 70)
    print("FeO烧结机理Agent真实端到端运行")
    print("=" * 70)
    print(f"数据行索引：{actual_row_index}")
    print(
        "是否位于最后10%测试区间："
        f"{actual_row_index >= split_index}"
    )
    print(f"批次ID：{batch_id}")
    print(
        "输入过程变量数量："
        f"{len(MODEL_FEATURE_COLUMNS)}"
    )
    print(
        f"{TARGET_COLUMN}是否进入Agent输入："
        f"{TARGET_COLUMN in input_batch_data}"
    )

    result = run_feo_graph(
        request=request,
        request_id=(
            f"demo_{actual_row_index}_"
            f"{datetime.now().strftime('%Y%m%d%H%M%S')}"
        ),
    )

    prediction = result.get(
        "prediction_result",
        {},
    )

    confidence = result.get(
        "confidence_result",
        {},
    )

    predicted_feo = prediction.get(
        "predicted_feo"
    )

    absolute_error = None

    if predicted_feo is not None:
        absolute_error = abs(
            float(predicted_feo)
            - actual_feo
        )

    payload = {
        "demo_metadata": {
            "data_path": str(DATA_PATH),
            "row_index": actual_row_index,
            "split_index": split_index,
            "is_test_row": (
                actual_row_index >= split_index
            ),
            "batch_id": batch_id,
            "event_time": row["_event_time"],
            "target_excluded_from_input": (
                TARGET_COLUMN
                not in input_batch_data
            ),
        },
        "evaluation_only": {
            "actual_feo": actual_feo,
            "predicted_feo": predicted_feo,
            "absolute_error": absolute_error,
        },
        "agent_result": result,
    }

    output_path = save_result(payload)

    print("\n" + "=" * 70)
    print("执行结果")
    print("=" * 70)
    print(
        "最终状态："
        f"{result.get('status')}"
    )
    print(
        "执行轨迹："
        f"{result.get('execution_trace', [])}"
    )
    print(
        "预测FeO："
        f"{format_number(predicted_feo)}"
    )
    print(
        "真实FeO（仅用于评价）："
        f"{actual_feo:.4f}"
    )
    print(
        "绝对误差："
        f"{format_number(absolute_error)}"
    )
    print(
        "触发规则："
        f"{result.get('triggered_rule_ids', [])}"
    )
    print(
        "可信度等级："
        f"{confidence.get('level', 'unknown')}"
    )
    print(
        "启发式评分："
        f"{confidence.get('heuristic_score', 'unknown')}"
    )
    print(
        "逻辑一致性："
        f"{confidence.get('logical_consistency', 'unknown')}"
    )

    print("\n" + "=" * 70)
    print("Agent最终报告")
    print("=" * 70)

    final_answer = result.get(
        "final_answer",
        "",
    )

    if final_answer:
        print(final_answer)
    else:
        print("未生成最终报告。")

    if result.get("warnings"):
        print("\n运行警告：")
        for warning in result["warnings"]:
            print(f"- {warning}")

    if result.get("errors"):
        print("\n运行错误：")
        for error in result["errors"]:
            print(f"- {error}")

    print("\n结果已保存：")
    print(output_path)

    if result.get("status") != "completed":
        raise RuntimeError(
            "Agent未成功完成，请根据上述错误信息检查。"
        )


if __name__ == "__main__":
    main()