from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------
# 确保直接运行scripts目录中的文件时，可以导入项目根目录模块
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from config.features import (  # noqa: E402
    EXPECTED_COLUMNS,
    PROCESS_COLUMNS,
    ROW_ID_COLUMN,
    TARGET_COLUMN,
    TIME_COLUMN,
    UNVERIFIED_SEMANTIC_COLUMNS,
)


DATA_PATH = PROJECT_ROOT / "data" / "historical_cases.csv"


def calculate_sha256(file_path: Path) -> str:
    """计算文件SHA-256，用于确认审计过程没有修改原始文件。"""

    sha256 = hashlib.sha256()

    with file_path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(block)

    return sha256.hexdigest()


def read_csv_safely(file_path: Path) -> tuple[pd.DataFrame, str]:
    """
    尝试使用常见编码读取CSV。

    返回：
        DataFrame
        实际使用的编码
    """

    encodings = (
        "utf-8-sig",
        "utf-8",
        "gb18030",
    )

    errors: list[str] = []

    for encoding in encodings:
        try:
            dataframe = pd.read_csv(
                file_path,
                encoding=encoding,
                low_memory=False,
            )
            return dataframe, encoding

        except UnicodeDecodeError as error:
            errors.append(
                f"{encoding}: {error}"
            )

    error_message = "\n".join(errors)

    raise RuntimeError(
        "CSV编码识别失败：\n"
        f"{error_message}"
    )


def percentage(count: int, total: int) -> float:
    """计算百分比。"""

    if total == 0:
        return 0.0

    return count / total * 100.0


def convert_numeric(
    dataframe: pd.DataFrame,
    columns: list[str],
) -> tuple[pd.DataFrame, dict[str, int]]:
    """
    将指定字段转换为数值。

    转换仅发生在内存中的副本。
    原始CSV不会被修改。

    返回：
        数值DataFrame
        每个字段无法转换为数值的记录数
    """

    numeric_dataframe = pd.DataFrame(
        index=dataframe.index
    )

    invalid_counts: dict[str, int] = {}

    for column in columns:
        original = dataframe[column]

        converted = pd.to_numeric(
            original,
            errors="coerce",
        )

        invalid_mask = (
            original.notna()
            & converted.isna()
        )

        invalid_counts[column] = int(
            invalid_mask.sum()
        )

        numeric_dataframe[column] = converted

    return numeric_dataframe, invalid_counts


def calculate_column_statistics(
    original_dataframe: pd.DataFrame,
    numeric_dataframe: pd.DataFrame,
    columns: list[str],
    invalid_counts: dict[str, int],
) -> pd.DataFrame:
    """计算每个字段的数据质量统计。"""

    records: list[dict] = []

    row_count = len(original_dataframe)

    for column in columns:
        original = original_dataframe[column]
        numeric = numeric_dataframe[column]

        finite_numeric = numeric.replace(
            [np.inf, -np.inf],
            np.nan,
        )

        missing_count = int(
            original.isna().sum()
        )

        infinite_count = int(
            np.isinf(numeric).sum()
        )

        zero_count = int(
            finite_numeric.eq(0).sum()
        )

        unique_count = int(
            original.nunique(dropna=True)
        )

        valid_numeric = finite_numeric.dropna()

        if valid_numeric.empty:
            minimum = np.nan
            q1 = np.nan
            median = np.nan
            q3 = np.nan
            maximum = np.nan
            mean = np.nan
            standard_deviation = np.nan
            iqr_outlier_count = 0

        else:
            minimum = float(valid_numeric.min())
            q1 = float(valid_numeric.quantile(0.25))
            median = float(valid_numeric.median())
            q3 = float(valid_numeric.quantile(0.75))
            maximum = float(valid_numeric.max())
            mean = float(valid_numeric.mean())
            standard_deviation = float(
                valid_numeric.std()
            )

            iqr = q3 - q1

            if iqr == 0:
                iqr_outlier_count = 0
            else:
                lower_bound = q1 - 1.5 * iqr
                upper_bound = q3 + 1.5 * iqr

                outlier_mask = (
                    (valid_numeric < lower_bound)
                    | (valid_numeric > upper_bound)
                )

                iqr_outlier_count = int(
                    outlier_mask.sum()
                )

        records.append({
            "column": column,
            "original_dtype": str(
                original.dtype
            ),
            "missing_count": missing_count,
            "missing_rate_percent": round(
                percentage(
                    missing_count,
                    row_count,
                ),
                4,
            ),
            "invalid_numeric_count":
                invalid_counts[column],
            "infinite_count": infinite_count,
            "zero_count": zero_count,
            "unique_count": unique_count,
            "minimum": minimum,
            "q1": q1,
            "median": median,
            "q3": q3,
            "maximum": maximum,
            "mean": mean,
            "standard_deviation":
                standard_deviation,
            "iqr_outlier_count":
                iqr_outlier_count,
        })

    return pd.DataFrame(records)


def audit_time_column(
    dataframe: pd.DataFrame,
) -> None:
    """检查时间字段是否真正包含有效时间信息。"""

    print("\n" + "=" * 70)
    print("时间字段检查")
    print("=" * 70)

    if TIME_COLUMN not in dataframe.columns:
        print(
            f"缺少时间字段：{TIME_COLUMN}"
        )
        return

    raw_time = dataframe[TIME_COLUMN]

    non_missing_count = int(
        raw_time.notna().sum()
    )

    unique_count = int(
        raw_time.nunique(dropna=True)
    )

    parsed_time = pd.to_datetime(
        raw_time,
        errors="coerce",
    )

    parsed_count = int(
        parsed_time.notna().sum()
    )

    print(f"字段名称：{TIME_COLUMN}")
    print(
        f"非空记录数：{non_missing_count}"
    )
    print(
        f"唯一值数量：{unique_count}"
    )
    print(
        f"成功解析的时间数量：{parsed_count}"
    )

    if non_missing_count > 0:
        success_rate = percentage(
            parsed_count,
            non_missing_count,
        )
    else:
        success_rate = 0.0

    print(
        f"时间解析成功率：{success_rate:.4f}%"
    )

    if parsed_count > 0:
        print(
            f"最早时间：{parsed_time.min()}"
        )
        print(
            f"最晚时间：{parsed_time.max()}"
        )

    if unique_count <= 1:
        print(
            "警告：该时间字段只有一个唯一值，"
            "不能用于时间顺序划分。"
        )


def audit_row_order(
    dataframe: pd.DataFrame,
) -> None:
    """检查Frame_index能否反映稳定的行顺序。"""

    print("\n" + "=" * 70)
    print("行序号检查")
    print("=" * 70)

    if ROW_ID_COLUMN not in dataframe.columns:
        print(
            f"缺少行序号字段：{ROW_ID_COLUMN}"
        )
        return

    frame_index = pd.to_numeric(
        dataframe[ROW_ID_COLUMN],
        errors="coerce",
    )

    missing_count = int(
        frame_index.isna().sum()
    )

    duplicate_count = int(
        frame_index.duplicated().sum()
    )

    print(
        f"无法转换为数值的数量：{missing_count}"
    )
    print(
        f"重复Frame_index数量：{duplicate_count}"
    )
    print(
        "是否单调递增："
        f"{frame_index.is_monotonic_increasing}"
    )

    if frame_index.notna().any():
        print(
            f"最小Frame_index：{frame_index.min()}"
        )
        print(
            f"最大Frame_index：{frame_index.max()}"
        )


def audit_target(
    dataframe: pd.DataFrame,
    numeric_dataframe: pd.DataFrame,
) -> None:
    """检查FeO目标变量。"""

    print("\n" + "=" * 70)
    print("FeO目标变量检查")
    print("=" * 70)

    target = numeric_dataframe[TARGET_COLUMN]

    finite_target = target.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    valid_target = finite_target.dropna()

    missing_count = int(
        finite_target.isna().sum()
    )

    unique_count = int(
        valid_target.nunique()
    )

    repeated_row_count = int(
        valid_target.duplicated(
            keep=False
        ).sum()
    )

    print(
        f"有效FeO数量：{len(valid_target)}"
    )
    print(
        f"缺失或非有限FeO数量：{missing_count}"
    )
    print(
        f"FeO唯一值数量：{unique_count}"
    )
    print(
        "参与重复FeO值的记录数："
        f"{repeated_row_count}"
    )

    if not valid_target.empty:
        print(
            f"FeO最小值：{valid_target.min():.6f}"
        )
        print(
            f"FeO最大值：{valid_target.max():.6f}"
        )
        print(
            f"FeO均值：{valid_target.mean():.6f}"
        )
        print(
            f"FeO中位数：{valid_target.median():.6f}"
        )
        print(
            f"FeO标准差：{valid_target.std():.6f}"
        )


def audit_duplicate_cases(
    dataframe: pd.DataFrame,
) -> None:
    """检查完全重复记录和过程变量重复记录。"""

    print("\n" + "=" * 70)
    print("重复案例检查")
    print("=" * 70)

    exact_duplicate_count = int(
        dataframe.duplicated().sum()
    )

    exact_duplicate_rows = int(
        dataframe.duplicated(
            keep=False
        ).sum()
    )

    print(
        f"完全重复的额外记录数："
        f"{exact_duplicate_count}"
    )
    print(
        f"涉及完全重复的记录数："
        f"{exact_duplicate_rows}"
    )

    available_process_columns = [
        column
        for column in PROCESS_COLUMNS
        if column in dataframe.columns
    ]

    duplicated_feature_rows = int(
        dataframe.duplicated(
            subset=available_process_columns,
            keep=False,
        ).sum()
    )

    print(
        "过程变量完全相同的记录数："
        f"{duplicated_feature_rows}"
    )

    if (
        available_process_columns
        and TARGET_COLUMN in dataframe.columns
    ):
        grouped_target_counts = (
            dataframe.groupby(
                available_process_columns,
                dropna=False,
            )[TARGET_COLUMN]
            .nunique(dropna=True)
        )

        conflicting_groups = int(
            (grouped_target_counts > 1).sum()
        )

        print(
            "相同过程变量对应不同FeO的组合数："
            f"{conflicting_groups}"
        )


def print_risk_summary(
    column_statistics: pd.DataFrame,
) -> None:
    """输出需要重点处理的数据风险。"""

    print("\n" + "=" * 70)
    print("数据风险汇总")
    print("=" * 70)

    constant_columns = column_statistics.loc[
        column_statistics["unique_count"] <= 1,
        "column",
    ].tolist()

    high_missing_columns = column_statistics.loc[
        column_statistics[
            "missing_rate_percent"
        ] > 20,
        "column",
    ].tolist()

    invalid_numeric_columns = (
        column_statistics.loc[
            column_statistics[
                "invalid_numeric_count"
            ] > 0,
            [
                "column",
                "invalid_numeric_count",
            ],
        ]
    )

    infinite_columns = (
        column_statistics.loc[
            column_statistics[
                "infinite_count"
            ] > 0,
            [
                "column",
                "infinite_count",
            ],
        ]
    )

    print(
        f"恒定字段：{constant_columns}"
    )

    print(
        "缺失率超过20%的字段："
        f"{high_missing_columns}"
    )

    if invalid_numeric_columns.empty:
        print(
            "包含非法数值文本的字段：[]"
        )
    else:
        print(
            "包含非法数值文本的字段："
        )
        print(
            invalid_numeric_columns.to_string(
                index=False
            )
        )

    if infinite_columns.empty:
        print(
            "包含无穷值的字段：[]"
        )
    else:
        print(
            "包含无穷值的字段："
        )
        print(
            infinite_columns.to_string(
                index=False
            )
        )

    print(
        "语义尚未完全核验的字段："
        f"{list(UNVERIFIED_SEMANTIC_COLUMNS)}"
    )

    print(
        "\n说明：IQR异常值仅作为统计标记，"
        "当前脚本不会自动删除这些记录。"
    )


def main() -> None:
    """执行完整数据审计。"""

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "没有找到历史案例CSV：\n"
            f"{DATA_PATH}\n"
            "请将数据复制为"
            "data/historical_cases.csv"
        )

    file_size_mb = (
        DATA_PATH.stat().st_size
        / 1024
        / 1024
    )

    hash_before = calculate_sha256(
        DATA_PATH
    )

    dataframe, encoding = read_csv_safely(
        DATA_PATH
    )

    print("=" * 70)
    print("FeO历史案例数据审计")
    print("=" * 70)

    print(f"文件路径：{DATA_PATH}")
    print(f"文件大小：{file_size_mb:.4f} MB")
    print(f"文件编码：{encoding}")
    print(f"SHA-256：{hash_before}")
    print(f"记录数：{len(dataframe)}")
    print(f"字段数：{len(dataframe.columns)}")

    actual_columns = set(
        dataframe.columns
    )

    expected_columns = set(
        EXPECTED_COLUMNS
    )

    missing_columns = sorted(
        expected_columns - actual_columns
    )

    extra_columns = sorted(
        actual_columns - expected_columns
    )

    print(
        f"缺失的预期字段：{missing_columns}"
    )
    print(
        f"额外字段：{extra_columns}"
    )

    if missing_columns:
        raise ValueError(
            "CSV缺少必要字段，停止审计："
            f"{missing_columns}"
        )

    numeric_columns = [
        TARGET_COLUMN,
        *PROCESS_COLUMNS,
    ]

    numeric_dataframe, invalid_counts = (
        convert_numeric(
            dataframe,
            numeric_columns,
        )
    )

    column_statistics = (
        calculate_column_statistics(
            original_dataframe=dataframe,
            numeric_dataframe=numeric_dataframe,
            columns=numeric_columns,
            invalid_counts=invalid_counts,
        )
    )

    print("\n" + "=" * 70)
    print("过程变量统计")
    print("=" * 70)

    display_columns = [
        "column",
        "missing_rate_percent",
        "invalid_numeric_count",
        "infinite_count",
        "zero_count",
        "unique_count",
        "minimum",
        "median",
        "maximum",
        "iqr_outlier_count",
    ]

    print(
        column_statistics[
            display_columns
        ].to_string(index=False)
    )

    audit_time_column(dataframe)
    audit_row_order(dataframe)

    audit_target(
        dataframe,
        numeric_dataframe,
    )

    audit_duplicate_cases(dataframe)

    print_risk_summary(
        column_statistics
    )

    hash_after = calculate_sha256(
        DATA_PATH
    )

    print("\n" + "=" * 70)
    print("原始文件完整性检查")
    print("=" * 70)

    print(
        f"审计前SHA-256：{hash_before}"
    )
    print(
        f"审计后SHA-256：{hash_after}"
    )
    print(
        "文件是否保持不变："
        f"{hash_before == hash_after}"
    )

    if hash_before != hash_after:
        raise RuntimeError(
            "文件哈希发生变化，"
            "原始CSV可能被修改。"
        )

    print("\n数据审计完成。")


if __name__ == "__main__":
    main()