from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


# =========================================================
# 项目路径
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from config.features import (  # noqa: E402
    DISTANCE_EPSILON,
    FEATURE_WEIGHTS,
    FORBIDDEN_MODEL_COLUMNS,
    KNN_K,
    MODEL_FEATURE_COLUMNS,
    ROW_ID_COLUMN,
    TARGET_COLUMN,
    TEST_RATIO,
)


DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "historical_cases.csv"
)

MODELS_DIR = PROJECT_ROOT / "models"

MODEL_PATH = (
    MODELS_DIR
    / "knn_model.joblib"
)

SCALER_PATH = (
    MODELS_DIR
    / "scaler.joblib"
)

METADATA_PATH = (
    MODELS_DIR
    / "training_metadata.json"
)


# =========================================================
# 通用函数
# =========================================================

def calculate_sha256(file_path: Path) -> str:
    """计算文件SHA-256。"""

    sha256 = hashlib.sha256()

    with file_path.open("rb") as file:
        for block in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            sha256.update(block)

    return sha256.hexdigest()


def parse_frame_time(
    frame_index: pd.Series,
) -> pd.Series:
    """
    从Frame_index前14位解析时间。

    示例：
        20211208170354.266

    前14位表示：
        2021-12-08 17:03:54
    """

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


def calculate_inverse_distance_weights(
    distances: np.ndarray,
) -> np.ndarray:
    """
    根据距离计算归一化邻居权重。

    如果存在距离为0的案例，只使用所有距离为0的案例，
    并在这些案例之间平均分配权重。
    """

    distances = np.asarray(
        distances,
        dtype=float,
    )

    zero_mask = np.isclose(
        distances,
        0.0,
        atol=DISTANCE_EPSILON,
    )

    if zero_mask.any():
        weights = np.zeros_like(
            distances,
            dtype=float,
        )

        weights[zero_mask] = (
            1.0 / zero_mask.sum()
        )

        return weights

    inverse_distances = 1.0 / (
        distances + DISTANCE_EPSILON
    )

    return (
        inverse_distances
        / inverse_distances.sum()
    )


def apply_feature_weights(
    standardized_features: np.ndarray,
) -> np.ndarray:
    """
    对标准化后的特征应用特征权重。

    欧氏距离计算的是平方差之和，因此使用权重平方根。
    """

    weight_vector = np.array(
        [
            FEATURE_WEIGHTS[column]
            for column
            in MODEL_FEATURE_COLUMNS
        ],
        dtype=float,
    )

    if np.any(weight_vector <= 0):
        raise ValueError(
            "所有特征权重必须大于0"
        )

    return (
        standardized_features
        * np.sqrt(weight_vector)
    )


def predict_from_neighbors(
    neighbor_model: NearestNeighbors,
    query_features: np.ndarray,
    train_targets: np.ndarray,
    k: int,
) -> tuple[
    np.ndarray,
    np.ndarray,
]:
    """
    为多条测试数据进行距离加权预测。

    返回：
        预测值
        每条测试数据的平均近邻距离
    """

    distances, indices = (
        neighbor_model.kneighbors(
            query_features,
            n_neighbors=k,
        )
    )

    predictions: list[float] = []
    mean_distances: list[float] = []

    for row_distances, row_indices in zip(
        distances,
        indices,
    ):
        neighbor_targets = (
            train_targets[row_indices]
        )

        weights = (
            calculate_inverse_distance_weights(
                row_distances
            )
        )

        prediction = float(
            np.sum(
                weights * neighbor_targets
            )
        )

        predictions.append(prediction)

        mean_distances.append(
            float(row_distances.mean())
        )

    return (
        np.asarray(predictions),
        np.asarray(mean_distances),
    )


# =========================================================
# 主训练流程
# =========================================================

def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "没有找到历史案例数据：\n"
            f"{DATA_PATH}"
        )

    if TARGET_COLUMN in MODEL_FEATURE_COLUMNS:
        raise ValueError(
            "FeO_value不能进入模型输入特征"
        )

    forbidden_overlap = (
        set(MODEL_FEATURE_COLUMNS)
        & set(FORBIDDEN_MODEL_COLUMNS)
    )

    if forbidden_overlap:
        raise ValueError(
            "模型输入中包含禁止字段："
            f"{sorted(forbidden_overlap)}"
        )

    if set(FEATURE_WEIGHTS) != set(
        MODEL_FEATURE_COLUMNS
    ):
        raise ValueError(
            "FEATURE_WEIGHTS与"
            "MODEL_FEATURE_COLUMNS不一致"
        )

    print("=" * 70)
    print("训练FeO加权KNN案例预测模型")
    print("=" * 70)

    original_hash = calculate_sha256(
        DATA_PATH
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
            "CSV缺少模型需要的字段："
            f"{missing_columns}"
        )

    # 从Frame_index解析真正时间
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

    if invalid_time_count > 0:
        raise ValueError(
            "存在无法解析的Frame_index："
            f"{invalid_time_count}条"
        )

    # 按时间升序排列
    dataframe = (
        dataframe
        .sort_values(
            "_event_time",
            kind="stable",
        )
        .reset_index(drop=True)
    )

    # 将模型字段转换为数值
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

    rows_before = len(dataframe)

    # 当前数据没有缺失。
    # 这里保留防护，防止以后替换CSV后静默报错。
    dataframe = (
        dataframe
        .dropna(
            subset=numeric_columns
        )
        .reset_index(drop=True)
    )

    rows_after = len(dataframe)

    removed_rows = (
        rows_before - rows_after
    )

    if len(dataframe) <= KNN_K:
        raise ValueError(
            "有效样本数量不足以训练KNN"
        )

    # 最后10%作为测试集
    split_index = int(
        len(dataframe)
        * (1.0 - TEST_RATIO)
    )

    if split_index <= KNN_K:
        raise ValueError(
            "训练集样本数量不足"
        )

    train_dataframe = (
        dataframe.iloc[:split_index]
        .copy()
    )

    test_dataframe = (
        dataframe.iloc[split_index:]
        .copy()
    )

    feature_names = list(
        MODEL_FEATURE_COLUMNS
    )

    x_train_raw = (
        train_dataframe[
            feature_names
        ]
        .to_numpy(dtype=float)
    )

    x_test_raw = (
        test_dataframe[
            feature_names
        ]
        .to_numpy(dtype=float)
    )

    y_train = (
        train_dataframe[
            TARGET_COLUMN
        ]
        .to_numpy(dtype=float)
    )

    y_test = (
        test_dataframe[
            TARGET_COLUMN
        ]
        .to_numpy(dtype=float)
    )

    # 标准化器只在训练集上拟合
    scaler = StandardScaler()

    x_train_standardized = (
        scaler.fit_transform(
            x_train_raw
        )
    )

    x_test_standardized = (
        scaler.transform(
            x_test_raw
        )
    )

    # 加入特征权重
    x_train_weighted = (
        apply_feature_weights(
            x_train_standardized
        )
    )

    x_test_weighted = (
        apply_feature_weights(
            x_test_standardized
        )
    )

    # 训练近邻检索模型
    neighbor_model = NearestNeighbors(
        n_neighbors=KNN_K,
        metric="euclidean",
        algorithm="auto",
    )

    neighbor_model.fit(
        x_train_weighted
    )

    # 测试集预测
    test_predictions, test_mean_distances = (
        predict_from_neighbors(
            neighbor_model=neighbor_model,
            query_features=x_test_weighted,
            train_targets=y_train,
            k=KNN_K,
        )
    )

    mae = float(
        mean_absolute_error(
            y_test,
            test_predictions,
        )
    )

    rmse = float(
        np.sqrt(
            mean_squared_error(
                y_test,
                test_predictions,
            )
        )
    )

    r2 = float(
        r2_score(
            y_test,
            test_predictions,
        )
    )

    # 估计训练数据内部的正常邻居距离
    #
    # 查询训练样本本身时，第一个邻居通常是自己，
    # 因此使用KNN_K + 1个邻居并删除第一个距离。
    training_neighbor_count = min(
        KNN_K + 1,
        len(train_dataframe),
    )

    train_distances, _ = (
        neighbor_model.kneighbors(
            x_train_weighted,
            n_neighbors=(
                training_neighbor_count
            ),
        )
    )

    if training_neighbor_count > KNN_K:
        train_distances_without_self = (
            train_distances[:, 1:]
        )
    else:
        train_distances_without_self = (
            train_distances
        )

    train_mean_distances = (
        train_distances_without_self.mean(
            axis=1
        )
    )

    # 超出该距离时标记为分布外样本
    ood_distance_threshold = float(
        np.quantile(
            train_mean_distances,
            0.95,
        )
    )

    test_ood_count = int(
        (
            test_mean_distances
            > ood_distance_threshold
        ).sum()
    )

    MODELS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # 模型包保存：
    # 近邻模型、训练目标、训练案例编号和配置。
    model_bundle = {
        "model_type":
            "weighted_knn_case_retrieval",

        "neighbor_model":
            neighbor_model,

        "train_targets":
            y_train,

        "train_case_ids":
            train_dataframe[
                ROW_ID_COLUMN
            ]
            .astype(str)
            .to_numpy(),

        "train_event_times":
            train_dataframe[
                "_event_time"
            ]
            .astype(str)
            .to_numpy(),

        "feature_names":
            feature_names,

        "feature_weights":
            dict(FEATURE_WEIGHTS),

        "k":
            KNN_K,

        "ood_distance_threshold":
            ood_distance_threshold,
    }

    joblib.dump(
        model_bundle,
        MODEL_PATH,
    )

    joblib.dump(
        scaler,
        SCALER_PATH,
    )

    metadata = {
        "model_type":
            "weighted_knn_case_retrieval",

        "created_at":
            datetime.now().isoformat(
                timespec="seconds"
            ),

        "data_file":
            str(DATA_PATH),

        "data_sha256":
            original_hash,

        "rows_before_cleaning":
            rows_before,

        "rows_removed_due_to_missing":
            removed_rows,

        "rows_used":
            rows_after,

        "train_rows":
            len(train_dataframe),

        "test_rows":
            len(test_dataframe),

        "test_ratio":
            TEST_RATIO,

        "split_strategy":
            "按Frame_index解析时间排序，"
            "最后10%的行作为测试集",

        "train_time_start":
            str(
                train_dataframe[
                    "_event_time"
                ].min()
            ),

        "train_time_end":
            str(
                train_dataframe[
                    "_event_time"
                ].max()
            ),

        "test_time_start":
            str(
                test_dataframe[
                    "_event_time"
                ].min()
            ),

        "test_time_end":
            str(
                test_dataframe[
                    "_event_time"
                ].max()
            ),

        "target_column":
            TARGET_COLUMN,

        "feature_count":
            len(feature_names),

        "feature_names":
            feature_names,

        "feature_weights":
            dict(FEATURE_WEIGHTS),

        "k":
            KNN_K,

        "neighbor_weighting":
            "inverse_distance",

        "ood_distance_threshold":
            ood_distance_threshold,

        "test_ood_count":
            test_ood_count,

        "metrics": {
            "mae": mae,
            "rmse": rmse,
            "r2": r2,
        },

        "limitations": [
            "当前数据仅覆盖约29.5小时",
            "测试集按连续数据行划分",
            "当前指标只用于验证项目框架",
            "尚未进行特征权重优化",
        ],
    }

    with METADATA_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            metadata,
            file,
            ensure_ascii=False,
            indent=2,
        )

    final_hash = calculate_sha256(
        DATA_PATH
    )

    if original_hash != final_hash:
        raise RuntimeError(
            "训练前后原始CSV哈希不同"
        )

    print(f"有效总样本数：{rows_after}")
    print(
        f"训练集样本数："
        f"{len(train_dataframe)}"
    )
    print(
        f"测试集样本数："
        f"{len(test_dataframe)}"
    )
    print(
        f"模型特征数："
        f"{len(feature_names)}"
    )
    print(f"K值：{KNN_K}")

    print(
        "训练时间范围："
        f"{metadata['train_time_start']} 至 "
        f"{metadata['train_time_end']}"
    )

    print(
        "测试时间范围："
        f"{metadata['test_time_start']} 至 "
        f"{metadata['test_time_end']}"
    )

    print(f"测试集MAE：{mae:.6f}")
    print(f"测试集RMSE：{rmse:.6f}")
    print(f"测试集R²：{r2:.6f}")

    print(
        "测试集中分布外样本数："
        f"{test_ood_count}"
    )

    print(
        f"模型保存位置：{MODEL_PATH}"
    )
    print(
        f"标准化器保存位置："
        f"{SCALER_PATH}"
    )
    print(
        f"训练元数据保存位置："
        f"{METADATA_PATH}"
    )

    print(
        "原始数据是否保持不变："
        f"{original_hash == final_hash}"
    )

    print("\n模型训练完成。")


if __name__ == "__main__":
    main()