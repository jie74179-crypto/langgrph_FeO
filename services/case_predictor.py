from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np

from config.features import (
    DISTANCE_EPSILON,
)
from schemas import (
    NeighborCase,
    PredictionResult,
    SinterBatchInput,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "knn_model.joblib"
)

DEFAULT_SCALER_PATH = (
    PROJECT_ROOT
    / "models"
    / "scaler.joblib"
)


class CasePredictor:
    """
    FeO历史案例检索与预测服务。

    该类负责：
    1. 加载模型；
    2. 校验输入特征；
    3. 标准化输入；
    4. 检索K个相似案例；
    5. 计算距离加权FeO；
    6. 返回PredictionResult。
    """

    def __init__(
        self,
        model_path: Path | str = (
            DEFAULT_MODEL_PATH
        ),
        scaler_path: Path | str = (
            DEFAULT_SCALER_PATH
        ),
    ) -> None:
        self.model_path = Path(
            model_path
        )

        self.scaler_path = Path(
            scaler_path
        )

        if not self.model_path.exists():
            raise FileNotFoundError(
                "没有找到KNN模型：\n"
                f"{self.model_path}\n"
                "请先运行"
                "scripts/train_case_predictor.py"
            )

        if not self.scaler_path.exists():
            raise FileNotFoundError(
                "没有找到标准化器：\n"
                f"{self.scaler_path}"
            )

        # joblib文件只能加载自己生成或可信来源的文件
        self.model_bundle = joblib.load(
            self.model_path
        )

        self.scaler = joblib.load(
            self.scaler_path
        )

        self.neighbor_model = (
            self.model_bundle[
                "neighbor_model"
            ]
        )

        self.train_targets = np.asarray(
            self.model_bundle[
                "train_targets"
            ],
            dtype=float,
        )

        self.train_case_ids = np.asarray(
            self.model_bundle[
                "train_case_ids"
            ],
            dtype=str,
        )

        self.train_event_times = np.asarray(
            self.model_bundle[
                "train_event_times"
            ],
            dtype=str,
        )

        self.feature_names = list(
            self.model_bundle[
                "feature_names"
            ]
        )

        self.feature_weights = dict(
            self.model_bundle[
                "feature_weights"
            ]
        )

        self.k = int(
            self.model_bundle["k"]
        )

        self.ood_distance_threshold = float(
            self.model_bundle[
                "ood_distance_threshold"
            ]
        )

        self._validate_model_bundle()

    def _validate_model_bundle(
        self,
    ) -> None:
        """检查模型包内部信息是否一致。"""

        if len(self.train_targets) != len(
            self.train_case_ids
        ):
            raise ValueError(
                "训练目标和案例编号数量不一致"
            )

        if len(self.train_targets) != len(
            self.train_event_times
        ):
            raise ValueError(
                "训练目标和案例时间数量不一致"
            )

        if set(self.feature_names) != set(
            self.feature_weights
        ):
            raise ValueError(
                "特征名称和权重配置不一致"
            )

        if self.k < 1:
            raise ValueError(
                "K必须大于等于1"
            )

    @staticmethod
    def _calculate_neighbor_weights(
        distances: np.ndarray,
    ) -> np.ndarray:
        """根据距离计算归一化权重。"""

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
            distances
            + DISTANCE_EPSILON
        )

        return (
            inverse_distances
            / inverse_distances.sum()
        )

    def _batch_to_feature_array(
        self,
        batch: SinterBatchInput,
    ) -> tuple[
        np.ndarray,
        list[str],
    ]:
        """
        将Pydantic批次对象转换成模型输入数组。

        使用by_alias=True恢复CSV原始列名。
        """

        batch_dictionary = (
            batch.model_dump(
                by_alias=True,
                exclude_none=True,
            )
        )

        missing_features = [
            feature_name
            for feature_name
            in self.feature_names
            if feature_name
            not in batch_dictionary
        ]

        if missing_features:
            return (
                np.empty((1, 0)),
                missing_features,
            )

        feature_values = np.array(
            [
                batch_dictionary[
                    feature_name
                ]
                for feature_name
                in self.feature_names
            ],
            dtype=float,
        ).reshape(1, -1)

        if not np.isfinite(
            feature_values
        ).all():
            raise ValueError(
                "输入包含NaN或无穷值"
            )

        return (
            feature_values,
            [],
        )

    def predict(
        self,
        batch: SinterBatchInput,
    ) -> PredictionResult:
        """
        检索相似历史案例并预测FeO。
        """

        raw_features, missing_features = (
            self._batch_to_feature_array(
                batch
            )
        )

        if missing_features:
            raise ValueError(
                "案例预测缺少必要字段："
                f"{missing_features}"
            )

        standardized_features = (
            self.scaler.transform(
                raw_features
            )
        )

        weight_vector = np.array(
            [
                self.feature_weights[
                    feature_name
                ]
                for feature_name
                in self.feature_names
            ],
            dtype=float,
        )

        weighted_features = (
            standardized_features
            * np.sqrt(weight_vector)
        )

        distances, indices = (
            self.neighbor_model.kneighbors(
                weighted_features,
                n_neighbors=self.k,
            )
        )

        distances = distances[0]
        indices = indices[0]

        neighbor_targets = (
            self.train_targets[indices]
        )

        neighbor_weights = (
            self._calculate_neighbor_weights(
                distances
            )
        )

        predicted_feo = float(
            np.sum(
                neighbor_weights
                * neighbor_targets
            )
        )

        mean_neighbor_distance = float(
            distances.mean()
        )

        neighbor_feo_std = float(
            np.std(
                neighbor_targets,
                ddof=0,
            )
        )

        out_of_distribution = bool(
            mean_neighbor_distance
            > self.ood_distance_threshold
        )

        neighbors = [
            NeighborCase(
                case_id=str(
                    self.train_case_ids[index]
                ),
                distance=float(distance),
                weight=float(weight),
                feo_value=float(
                    self.train_targets[index]
                ),
            )
            for index, distance, weight
            in zip(
                indices,
                distances,
                neighbor_weights,
            )
        ]

        return PredictionResult(
            predicted_feo=predicted_feo,
            k=self.k,
            neighbors=neighbors,
            neighbor_feo_std=(
                neighbor_feo_std
            ),
            mean_neighbor_distance=(
                mean_neighbor_distance
            ),
            out_of_distribution=(
                out_of_distribution
            ),
            missing_features=[],
        )