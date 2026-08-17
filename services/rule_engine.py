from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import yaml

from schemas import (
    PredictionResult,
    RuleConditionResult,
    RuleResult,
    SinterBatchInput,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_RULES_PATH = (
    PROJECT_ROOT
    / "config"
    / "rules.yaml"
)


SOUTH_WINDBOX_COLUMNS = [
    f"temp_{box}#bellow_sul"
    for box in range(20, 25)
]

NORTH_WINDBOX_COLUMNS = [
    f"temp_{box}#bellow_nor"
    for box in range(20, 25)
]


class RuleEngine:
    """
    FeO烧结机理规则引擎。

    主要职责：
    1. 加载rules.yaml；
    2. 检查规则所需变量；
    3. 计算派生变量；
    4. 执行M001至M005；
    5. 返回结构化RuleResult。

    规则引擎不调用大模型。
    """

    def __init__(
        self,
        rules_path: str | Path = (
            DEFAULT_RULES_PATH
        ),
    ) -> None:
        self.rules_path = Path(
            rules_path
        )

        if not self.rules_path.exists():
            raise FileNotFoundError(
                "没有找到规则配置文件：\n"
                f"{self.rules_path}"
            )

        with self.rules_path.open(
            "r",
            encoding="utf-8",
        ) as file:
            configuration = yaml.safe_load(
                file
            )

        if not isinstance(
            configuration,
            dict,
        ):
            raise ValueError(
                "rules.yaml根节点必须是字典"
            )

        rules = configuration.get(
            "rules"
        )

        if not isinstance(rules, list):
            raise ValueError(
                "rules.yaml中缺少rules列表"
            )

        self.configuration = (
            configuration
        )

        self.rules = {
            rule["rule_id"]: rule
            for rule in rules
        }

        self._validate_configuration()

    @property
    def rule_ids(self) -> list[str]:
        """返回全部规则编号。"""

        return list(
            self.rules.keys()
        )

    def _validate_configuration(
        self,
    ) -> None:
        """检查规则配置是否完整。"""

        expected_rule_ids = {
            "M001",
            "M002",
            "M003",
            "M004",
            "M005",
        }

        actual_rule_ids = set(
            self.rules
        )

        if actual_rule_ids != (
            expected_rule_ids
        ):
            raise ValueError(
                "规则编号不完整："
                f"{sorted(actual_rule_ids)}"
            )

        for rule_id, rule in (
            self.rules.items()
        ):
            required_keys = {
                "rule_id",
                "name",
                "mechanism_topic",
                "description",
                "required_variables",
            }

            missing_keys = (
                required_keys
                - set(rule)
            )

            if missing_keys:
                raise ValueError(
                    f"{rule_id}缺少配置："
                    f"{sorted(missing_keys)}"
                )

    @staticmethod
    def _batch_to_dictionary(
        batch: SinterBatchInput,
    ) -> dict[str, Any]:
        """
        将批次Schema转换成原始CSV字段名字典。
        """

        return batch.model_dump(
            by_alias=True,
            exclude_none=True,
        )

    @staticmethod
    def _get_missing_variables(
        values: dict[str, Any],
        required_variables: list[str],
    ) -> list[str]:
        """返回当前规则缺少的变量。"""

        return [
            variable
            for variable
            in required_variables
            if variable not in values
            or values[variable] is None
        ]

    @staticmethod
    def _outside_range(
        value: float,
        lower: float,
        upper: float,
    ) -> bool:
        """判断变量是否超出闭区间。"""

        return bool(
            value < lower
            or value > upper
        )

    @staticmethod
    def _unknown_result(
        rule: dict,
        missing_variables: list[str],
    ) -> RuleResult:
        """构造数据不足结果。"""

        conditions = [
            RuleConditionResult(
                variable=variable,
                operator="required",
                threshold=None,
                observed_value=None,
                passed=None,
                message="缺少必要变量",
            )
            for variable
            in missing_variables
        ]

        return RuleResult(
            rule_id=rule["rule_id"],
            rule_name=rule["name"],
            status="unknown",
            mechanism_topic=(
                rule["mechanism_topic"]
            ),
            conditions=conditions,
            observed_values={
                variable: None
                for variable
                in missing_variables
            },
            message=(
                "缺少规则计算需要的变量："
                f"{missing_variables}"
            ),
        )

    def evaluate(
        self,
        batch: SinterBatchInput,
        prediction: PredictionResult | None = None,
    ) -> list[RuleResult]:
        """
        执行全部机理规则。

        prediction参数为后续模型一致性检查预留。
        当前M001至M005不直接使用预测FeO。
        """

        values = (
            self._batch_to_dictionary(
                batch
            )
        )

        results: list[RuleResult] = []

        for rule_id in self.rule_ids:
            rule = self.rules[rule_id]

            missing_variables = (
                self._get_missing_variables(
                    values,
                    rule[
                        "required_variables"
                    ],
                )
            )

            if missing_variables:
                results.append(
                    self._unknown_result(
                        rule,
                        missing_variables,
                    )
                )
                continue

            method = getattr(
                self,
                f"_evaluate_{rule_id.lower()}",
            )

            result = method(
                rule=rule,
                values=values,
                prediction=prediction,
            )

            results.append(result)

        return results

    def _evaluate_m001(
        self,
        rule: dict,
        values: dict[str, Any],
        prediction: PredictionResult | None,
    ) -> RuleResult:
        """M001：水分与生石灰配合异常。"""

        del prediction

        thresholds = rule[
            "thresholds"
        ]

        conditions: list[
            RuleConditionResult
        ] = []

        observed_values: dict[
            str,
            float | None,
        ] = {}

        outside_count = 0

        for variable, bounds in (
            thresholds.items()
        ):
            value = float(
                values[variable]
            )

            lower = float(
                bounds["lower"]
            )

            upper = float(
                bounds["upper"]
            )

            is_outside = (
                self._outside_range(
                    value,
                    lower,
                    upper,
                )
            )

            if is_outside:
                outside_count += 1

            observed_values[
                variable
            ] = value

            conditions.append(
                RuleConditionResult(
                    variable=variable,
                    operator="outside_range",
                    threshold=None,
                    observed_value=value,
                    passed=is_outside,
                    message=(
                        f"正常参考范围："
                        f"[{lower}, {upper}]"
                    ),
                )
            )

        minimum_outside_count = int(
            rule["trigger"][
                "minimum_outside_count"
            ]
        )

        triggered = (
            outside_count
            >= minimum_outside_count
        )

        observed_values[
            "outside_variable_count"
        ] = float(outside_count)

        if triggered:
            status = "warning"
            message = (
                "水分和生石灰相关变量中，"
                f"有{outside_count}个超出"
                "当前历史参考范围。"
            )
        else:
            status = "normal"
            message = (
                "水分和生石灰组合未达到"
                "M001触发条件。"
            )

        return RuleResult(
            rule_id=rule["rule_id"],
            rule_name=rule["name"],
            status=status,
            mechanism_topic=(
                rule["mechanism_topic"]
            ),
            conditions=conditions,
            observed_values=(
                observed_values
            ),
            message=message,
        )

    def _evaluate_m002(
        self,
        rule: dict,
        values: dict[str, Any],
        prediction: PredictionResult | None,
    ) -> RuleResult:
        """M002：烧结终点位置异常。"""

        del prediction

        south_profile = {
            box: float(
                values[
                    f"temp_{box}#bellow_sul"
                ]
            )
            for box in range(20, 25)
        }

        north_profile = {
            box: float(
                values[
                    f"temp_{box}#bellow_nor"
                ]
            )
            for box in range(20, 25)
        }

        south_peak_box = max(
            south_profile,
            key=south_profile.get,
        )

        north_peak_box = max(
            north_profile,
            key=north_profile.get,
        )

        observed_values = {
            "south_btp_peak_box":
                float(south_peak_box),

            "north_btp_peak_box":
                float(north_peak_box),

            "south_peak_temperature":
                float(
                    south_profile[
                        south_peak_box
                    ]
                ),

            "north_peak_temperature":
                float(
                    north_profile[
                        north_peak_box
                    ]
                ),
        }

        mapping_confirmed = bool(
            rule[
                "mapping_confirmed_by_plant"
            ]
        )

        if not mapping_confirmed:
            return RuleResult(
                rule_id=rule["rule_id"],
                rule_name=rule["name"],
                status="unknown",
                mechanism_topic=(
                    rule["mechanism_topic"]
                ),
                conditions=[
                    RuleConditionResult(
                        variable=(
                            "windbox_mapping"
                        ),
                        operator=(
                            "plant_confirmed"
                        ),
                        threshold=None,
                        observed_value=0.0,
                        passed=None,
                        message=(
                            "风箱编号方向和目标"
                            "终点位置尚未得到"
                            "现场确认"
                        ),
                    )
                ],
                observed_values=(
                    observed_values
                ),
                message=(
                    "已计算南北温度峰值位置，"
                    "当前缺少现场风箱映射确认，"
                    "暂不判断是否异常。"
                ),
            )

        allowed = rule[
            "provisional_allowed_peak_boxes"
        ]

        south_abnormal = (
            south_peak_box
            not in allowed["south"]
        )

        north_abnormal = (
            north_peak_box
            not in allowed["north"]
        )

        triggered = (
            south_abnormal
            or north_abnormal
        )

        return RuleResult(
            rule_id=rule["rule_id"],
            rule_name=rule["name"],
            status=(
                "warning"
                if triggered
                else "normal"
            ),
            mechanism_topic=(
                rule["mechanism_topic"]
            ),
            conditions=[
                RuleConditionResult(
                    variable=(
                        "south_btp_peak_box"
                    ),
                    operator="not_in",
                    threshold=None,
                    observed_value=float(
                        south_peak_box
                    ),
                    passed=south_abnormal,
                    message=(
                        "暂定允许位置："
                        f"{allowed['south']}"
                    ),
                ),
                RuleConditionResult(
                    variable=(
                        "north_btp_peak_box"
                    ),
                    operator="not_in",
                    threshold=None,
                    observed_value=float(
                        north_peak_box
                    ),
                    passed=north_abnormal,
                    message=(
                        "暂定允许位置："
                        f"{allowed['north']}"
                    ),
                ),
            ],
            observed_values=(
                observed_values
            ),
            message=(
                "烧结终点峰值位置"
                + (
                    "超出暂定范围。"
                    if triggered
                    else "位于暂定范围内。"
                )
            ),
        )

    def _evaluate_m003(
        self,
        rule: dict,
        values: dict[str, Any],
        prediction: PredictionResult | None,
    ) -> RuleResult:
        """M003：高焦粉和强热状态。"""

        del prediction

        thresholds = rule[
            "thresholds"
        ]

        jiaofen = float(
            values["jiaofen"]
        )

        windbox_temperatures = [
            float(values[column])
            for column in (
                SOUTH_WINDBOX_COLUMNS
                + NORTH_WINDBOX_COLUMNS
            )
        ]

        peak_temperature = float(
            max(windbox_temperatures)
        )

        jiaofen_high = (
            jiaofen
            > float(
                thresholds[
                    "jiaofen_high"
                ]
            )
        )

        temperature_high = (
            peak_temperature
            > float(
                thresholds[
                    "combined_windbox_peak_temperature_high"
                ]
            )
        )

        triggered = (
            jiaofen_high
            and temperature_high
        )

        return RuleResult(
            rule_id=rule["rule_id"],
            rule_name=rule["name"],
            status=(
                "warning"
                if triggered
                else "normal"
            ),
            mechanism_topic=(
                rule["mechanism_topic"]
            ),
            conditions=[
                RuleConditionResult(
                    variable="jiaofen",
                    operator="greater_than",
                    threshold=float(
                        thresholds[
                            "jiaofen_high"
                        ]
                    ),
                    observed_value=jiaofen,
                    passed=jiaofen_high,
                    message=(
                        "焦粉是否处于历史高位"
                    ),
                ),
                RuleConditionResult(
                    variable=(
                        "combined_windbox_"
                        "peak_temperature"
                    ),
                    operator="greater_than",
                    threshold=float(
                        thresholds[
                            "combined_windbox_peak_temperature_high"
                        ]
                    ),
                    observed_value=(
                        peak_temperature
                    ),
                    passed=temperature_high,
                    message=(
                        "末端风箱最高温度"
                        "是否处于历史高位"
                    ),
                ),
            ],
            observed_values={
                "jiaofen": jiaofen,
                "combined_windbox_"
                "peak_temperature":
                    peak_temperature,
            },
            message=(
                "高焦粉与强热状态"
                + (
                    "同时出现，存在FeO"
                    "升高风险。"
                    if triggered
                    else "未同时出现。"
                )
            ),
        )

    def _evaluate_m004(
        self,
        rule: dict,
        values: dict[str, Any],
        prediction: PredictionResult | None,
    ) -> RuleResult:
        """M004：南北气流与热状态失衡。"""

        del prediction

        south_mean = float(
            np.mean(
                [
                    values[column]
                    for column
                    in SOUTH_WINDBOX_COLUMNS
                ]
            )
        )

        north_mean = float(
            np.mean(
                [
                    values[column]
                    for column
                    in NORTH_WINDBOX_COLUMNS
                ]
            )
        )

        temperature_difference = (
            south_mean - north_mean
        )

        pressure_difference = float(
            values[
                "pressure_flue_sul"
            ]
            - values[
                "pressure_flue_nor"
            ]
        )

        thresholds = rule[
            "thresholds"
        ]

        temperature_bounds = thresholds[
            "south_north_temperature_mean_difference"
        ]

        pressure_bounds = thresholds[
            "south_north_pressure_difference"
        ]

        temperature_abnormal = (
            self._outside_range(
                temperature_difference,
                float(
                    temperature_bounds[
                        "lower"
                    ]
                ),
                float(
                    temperature_bounds[
                        "upper"
                    ]
                ),
            )
        )

        pressure_abnormal = (
            self._outside_range(
                pressure_difference,
                float(
                    pressure_bounds[
                        "lower"
                    ]
                ),
                float(
                    pressure_bounds[
                        "upper"
                    ]
                ),
            )
        )

        triggered = (
            temperature_abnormal
            and pressure_abnormal
        )

        return RuleResult(
            rule_id=rule["rule_id"],
            rule_name=rule["name"],
            status=(
                "warning"
                if triggered
                else "normal"
            ),
            mechanism_topic=(
                rule["mechanism_topic"]
            ),
            conditions=[
                RuleConditionResult(
                    variable=(
                        "south_north_"
                        "temperature_mean_"
                        "difference"
                    ),
                    operator=(
                        "outside_range"
                    ),
                    threshold=None,
                    observed_value=float(
                        temperature_difference
                    ),
                    passed=(
                        temperature_abnormal
                    ),
                    message=(
                        "历史参考范围："
                        f"[{temperature_bounds['lower']}, "
                        f"{temperature_bounds['upper']}]"
                    ),
                ),
                RuleConditionResult(
                    variable=(
                        "south_north_"
                        "pressure_difference"
                    ),
                    operator=(
                        "outside_range"
                    ),
                    threshold=None,
                    observed_value=float(
                        pressure_difference
                    ),
                    passed=(
                        pressure_abnormal
                    ),
                    message=(
                        "历史参考范围："
                        f"[{pressure_bounds['lower']}, "
                        f"{pressure_bounds['upper']}]"
                    ),
                ),
            ],
            observed_values={
                "south_temperature_mean":
                    south_mean,

                "north_temperature_mean":
                    north_mean,

                "south_north_temperature_"
                "mean_difference":
                    temperature_difference,

                "south_north_pressure_"
                "difference":
                    pressure_difference,
            },
            message=(
                "南北温度差和压力差"
                + (
                    "同时异常。"
                    if triggered
                    else "未同时达到异常条件。"
                )
            ),
        )

    def _evaluate_m005(
        self,
        rule: dict,
        values: dict[str, Any],
        prediction: PredictionResult | None,
    ) -> RuleResult:
        """M005：返矿循环负荷异常。"""

        del prediction

        thresholds = rule[
            "thresholds"
        ]

        fankuang = float(
            values["fankuang"]
        )

        jiaofen = float(
            values["jiaofen"]
        )

        fankuang_high = (
            fankuang
            > float(
                thresholds[
                    "fankuang_high"
                ]
            )
        )

        jiaofen_high = (
            jiaofen
            > float(
                thresholds[
                    "jiaofen_high"
                ]
            )
        )

        triggered = (
            fankuang_high
            and jiaofen_high
        )

        return RuleResult(
            rule_id=rule["rule_id"],
            rule_name=rule["name"],
            status=(
                "warning"
                if triggered
                else "normal"
            ),
            mechanism_topic=(
                rule["mechanism_topic"]
            ),
            conditions=[
                RuleConditionResult(
                    variable="fankuang",
                    operator="greater_than",
                    threshold=float(
                        thresholds[
                            "fankuang_high"
                        ]
                    ),
                    observed_value=fankuang,
                    passed=fankuang_high,
                    message=(
                        "返矿比例是否处于"
                        "历史高位"
                    ),
                ),
                RuleConditionResult(
                    variable="jiaofen",
                    operator="greater_than",
                    threshold=float(
                        thresholds[
                            "jiaofen_high"
                        ]
                    ),
                    observed_value=jiaofen,
                    passed=jiaofen_high,
                    message=(
                        "焦粉比例是否处于"
                        "历史高位"
                    ),
                ),
            ],
            observed_values={
                "fankuang": fankuang,
                "jiaofen": jiaofen,
            },
            message=(
                "返矿和焦粉"
                + (
                    "同时处于历史高位。"
                    if triggered
                    else "未同时达到高位条件。"
                )
            ),
        )