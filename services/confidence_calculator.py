from __future__ import annotations

import math
from typing import Any

from schemas.results import ConfidenceResult


class ConfidenceCalculator:
    """
    FeO Agent工程可信度评估器。

    该评分是透明的启发式指标，不是概率，
    也不是统计置信区间。
    """

    def calculate(
        self,
        prediction_result: dict[str, Any],
        rule_results: list[dict[str, Any]],
        triggered_rule_ids: list[str],
        mechanism_results: list[dict[str, Any]],
    ) -> ConfidenceResult:
        reasons: list[str] = []
        limitations: list[str] = [
            (
                "heuristic_score是工程启发式评分，"
                "不能解释为预测正确的概率。"
            ),
            (
                "检索到文献只表示存在相关文本，"
                "不能自动证明文本与当前批次具有直接因果关系。"
            ),
        ]

        prediction_reliability = (
            self._calculate_prediction_reliability(
                prediction_result=prediction_result,
                reasons=reasons,
            )
        )

        (
            mechanism_coverage,
            covered_rule_ids,
            uncovered_rule_ids,
        ) = self._calculate_mechanism_coverage(
            triggered_rule_ids=triggered_rule_ids,
            mechanism_results=mechanism_results,
            reasons=reasons,
        )

        rule_completeness = (
            self._calculate_rule_completeness(
                rule_results=rule_results,
                reasons=reasons,
            )
        )

        logical_consistency = (
            self._determine_logical_consistency(
                triggered_rule_ids=triggered_rule_ids,
                covered_rule_ids=covered_rule_ids,
                rule_results=rule_results,
            )
        )

        heuristic_score = (
            0.60 * prediction_reliability
            + 0.25 * mechanism_coverage
            + 0.15 * rule_completeness
        )

        out_of_distribution = bool(
            prediction_result.get(
                "out_of_distribution",
                False,
            )
        )

        # 分布外样本即使规则和文献完整，
        # 也不能获得中高可信度。
        if out_of_distribution:
            heuristic_score = min(
                heuristic_score,
                0.49,
            )

        heuristic_score = round(
            max(
                0.0,
                min(1.0, heuristic_score),
            ),
            4,
        )

        if heuristic_score >= 0.80:
            level = "high"
        elif heuristic_score >= 0.55:
            level = "medium"
        else:
            level = "low"

        return ConfidenceResult(
            heuristic_score=heuristic_score,
            level=level,
            prediction_reliability=round(
                prediction_reliability,
                4,
            ),
            mechanism_coverage=round(
                mechanism_coverage,
                4,
            ),
            rule_completeness=round(
                rule_completeness,
                4,
            ),
            logical_consistency=logical_consistency,
            covered_rule_ids=covered_rule_ids,
            uncovered_rule_ids=uncovered_rule_ids,
            reasons=reasons,
            limitations=limitations,
        )

    def _calculate_prediction_reliability(
        self,
        prediction_result: dict[str, Any],
        reasons: list[str],
    ) -> float:
        score = 1.0

        out_of_distribution = bool(
            prediction_result.get(
                "out_of_distribution",
                False,
            )
        )

        if out_of_distribution:
            score -= 0.50
            reasons.append(
                "输入被案例预测器标记为分布外样本。"
            )
        else:
            reasons.append(
                "输入位于案例预测器当前判定的历史分布范围内。"
            )

        missing_features = prediction_result.get(
            "missing_features",
            [],
        ) or []

        if missing_features:
            missing_penalty = min(
                0.30,
                0.05 * len(missing_features),
            )

            score -= missing_penalty

            reasons.append(
                f"案例预测缺少{len(missing_features)}个特征。"
            )
        else:
            reasons.append(
                "案例预测未报告缺失特征。"
            )

        neighbor_std = self._safe_float(
            prediction_result.get(
                "neighbor_feo_std"
            )
        )

        if neighbor_std is None:
            score -= 0.15
            reasons.append(
                "缺少邻居FeO离散程度，无法完整判断案例一致性。"
            )

        elif neighbor_std > 0.15:
            score -= 0.25
            reasons.append(
                f"邻居FeO标准差为{neighbor_std:.4f}，"
                "相似案例结果离散程度较高。"
            )

        elif neighbor_std > 0.08:
            score -= 0.10
            reasons.append(
                f"邻居FeO标准差为{neighbor_std:.4f}，"
                "相似案例结果存在一定离散性。"
            )

        else:
            reasons.append(
                f"邻居FeO标准差为{neighbor_std:.4f}，"
                "相似案例结果较集中。"
            )

        mean_distance = self._safe_float(
            prediction_result.get(
                "mean_neighbor_distance"
            )
        )

        if mean_distance is None:
            score -= 0.10
            reasons.append(
                "缺少平均邻居距离。"
            )
        else:
            reasons.append(
                f"平均邻居距离为{mean_distance:.4f}。"
            )

        return max(
            0.0,
            min(1.0, score),
        )

    def _calculate_mechanism_coverage(
        self,
        triggered_rule_ids: list[str],
        mechanism_results: list[dict[str, Any]],
        reasons: list[str],
    ) -> tuple[float, list[str], list[str]]:
        triggered = {
            str(rule_id).strip().upper()
            for rule_id in triggered_rule_ids
            if str(rule_id).strip()
        }

        if not triggered:
            reasons.append(
                "当前没有触发需要文献解释的异常规则。"
            )

            return 1.0, [], []

        covered: set[str] = set()

        for result in mechanism_results:
            rule_id = str(
                result.get("rule_id", "")
            ).strip().upper()

            retrieved_count = int(
                result.get(
                    "retrieved_count",
                    0,
                )
                or 0
            )

            evidences = result.get(
                "evidences",
                [],
            ) or []

            if (
                rule_id in triggered
                and retrieved_count > 0
                and len(evidences) > 0
            ):
                covered.add(rule_id)

        covered_rule_ids = sorted(covered)

        uncovered_rule_ids = sorted(
            triggered - covered
        )

        coverage = (
            len(covered_rule_ids)
            / len(triggered)
        )

        reasons.append(
            f"触发规则共{len(triggered)}条，"
            f"其中{len(covered_rule_ids)}条检索到文献证据。"
        )

        return (
            coverage,
            covered_rule_ids,
            uncovered_rule_ids,
        )

    def _calculate_rule_completeness(
        self,
        rule_results: list[dict[str, Any]],
        reasons: list[str],
    ) -> float:
        if not rule_results:
            reasons.append(
                "规则引擎没有返回检查结果。"
            )
            return 0.0

        unknown_count = 0

        for result in rule_results:
            status = str(
                result.get("status", "")
            ).strip().lower()

            if status in {
                "",
                "unknown",
                "indeterminate",
            }:
                unknown_count += 1

        completeness = (
            len(rule_results) - unknown_count
        ) / len(rule_results)

        reasons.append(
            f"规则检查共{len(rule_results)}条，"
            f"其中{unknown_count}条无法确定。"
        )

        return completeness

    def _determine_logical_consistency(
        self,
        triggered_rule_ids: list[str],
        covered_rule_ids: list[str],
        rule_results: list[dict[str, Any]],
    ) -> str:
        triggered = {
            str(rule_id).strip().upper()
            for rule_id in triggered_rule_ids
            if str(rule_id).strip()
        }

        covered = set(covered_rule_ids)

        if triggered:
            if covered == triggered:
                return (
                    "supported_by_retrieved_evidence"
                )

            if covered:
                return "partially_supported"

            return "insufficient_evidence"

        has_unknown = any(
            str(
                result.get("status", "")
            ).strip().lower()
            in {
                "",
                "unknown",
                "indeterminate",
            }
            for result in rule_results
        )

        if has_unknown:
            return "indeterminate"

        return "no_conflict_detected"

    @staticmethod
    def _safe_float(
        value: Any,
    ) -> float | None:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None

        if not math.isfinite(number):
            return None

        return number