from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from config.features import (  # noqa: E402
    ROW_ID_COLUMN,
    TARGET_COLUMN,
    TEST_RATIO,
)
from graph.builder import run_feo_graph  # noqa: E402
from schemas.batch import (  # noqa: E402
    AgentRequest,
    SinterBatchInput,
)
from scripts.run_agent_demo import (  # noqa: E402
    DATA_PATH,
    load_demo_dataframe,
    to_json_safe,
)
from scripts.run_chat_demo import (  # noqa: E402
    build_chat_batch,
)
from services.rule_engine import RuleEngine  # noqa: E402


OUTPUT_DIR = PROJECT_ROOT / "outputs"

TARGET_RULE_IDS = {
    "M001",
    "M003",
    "M004",
    "M005",
}

TRIGGERED_STATUSES = {
    "warning",
    "critical",
    "abnormal",
    "risk",
    "triggered",
    "alert",
}


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "在最后10%测试区间筛选异常批次，"
            "验收规则触发、RAG来源和最终报告引用。"
        )
    )

    parser.add_argument(
        "--rule-id",
        type=str,
        default="M003",
        choices=sorted(TARGET_RULE_IDS),
        help="优先验收的异常规则，默认M003。",
    )

    parser.add_argument(
        "--candidate-number",
        type=int,
        default=0,
        help=(
            "符合目标规则的真实候选序号，"
            "默认选择第0条。"
        ),
    )

    parser.add_argument(
        "--no-synthetic-fallback",
        action="store_true",
        help=(
            "找不到真实异常样本时直接报错，"
            "不创建合成验收样本。"
        ),
    )

    return parser.parse_args()


def extract_triggered_rule_ids(
    rule_results: list[Any],
) -> list[str]:
    """从规则结果中提取实际触发的规则编号。"""

    triggered: list[str] = []

    for result in rule_results:
        if hasattr(result, "model_dump"):
            item = result.model_dump()

        elif isinstance(result, Mapping):
            item = dict(result)

        else:
            continue

        status = str(
            item.get("status", "")
        ).strip().lower()

        rule_id = str(
            item.get("rule_id", "")
        ).strip().upper()

        if (
            status in TRIGGERED_STATUSES
            and rule_id
        ):
            triggered.append(rule_id)

    return list(
        dict.fromkeys(triggered)
    )


def evaluate_batch_rules(
    batch_data: Mapping[str, Any],
    rule_engine: RuleEngine,
) -> tuple[list[str], list[dict[str, Any]]]:
    """执行规则检查并转换成普通字典。"""

    batch = SinterBatchInput.model_validate(
        dict(batch_data)
    )

    raw_results = rule_engine.evaluate(
        batch
    )

    plain_results = [
        result.model_dump()
        if hasattr(result, "model_dump")
        else dict(result)
        for result in raw_results
    ]

    return (
        extract_triggered_rule_ids(
            plain_results
        ),
        plain_results,
    )


def scan_real_abnormal_cases(
    dataframe: pd.DataFrame,
    target_rule_id: str,
    rule_engine: RuleEngine | None = None,
) -> list[dict[str, Any]]:
    """扫描最后10%测试区间中的真实异常样本。"""

    normalized_rule_id = str(
        target_rule_id
    ).strip().upper()

    if normalized_rule_id not in TARGET_RULE_IDS:
        raise ValueError(
            "target_rule_id必须是"
            "M001、M003、M004或M005"
        )

    engine = rule_engine or RuleEngine()

    split_index = int(
        len(dataframe)
        * (1.0 - TEST_RATIO)
    )

    candidates: list[dict[str, Any]] = []

    for row_index in range(
        split_index,
        len(dataframe),
    ):
        row = dataframe.iloc[row_index]

        batch_data = build_chat_batch(
            row
        )

        triggered_rule_ids, rule_results = (
            evaluate_batch_rules(
                batch_data=batch_data,
                rule_engine=engine,
            )
        )

        if normalized_rule_id not in (
            triggered_rule_ids
        ):
            continue

        candidates.append(
            {
                "source_type": (
                    "real_test_sample"
                ),
                "row_index": row_index,
                "batch_id": str(
                    row[ROW_ID_COLUMN]
                ),
                "batch_data": batch_data,
                "actual_feo": float(
                    row[TARGET_COLUMN]
                ),
                "triggered_rule_ids": (
                    triggered_rule_ids
                ),
                "rule_results": rule_results,
            }
        )

    return candidates


def build_synthetic_abnormal_case(
    base_row: pd.Series,
    target_rule_id: str,
    rule_engine: RuleEngine | None = None,
) -> dict[str, Any]:
    """从真实记录派生并明确标记合成异常样本。"""

    normalized_rule_id = str(
        target_rule_id
    ).strip().upper()

    if normalized_rule_id not in TARGET_RULE_IDS:
        raise ValueError(
            "target_rule_id必须是"
            "M001、M003、M004或M005"
        )

    batch_data = build_chat_batch(
        base_row
    )

    original_batch_id = str(
        base_row[ROW_ID_COLUMN]
    )

    batch_data["batch_id"] = (
        f"synthetic_{normalized_rule_id}_from_"
        f"{original_batch_id}"
    )

    if normalized_rule_id == "M001":
        batch_data.update(
            {
                "hun1_water": 9.0,
                "hun2_water": 8.0,
                "shengshihui": 0.070,
            }
        )

    elif normalized_rule_id == "M003":
        batch_data["jiaofen"] = 0.050

        batch_data[
            "temp_24_bellow_sul"
        ] = 700.0

    elif normalized_rule_id == "M004":
        batch_data.update(
            {
                "pressure_flue_sul": -25.0,
                "pressure_flue_nor": -10.0,
            }
        )

        for box in range(20, 25):
            batch_data[
                f"temp_{box}_bellow_sul"
            ] = 700.0

            batch_data[
                f"temp_{box}_bellow_nor"
            ] = 400.0

    elif normalized_rule_id == "M005":
        batch_data.update(
            {
                "fankuang": 0.300,
                "jiaofen": 0.050,
            }
        )

    engine = rule_engine or RuleEngine()

    triggered_rule_ids, rule_results = (
        evaluate_batch_rules(
            batch_data=batch_data,
            rule_engine=engine,
        )
    )

    if normalized_rule_id not in (
        triggered_rule_ids
    ):
        raise RuntimeError(
            "合成样本未触发目标规则："
            f"{normalized_rule_id}"
        )

    return {
        "source_type": (
            "synthetic_from_real_sample"
        ),
        "row_index": None,
        "base_batch_id": original_batch_id,
        "batch_id": batch_data["batch_id"],
        "batch_data": batch_data,
        "actual_feo": None,
        "triggered_rule_ids": (
            triggered_rule_ids
        ),
        "rule_results": rule_results,
        "synthetic_notice": (
            "该批次由真实记录修改指定变量得到，"
            "仅用于代码与RAG路径验收，"
            "不代表真实生产异常。"
        ),
    }


def select_acceptance_case(
    dataframe: pd.DataFrame,
    target_rule_id: str,
    candidate_number: int = 0,
    allow_synthetic_fallback: bool = True,
    rule_engine: RuleEngine | None = None,
) -> tuple[dict[str, Any], int]:
    """优先选择真实异常样本。"""

    if candidate_number < 0:
        raise ValueError(
            "candidate_number不能小于0"
        )

    engine = rule_engine or RuleEngine()

    candidates = scan_real_abnormal_cases(
        dataframe=dataframe,
        target_rule_id=target_rule_id,
        rule_engine=engine,
    )

    if candidates:
        if candidate_number >= len(candidates):
            raise IndexError(
                "candidate-number超出范围；"
                f"当前共有{len(candidates)}条真实候选。"
            )

        return (
            candidates[candidate_number],
            len(candidates),
        )

    if not allow_synthetic_fallback:
        raise RuntimeError(
            "最后10%测试区间没有触发目标规则的"
            "真实样本"
        )

    synthetic_case = (
        build_synthetic_abnormal_case(
            base_row=dataframe.iloc[-1],
            target_rule_id=target_rule_id,
            rule_engine=engine,
        )
    )

    return synthetic_case, 0


def extract_evidence_sources(
    mechanism_results: list[Any],
) -> list[dict[str, Any]]:
    """提取RAG证据的规则、来源和页码。"""

    sources: list[dict[str, Any]] = []

    for result in mechanism_results:
        if not isinstance(result, Mapping):
            continue

        rule_id = str(
            result.get("rule_id", "")
        ).strip().upper()

        evidences = result.get(
            "evidences",
            [],
        ) or []

        for evidence in evidences:
            if not isinstance(
                evidence,
                Mapping,
            ):
                continue

            sources.append(
                {
                    "rule_id": rule_id,
                    "source_id": evidence.get(
                        "source_id"
                    ),
                    "source_title": evidence.get(
                        "source_title"
                    ),
                    "page": evidence.get(
                        "page"
                    ),
                    "distance": evidence.get(
                        "distance"
                    ),
                    "has_content": bool(
                        str(
                            evidence.get(
                                "content",
                                "",
                            )
                        ).strip()
                    ),
                }
            )

    return sources


def build_acceptance_checks(
    result: Mapping[str, Any],
    target_rule_id: str,
) -> dict[str, Any]:
    """检查规则、检索、来源和最终回答引用。"""

    normalized_rule_id = str(
        target_rule_id
    ).strip().upper()

    triggered_rule_ids = [
        str(rule_id).strip().upper()
        for rule_id in result.get(
            "triggered_rule_ids",
            [],
        )
    ]

    mechanism_results = result.get(
        "mechanism_results",
        [],
    )

    if not isinstance(
        mechanism_results,
        list,
    ):
        mechanism_results = []

    evidence_sources = (
        extract_evidence_sources(
            mechanism_results
        )
    )

    covered_rule_ids = {
        source["rule_id"]
        for source in evidence_sources
        if source["has_content"]
        and source.get("source_id")
        not in {None, "", "unknown"}
    }

    final_answer = str(
        result.get(
            "final_answer",
            "",
        )
    )

    cited_sources: list[
        dict[str, Any]
    ] = []

    for source in evidence_sources:
        source_id = str(
            source.get("source_id") or ""
        ).strip()

        source_title = str(
            source.get("source_title") or ""
        ).strip()

        if (
            source_id
            and source_id in final_answer
        ) or (
            source_title
            and source_title in final_answer
        ):
            cited_sources.append(
                source
            )

    cited_rule_ids = {
        source["rule_id"]
        for source in cited_sources
    }

    checks = {
        "graph_completed": (
            result.get("status")
            == "completed"
        ),
        "target_rule_triggered": (
            normalized_rule_id
            in triggered_rule_ids
        ),
        "rag_node_completed": (
            "mechanism_retrieval_completed"
            in result.get(
                "execution_trace",
                [],
            )
        ),
        "target_rule_has_evidence": (
            normalized_rule_id
            in covered_rule_ids
        ),
        "sources_are_traceable": bool(
            evidence_sources
        ) and all(
            source["has_content"]
            and source.get("source_id")
            not in {
                None,
                "",
                "unknown",
            }
            for source in evidence_sources
        ),
        "final_answer_cites_source": (
            normalized_rule_id
            in cited_rule_ids
        ),
        "no_graph_errors": not bool(
            result.get(
                "errors",
                [],
            )
        ),
    }

    return {
        "passed": all(
            checks.values()
        ),
        "checks": checks,
        "triggered_rule_ids": (
            triggered_rule_ids
        ),
        "evidence_sources": (
            evidence_sources
        ),
        "cited_sources": cited_sources,
    }


def save_acceptance_result(
    payload: Mapping[str, Any],
    output_directory: Path = OUTPUT_DIR,
) -> Path:
    """保存异常规则与RAG验收结果。"""

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output_path = (
        output_directory
        / (
            "abnormal_rag_acceptance_"
            f"{timestamp}.json"
        )
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            to_json_safe(
                dict(payload)
            ),
            file,
            ensure_ascii=False,
            indent=2,
        )

    return output_path


def main() -> None:
    args = parse_arguments()
    dataframe = load_demo_dataframe()
    rule_engine = RuleEngine()

    selected_case, real_candidate_count = (
        select_acceptance_case(
            dataframe=dataframe,
            target_rule_id=args.rule_id,
            candidate_number=(
                args.candidate_number
            ),
            allow_synthetic_fallback=(
                not args.no_synthetic_fallback
            ),
            rule_engine=rule_engine,
        )
    )

    batch_data = selected_case[
        "batch_data"
    ]

    if TARGET_COLUMN in batch_data:
        raise RuntimeError(
            "真实FeO被错误写入Agent输入"
        )

    user_query = (
        "请对当前异常批次执行完整分析，"
        "解释已触发规则的烧结机理，"
        "并在机理结论后标注文献标题或"
        "source_id及页码。"
    )

    request = AgentRequest(
        user_query=user_query,
        batch_data=batch_data,
    )

    request_id = (
        f"rag_acceptance_{args.rule_id}_"
        + datetime.now().strftime(
            "%Y%m%d%H%M%S"
        )
    )

    print("=" * 70)
    print("FeO异常规则与RAG真实验收")
    print("=" * 70)
    print(f"目标规则：{args.rule_id}")

    print(
        "真实候选数量："
        f"{real_candidate_count}"
    )

    print(
        "样本类型："
        f"{selected_case['source_type']}"
    )

    print(
        "批次ID："
        f"{selected_case['batch_id']}"
    )

    print(
        "预检查触发规则："
        f"{selected_case['triggered_rule_ids']}"
    )

    print(
        f"{TARGET_COLUMN}是否进入Agent输入："
        f"{TARGET_COLUMN in batch_data}"
    )

    if selected_case.get(
        "synthetic_notice"
    ):
        print("\n合成样本声明：")

        print(
            selected_case[
                "synthetic_notice"
            ]
        )

    result = run_feo_graph(
        request=request,
        request_id=request_id,
    )

    acceptance = build_acceptance_checks(
        result=result,
        target_rule_id=args.rule_id,
    )

    payload = {
        "acceptance_metadata": {
            "request_id": request_id,
            "target_rule_id": (
                args.rule_id
            ),
            "data_path": str(DATA_PATH),
            "source_type": (
                selected_case[
                    "source_type"
                ]
            ),
            "real_candidate_count": (
                real_candidate_count
            ),
            "row_index": selected_case.get(
                "row_index"
            ),
            "batch_id": selected_case[
                "batch_id"
            ],
            "target_excluded_from_input": (
                TARGET_COLUMN
                not in batch_data
            ),
            "synthetic_notice": (
                selected_case.get(
                    "synthetic_notice"
                )
            ),
        },
        "evaluation_only": {
            "actual_feo": selected_case.get(
                "actual_feo"
            )
        },
        "agent_input": {
            "user_query": user_query,
            "batch_data": batch_data,
        },
        "precheck": {
            "triggered_rule_ids": (
                selected_case[
                    "triggered_rule_ids"
                ]
            ),
            "rule_results": selected_case[
                "rule_results"
            ],
        },
        "agent_result": result,
        "acceptance": acceptance,
    }

    output_path = save_acceptance_result(
        payload
    )

    print("\n" + "=" * 70)
    print("验收检查")
    print("=" * 70)

    for name, passed in acceptance[
        "checks"
    ].items():
        print(
            f"{name}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    print("\n检索来源：")

    for source in acceptance[
        "evidence_sources"
    ]:
        print(
            "- "
            f"{source['rule_id']} | "
            f"{source['source_id']} | "
            f"{source['source_title']} | "
            f"page={source['page']}"
        )

    print("\nDeepSeek最终报告：")

    print(
        result.get(
            "final_answer",
            "",
        )
    )

    print("\n结果已保存：")
    print(output_path)

    if not acceptance["passed"]:
        raise RuntimeError(
            "异常规则与RAG验收未全部通过，"
            "请检查上述FAIL项和保存的JSON。"
        )


if __name__ == "__main__":
    main()