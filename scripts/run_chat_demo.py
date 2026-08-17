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
    MODEL_FEATURE_COLUMNS,
    ROW_ID_COLUMN,
    TARGET_COLUMN,
    TEST_RATIO,
)
from graph.chat_builder import (  # noqa: E402
    create_chat_config,
    get_chat_graph,
)
from graph.chat_state import (  # noqa: E402
    chat_state_to_dict,
    create_follow_up_input,
    create_initial_chat_state,
)
from langchain_core.messages import (  # noqa: E402
    AIMessage,
)
from schemas.batch import SinterBatchInput  # noqa: E402
from scripts.run_agent_demo import (  # noqa: E402
    DATA_PATH,
    load_demo_dataframe,
    normalize_row_index,
)


OUTPUT_DIR = PROJECT_ROOT / "outputs"

EXIT_COMMANDS = {
    "exit",
    "quit",
    "q",
    "退出",
}


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "从历史数据测试区间选择一个批次，"
            "启动FeO烧结机理多轮问答Agent。"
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
        "--thread-id",
        type=str,
        default="",
        help=(
            "可选会话线程标识；为空时自动生成。"
        ),
    )

    parser.add_argument(
        "--first-question",
        type=str,
        default="",
        help=(
            "可选首轮问题；为空时进入交互输入。"
        ),
    )

    parser.add_argument(
        "--max-loop-count",
        type=int,
        default=8,
        help="每轮允许的最大模型—工具循环次数。",
    )

    return parser.parse_args()


def create_thread_id(
    requested_thread_id: str,
) -> str:
    """使用用户指定ID，或创建新的会话ID。"""

    normalized = str(
        requested_thread_id
    ).strip()

    if normalized:
        return normalized

    return "chat_" + datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )


def build_chat_batch(
    row: pd.Series,
) -> dict[str, Any]:
    """从历史记录构建问答图批次，排除真实FeO。"""

    batch_data: dict[str, Any] = {
        "batch_id": str(
            row[ROW_ID_COLUMN]
        )
    }

    for feature_name in MODEL_FEATURE_COLUMNS:
        batch_data[feature_name] = float(
            row[feature_name]
        )

    if TARGET_COLUMN in batch_data:
        raise RuntimeError(
            "真实FeO被错误写入问答图输入"
        )

    batch = SinterBatchInput.model_validate(
        batch_data
    )

    return batch.model_dump(
        exclude_none=True
    )


def invoke_chat_turn(
    graph: Any,
    config: Mapping[str, Any],
    user_message: str,
    first_turn: bool,
    batch_data: Mapping[str, Any] | None = None,
    max_loop_count: int = 8,
) -> dict[str, Any]:
    """创建本轮输入并调用问答图。"""

    if first_turn:
        if not batch_data:
            raise ValueError(
                "首轮问答缺少批次数据"
            )

        graph_input = create_initial_chat_state(
            user_message=user_message,
            batch_data=batch_data,
            max_loop_count=max_loop_count,
        )

    else:
        graph_input = create_follow_up_input(
            user_message=user_message
        )

    return graph.invoke(
        graph_input,
        config=dict(config),
    )

def get_latest_ai_text(
    state: Mapping[str, Any],
) -> str:
    """读取当前状态中最近一条模型回答。"""

    for message in reversed(
        list(state.get("messages", []))
    ):
        if not isinstance(message, AIMessage):
            continue

        content = message.content

        if isinstance(content, str):
            return content.strip()

        return json.dumps(
            content,
            ensure_ascii=False,
            default=str,
        )

    return ""


def get_new_list_items(
    state: Mapping[str, Any],
    field_name: str,
    previous_count: int,
) -> list[Any]:
    """从累积状态中提取本轮新增列表项。"""

    values = state.get(
        field_name,
        [],
    )

    if not isinstance(values, list):
        return []

    safe_start = max(
        0,
        min(previous_count, len(values)),
    )

    return values[safe_start:]


def print_turn_result(
    state: Mapping[str, Any],
    new_trace: list[Any],
    new_warnings: list[Any],
    new_errors: list[Any],
) -> None:
    """打印模型回答和本轮运行信息。"""

    answer = get_latest_ai_text(state)

    print("\nAgent：")

    print(
        answer
        if answer
        else "本轮没有生成文字回答。"
    )

    if new_trace:
        print("\n本轮工具调用：")

        for trace in new_trace:
            if isinstance(trace, Mapping):
                tool_name = trace.get(
                    "tool_name",
                    "unknown",
                )

                status = trace.get(
                    "status",
                    "unknown",
                )

                print(
                    f"- {tool_name} [{status}]"
                )
            else:
                print(f"- {trace}")

    if new_warnings:
        print("\n本轮警告：")

        for warning in new_warnings:
            print(f"- {warning}")

    if new_errors:
        print("\n本轮错误：")

        for error in new_errors:
            print(f"- {error}")


def save_chat_session(
    payload: Mapping[str, Any],
    output_directory: Path = OUTPUT_DIR,
) -> Path:
    """保存完整问答记录，使用时间戳避免覆盖。"""

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output_path = (
        output_directory
        / f"chat_session_{timestamp}.json"
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            dict(payload),
            file,
            ensure_ascii=False,
            indent=2,
            default=str,
        )

    return output_path


def main() -> None:
    args = parse_arguments()

    if args.max_loop_count < 1:
        raise ValueError(
            "max-loop-count必须大于或等于1"
        )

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

    batch_data = build_chat_batch(row)

    actual_feo = float(
        row[TARGET_COLUMN]
    )

    batch_id = str(
        row[ROW_ID_COLUMN]
    )

    event_time = row.get(
        "_event_time"
    )

    thread_id = create_thread_id(
        args.thread_id
    )

    config = create_chat_config(
        thread_id
    )

    graph = get_chat_graph()

    print("=" * 70)
    print("FeO烧结机理多轮问答Agent")
    print("=" * 70)
    print(f"数据文件：{DATA_PATH}")
    print(f"数据行索引：{actual_row_index}")

    print(
        "是否位于最后10%测试区间："
        f"{actual_row_index >= split_index}"
    )

    print(f"批次ID：{batch_id}")
    print(f"会话thread_id：{thread_id}")

    print(
        f"{TARGET_COLUMN}是否进入Agent输入："
        f"{TARGET_COLUMN in batch_data}"
    )

    print("输入exit、quit、q或退出可结束会话。")

    first_turn = True
    last_state: dict[str, Any] = {}
    turn_records: list[dict[str, Any]] = []
    session_error: str | None = None

    pending_question = str(
        args.first_question
    ).strip()

    try:
        while True:
            if pending_question:
                user_message = pending_question
                pending_question = ""

                print(
                    f"\n用户：{user_message}"
                )

            else:
                user_message = input(
                    "\n用户："
                ).strip()

            if user_message.casefold() in EXIT_COMMANDS:
                break

            if len(user_message) < 2:
                print("问题至少需要两个字符。")
                continue

            previous_trace_count = len(
                last_state.get(
                    "tool_trace",
                    [],
                )
            )

            previous_warning_count = len(
                last_state.get(
                    "warnings",
                    [],
                )
            )

            previous_error_count = len(
                last_state.get(
                    "errors",
                    [],
                )
            )

            result = invoke_chat_turn(
                graph=graph,
                config=config,
                user_message=user_message,
                first_turn=first_turn,
                batch_data=(
                    batch_data
                    if first_turn
                    else None
                ),

                max_loop_count=(
                    args.max_loop_count
                ),
            )

            first_turn = False
            last_state = result

            new_trace = get_new_list_items(
                state=result,
                field_name="tool_trace",
                previous_count=(
                    previous_trace_count
                ),
            )

            new_warnings = get_new_list_items(
                state=result,
                field_name="warnings",
                previous_count=(
                    previous_warning_count
                ),
            )

            new_errors = get_new_list_items(
                state=result,
                field_name="errors",
                previous_count=(
                    previous_error_count
                ),
            )

            print_turn_result(
                state=result,
                new_trace=new_trace,
                new_warnings=new_warnings,
                new_errors=new_errors,
            )

            turn_records.append(
                {
                    "turn_number": len(
                        turn_records
                    ) + 1,
                    "user_message": user_message,
                    "assistant_message": (
                        get_latest_ai_text(
                            result
                        )
                    ),
                    "status": result.get(
                        "status"
                    ),
                    "new_tool_trace": new_trace,
                    "new_warnings": new_warnings,
                    "new_errors": new_errors,
                }
            )

    except (EOFError, KeyboardInterrupt):
        print("\n会话输入已结束。")

    except Exception as exc:
        session_error = (
            f"{type(exc).__name__}: {exc}"
        )

        print("\n会话运行失败：")
        print(session_error)

    payload = {
        "session_metadata": {
            "thread_id": thread_id,
            "data_path": str(DATA_PATH),
            "row_index": actual_row_index,
            "split_index": split_index,
            "is_test_row": (
                actual_row_index >= split_index
            ),
            "batch_id": batch_id,
            "event_time": (
                event_time.isoformat()
                if hasattr(
                    event_time,
                    "isoformat",
                )
                else str(event_time)
            ),
            "target_excluded_from_input": (
                TARGET_COLUMN
                not in batch_data
            ),
            "max_loop_count": (
                args.max_loop_count
            ),
        },
        "evaluation_only": {
            "actual_feo": actual_feo,
            "note": (
                "真实FeO仅用于图外评价，"
                "未传入ChatState。"
            ),
        },
        "turn_records": turn_records,
        "chat_state": (
            chat_state_to_dict(
                last_state
            )
            if last_state
            else {}
        ),
        "session_error": session_error,
    }

    output_path = save_chat_session(
        payload
    )

    print("\n对话记录已保存：")
    print(output_path)


if __name__ == "__main__":
    main()