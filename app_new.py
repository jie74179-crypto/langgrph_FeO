from __future__ import annotations

import json
from datetime import datetime
from io import BytesIO
from typing import Any

import pandas as pd
import streamlit as st

from app_helpers import (
    build_download_payload,
    create_page_session,
    extract_evidence_sources,
    get_latest_ai_text,
    get_new_items,
    payload_to_json_bytes,
)
from config.features import (
    MODEL_FEATURE_COLUMNS,
    ROW_ID_COLUMN,
    TARGET_COLUMN,
    TEST_RATIO,
)
from graph.chat_builder import (
    create_chat_config,
    get_chat_graph,
)
from graph.chat_state import (
    create_follow_up_input,
    create_initial_chat_state,
)
from schemas.batch import SinterBatchInput
from scripts.run_agent_demo import load_demo_dataframe


st.set_page_config(
    page_title="FeO烧结机理问答Agent",
    page_icon="🔬",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def load_page_dataframe():
    """读取并缓存历史案例数据。"""

    return load_demo_dataframe()


@st.cache_resource(show_spinner=False)
def load_chat_graph():
    """在Streamlit进程中复用问答图和MemorySaver。"""

    return get_chat_graph()


def new_thread_id() -> str:
    """生成新的LangGraph会话编号。"""

    return (
        "web_"
        + datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )
    )


def initialize_state() -> None:
    """初始化Streamlit会话状态。"""

    st.session_state.setdefault(
        "page_session",
        None,
    )
    st.session_state.setdefault(
        "pending_question",
        "",
    )


def clear_active_session() -> None:
    """
    清除当前批次及其页面聊天记录。

    切换数据来源时调用，避免新批次继续显示
    前一个批次的聊天内容。
    """

    st.session_state.page_session = None
    st.session_state.pending_question = ""


def validate_batch_mapping(
    raw_data: dict[str, Any],
) -> dict[str, Any]:
    """
    校验页面、CSV或聊天框提交的新批次。

    新批次必须包含批次编号和全部模型特征，
    同时不得包含真实FeO目标值。
    """

    if TARGET_COLUMN in raw_data:
        raise ValueError(
            f"新增批次不能包含{TARGET_COLUMN}，"
            "真实FeO不能作为Agent输入"
        )

    batch_id = str(
        raw_data.get("batch_id")
        or raw_data.get(ROW_ID_COLUMN)
        or ""
    ).strip()

    if not batch_id:
        raise ValueError(
            "新增批次必须提供batch_id或Frame_index"
        )

    missing_features = [
        feature_name
        for feature_name in MODEL_FEATURE_COLUMNS
        if (
            feature_name not in raw_data
            or raw_data[feature_name] is None
            or str(
                raw_data[feature_name]
            ).strip() == ""
        )
    ]

    if missing_features:
        raise ValueError(
            "新增批次缺少KNN所需字段或数值："
            f"{missing_features}"
        )

    batch_data: dict[str, Any] = {
        "batch_id": batch_id,
    }

    for feature_name in MODEL_FEATURE_COLUMNS:
        try:
            batch_data[feature_name] = float(
                raw_data[feature_name]
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"字段{feature_name}必须是有效数值"
            ) from exc

    validated_batch = (
        SinterBatchInput.model_validate(
            batch_data
        )
    )

    normalized_batch = validated_batch.model_dump(
        exclude_none=True
    )

    if TARGET_COLUMN in normalized_batch:
        raise RuntimeError(
            "真实FeO被错误写入新增批次输入"
        )

    return normalized_batch


def build_new_batch_template() -> bytes:
    """生成新增批次CSV模板。"""

    template: dict[str, Any] = {
        "batch_id": "new_batch_001",
    }

    for feature_name in MODEL_FEATURE_COLUMNS:
        template[feature_name] = None

    dataframe = pd.DataFrame([template])

    return dataframe.to_csv(
        index=False,
    ).encode("utf-8-sig")


def read_uploaded_dataframe(
    uploaded_file,
) -> pd.DataFrame:
    """
    读取用户上传的CSV。

    上传的数据只进入当前网页会话，
    不会写入historical_cases.csv。
    """

    if uploaded_file is None:
        raise ValueError(
            "请先上传新增批次CSV"
        )

    dataframe = pd.read_csv(
        BytesIO(
            uploaded_file.getvalue()
        ),
        encoding="utf-8-sig",
        low_memory=False,
    )

    if dataframe.empty:
        raise ValueError(
            "上传的CSV没有数据行"
        )

    return dataframe


def build_uploaded_batch(
    row: pd.Series,
) -> dict[str, Any]:
    """将CSV中的一行转换为批次输入。"""

    raw_data = {
        str(key): value
        for key, value in row.to_dict().items()
        if not pd.isna(value)
    }

    return validate_batch_mapping(
        raw_data
    )


def create_new_page_session(
    batch_data: dict[str, Any],
    source_type: str,
    max_loop_count: int,
    row_index: int = 0,
) -> dict[str, Any]:
    """
    为一个批次创建全新的页面会话。

    每次调用都会生成新的thread_id，
    且不会复制旧批次的聊天记录。
    """

    return {
        "thread_id": new_thread_id(),
        "source_type": source_type,
        "row_index": int(row_index),
        "batch_id": str(
            batch_data["batch_id"]
        ),
        "batch_data": batch_data,
        "actual_feo": None,
        "max_loop_count": int(
            max_loop_count
        ),
        "first_turn": True,
        "last_state": {},
        "turn_records": [],
    }


def parse_batch_text(
    text: str,
) -> dict[str, Any]:
    """
    解析聊天框中的新批次数据。

    支持完整JSON，以及逐行字段=数值或字段:数值。
    """

    cleaned = str(text).strip()

    # 允许用户粘贴Markdown代码块
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()

        if (
            lines
            and lines[0].startswith("```")
        ):
            lines = lines[1:]

        if (
            lines
            and lines[-1].strip() == "```"
        ):
            lines = lines[:-1]

        cleaned = "\n".join(lines).strip()

    if not cleaned:
        raise ValueError(
            "没有检测到批次数据"
        )

    # JSON格式
    if cleaned.startswith("{"):
        parsed = json.loads(cleaned)

        if not isinstance(parsed, dict):
            raise ValueError(
                "JSON根节点必须是对象"
            )

        return parsed

    # 逐行字段格式
    parsed: dict[str, Any] = {}

    for line_number, line in enumerate(
        cleaned.splitlines(),
        start=1,
    ):
        current = line.strip().rstrip(",")

        if not current:
            continue

        if "=" in current:
            key, value = current.split(
                "=",
                1,
            )
        elif ":" in current:
            key, value = current.split(
                ":",
                1,
            )
        else:
            raise ValueError(
                f"第{line_number}行缺少=或:分隔符"
            )

        normalized_key = (
            key.strip().strip("\"'")
        )
        normalized_value = (
            value.strip().strip("\"'")
        )

        if not normalized_key:
            raise ValueError(
                f"第{line_number}行字段名为空"
            )

        parsed[normalized_key] = (
            normalized_value
        )

    if not parsed:
        raise ValueError(
            "没有解析到有效字段"
        )

    return parsed


def render_tool_trace(
    trace: list[Any],
) -> None:
    """显示当前问答轮次的工具调用记录。"""

    if not trace:
        return

    with st.expander(
        "本轮工具调用",
        expanded=False,
    ):
        for item in trace:
            if isinstance(item, dict):
                tool_name = item.get(
                    "tool_name",
                    "unknown",
                )
                status = item.get(
                    "status",
                    "unknown",
                )

                st.write(
                    f"- `{tool_name}` · {status}"
                )
            else:
                st.write(f"- {item}")


def render_sources(
    sources: list[dict[str, Any]],
) -> None:
    """显示RAG返回的文献证据。"""

    if not sources:
        st.info(
            "当前会话尚未产生机理文献证据。"
        )
        return

    for index, source in enumerate(
        sources,
        start=1,
    ):
        title = (
            source.get("source_title")
            or "未知标题"
        )
        source_id = (
            source.get("source_id")
            or "unknown"
        )
        rule_id = (
            source.get("rule_id")
            or "未指定规则"
        )
        page = source.get("page")
        distance = source.get("distance")

        label = (
            f"{index}. {rule_id} · "
            f"{title} · {source_id}"
        )

        with st.expander(
            label,
            expanded=False,
        ):
            st.write(
                "页码：",
                (
                    page
                    if page is not None
                    else "未提供"
                ),
            )

            st.write(
                "向量距离：",
                (
                    f"{float(distance):.4f}"
                    if distance is not None
                    else "未提供"
                ),
            )

            content = str(
                source.get("content", "")
            ).strip()

            st.write(
                content
                if content
                else "没有返回文献正文。"
            )


def render_direct_batch_form(
    dataframe: pd.DataFrame,
    max_loop_count: int,
) -> None:
    """在主页面直接填写一个新增批次。"""

    st.subheader("页面填写新增批次")

    st.caption(
        "输入框默认值采用历史数据中位数，"
        "仅用于提供可编辑起点。"
        "提交前需要替换为新批次的实际测量值。"
    )

    median_values = dataframe[
        list(MODEL_FEATURE_COLUMNS)
    ].median(numeric_only=True)

    with st.form(
        "direct_batch_form"
    ):
        batch_id = st.text_input(
            "批次编号",
            value=(
                "new_batch_"
                + datetime.now().strftime(
                    "%Y%m%d_%H%M%S"
                )
            ),
        )

        entered_values: dict[str, Any] = {
            "batch_id": batch_id,
        }

        feature_groups = {
            "环冷与南侧风箱温度": [
                "temp_huan1",
                *[
                    f"temp_{box}#bellow_sul"
                    for box in range(20, 25)
                ],
            ],
            "北侧风箱温度": [
                f"temp_{box}#bellow_nor"
                for box in range(20, 25)
            ],
            "风机、烟道和烧结机参数": [
                "prequency_fan_2",
                "prequency_fan_1",
                "pressure_flue_sul",
                "pressure_flue_nor",
                "temp_flue_sul",
                "temp_flue_nor",
                "v_shaojie",
                "thickness",
            ],
            "水分与配料参数": [
                "hun2_water",
                "hun2_waterq",
                "hun1_water",
                "zhonghe",
                "jiaofen",
                "shengshihui",
                "fankuang",
                "qingshao",
            ],
        }

        for (
            group_name,
            feature_names,
        ) in feature_groups.items():
            st.markdown(
                f"#### {group_name}"
            )

            columns = st.columns(3)

            for (
                position,
                feature_name,
            ) in enumerate(feature_names):
                default_value = float(
                    median_values.get(
                        feature_name,
                        0.0,
                    )
                )

                with columns[
                    position % 3
                ]:
                    entered_values[
                        feature_name
                    ] = st.number_input(
                        feature_name,
                        value=default_value,
                        format="%.8f",
                        key=(
                            "direct_"
                            f"{feature_name}"
                        ),
                    )

        confirmed = st.checkbox(
            "我确认以上数值属于待分析的新批次。"
        )

        submitted = (
            st.form_submit_button(
                "校验数据并创建新会话",
                type="primary",
                use_container_width=True,
            )
        )

    if not submitted:
        return

    if not confirmed:
        st.error(
            "请先确认批次数据"
        )
        return

    try:
        batch_data = (
            validate_batch_mapping(
                entered_values
            )
        )

        st.session_state.page_session = (
            create_new_page_session(
                batch_data=batch_data,
                source_type=(
                    "direct_form_new_batch"
                ),
                max_loop_count=(
                    max_loop_count
                ),
            )
        )

        st.rerun()

    except Exception as exc:
        st.error(
            "新增批次校验失败："
            f"{type(exc).__name__}: {exc}"
        )


def render_chat_batch_intake(
    max_loop_count: int,
) -> None:
    """通过聊天输入框接收结构化批次数据。"""

    st.subheader(
        "在聊天框中输入新增批次"
    )

    st.info(
        "请粘贴完整JSON，或者逐行输入"
        "“字段=数值”。该入口要求提供"
        "全部模型特征。"
    )

    with st.expander(
        "查看输入格式",
        expanded=False,
    ):
        st.markdown(
            "可以使用下面这种逐行格式："
        )

        st.code(
            "batch_id=new_batch_001\n"
            "temp_huan1=345.4\n"
            "temp_20#bellow_sul=410.5\n"
            "temp_21#bellow_sul=420.1\n"
            "temp_22#bellow_sul=430.2\n"
            "temp_23#bellow_sul=438.3\n"
            "temp_24#bellow_sul=444.0\n"
            "……其余特征继续逐行填写……\n"
            "jiaofen=0.0368\n"
            "shengshihui=0.0624\n"
            "fankuang=0.2475",
            language="text",
        )

        st.markdown(
            "当前模型要求的全部字段："
        )

        st.code(
            "\n".join(
                [
                    "batch_id",
                    *MODEL_FEATURE_COLUMNS,
                ]
            ),
            language="text",
        )

    with st.chat_message(
        "assistant"
    ):
        st.markdown(
            "请发送新批次数据。数据校验成功后，"
            "系统会为该批次创建独立会话，"
            "随后可以进行预测、规则检查和完整分析。"
        )

    batch_text = st.chat_input(
        "粘贴新批次JSON或逐行字段=数值"
    )

    if not batch_text:
        return

    with st.chat_message("user"):
        st.code(
            batch_text,
            language="text",
        )

    try:
        raw_data = parse_batch_text(
            batch_text
        )

        batch_data = (
            validate_batch_mapping(
                raw_data
            )
        )

        st.session_state.page_session = (
            create_new_page_session(
                batch_data=batch_data,
                source_type=(
                    "chat_text_new_batch"
                ),
                max_loop_count=(
                    max_loop_count
                ),
            )
        )

        st.rerun()

    except Exception as exc:
        st.error(
            "聊天数据校验失败："
            f"{type(exc).__name__}: {exc}"
        )


def render_sidebar(
    dataframe: pd.DataFrame,
) -> tuple[str, int]:
    """显示批次选择和会话控制侧栏。"""

    st.sidebar.header(
        "批次与会话"
    )

    row_count = len(dataframe)

    split_index = int(
        row_count
        * (1.0 - TEST_RATIO)
    )

    source_mode = st.sidebar.radio(
        "批次数据来源",
        options=[
            "历史数据",
            "页面填写新批次",
            "上传新增批次",
            "聊天输入新批次",
        ],
        key="batch_source_mode",

        # 切换来源时清空旧批次会话
        on_change=clear_active_session,
    )

    max_loop_count = (
        st.sidebar.number_input(
            "每轮最大工具循环数",
            min_value=1,
            max_value=20,
            value=8,
            step=1,
        )
    )

    if source_mode == "历史数据":
        selected_index = (
            st.sidebar.number_input(
                "历史数据行索引",
                min_value=0,
                max_value=row_count - 1,
                value=row_count - 1,
                step=1,
            )
        )

        selected_row = dataframe.iloc[
            int(selected_index)
        ]

        st.sidebar.write(
            "数据分区：",
            (
                "最后10%测试区间"
                if int(selected_index)
                >= split_index
                else "前90%训练区间"
            ),
        )

        if st.sidebar.button(
            "加载历史批次并新建会话",
            type="primary",
            use_container_width=True,
        ):
            page_session = (
                create_page_session(
                    row=selected_row,
                    row_index=int(
                        selected_index
                    ),
                    thread_id=(
                        new_thread_id()
                    ),
                    max_loop_count=int(
                        max_loop_count
                    ),
                )
            )

            page_session[
                "source_type"
            ] = "historical_case"

            # create_page_session应当已经
            # 创建空turn_records，这里再次明确重置
            page_session[
                "turn_records"
            ] = []

            page_session[
                "last_state"
            ] = {}

            page_session[
                "first_turn"
            ] = True

            st.session_state.page_session = (
                page_session
            )

            st.rerun()

    elif source_mode == (
        "上传新增批次"
    ):
        st.sidebar.download_button(
            "下载新增批次CSV模板",
            data=build_new_batch_template(),
            file_name=(
                "new_feo_batch_template.csv"
            ),
            mime="text/csv",
            use_container_width=True,
        )

        uploaded_file = (
            st.sidebar.file_uploader(
                "上传新增批次CSV",
                type=["csv"],
                accept_multiple_files=False,
            )
        )

        uploaded_dataframe = None

        if uploaded_file is not None:
            try:
                uploaded_dataframe = (
                    read_uploaded_dataframe(
                        uploaded_file
                    )
                )

                st.sidebar.success(
                    "CSV读取成功："
                    f"{len(uploaded_dataframe)}行"
                )

                st.sidebar.dataframe(
                    uploaded_dataframe.head(5),
                    use_container_width=True,
                )

            except Exception as exc:
                st.sidebar.error(
                    "CSV读取失败："
                    f"{type(exc).__name__}: {exc}"
                )

        if (
            uploaded_dataframe
            is not None
        ):
            uploaded_row_index = (
                st.sidebar.number_input(
                    "选择上传文件中的行",
                    min_value=0,
                    max_value=(
                        len(
                            uploaded_dataframe
                        )
                        - 1
                    ),
                    value=0,
                    step=1,
                )
            )

            if st.sidebar.button(
                "校验新增批次并新建会话",
                type="primary",
                use_container_width=True,
            ):
                try:
                    selected_uploaded_row = (
                        uploaded_dataframe.iloc[
                            int(
                                uploaded_row_index
                            )
                        ]
                    )

                    batch_data = (
                        build_uploaded_batch(
                            selected_uploaded_row
                        )
                    )

                    st.session_state.page_session = (
                        create_new_page_session(
                            batch_data=(
                                batch_data
                            ),
                            source_type=(
                                "uploaded_new_batch"
                            ),
                            max_loop_count=int(
                                max_loop_count
                            ),
                            row_index=int(
                                uploaded_row_index
                            ),
                        )
                    )

                    st.rerun()

                except Exception as exc:
                    st.sidebar.error(
                        "新增批次校验失败："
                        f"{type(exc).__name__}: "
                        f"{exc}"
                    )

    else:
        st.sidebar.info(
            "请在主页面填写或粘贴"
            "新批次数据。"
        )

    page_session = (
        st.session_state.page_session
    )

    if page_session:
        st.sidebar.divider()
        st.sidebar.caption(
            "当前会话"
        )

        st.sidebar.code(
            page_session["thread_id"],
            language=None,
        )

        st.sidebar.write(
            "批次ID：",
            page_session["batch_id"],
        )

        st.sidebar.write(
            "数据来源：",
            page_session.get(
                "source_type",
                "unknown",
            ),
        )

        if (
            page_session.get(
                "source_type"
            )
            == "historical_case"
        ):
            st.sidebar.write(
                "历史数据行索引：",
                page_session["row_index"],
            )

        st.sidebar.write(
            f"{TARGET_COLUMN}进入Agent输入：",
            (
                TARGET_COLUMN
                in page_session[
                    "batch_data"
                ]
            ),
        )

        st.sidebar.write(
            "真实FeO（仅评价）：",
            (
                page_session[
                    "actual_feo"
                ]
                if page_session[
                    "actual_feo"
                ]
                is not None
                else "新增批次未提供"
            ),
        )

        payload = (
            build_download_payload(
                page_session
            )
        )

        st.sidebar.download_button(
            "下载会话JSON",
            data=payload_to_json_bytes(
                payload
            ),
            file_name=(
                "feo_chat_"
                f"{page_session['thread_id']}"
                ".json"
            ),
            mime="application/json",
            use_container_width=True,
        )

        if st.sidebar.button(
            "结束当前会话",
            use_container_width=True,
        ):
            clear_active_session()
            st.rerun()

    return (
        source_mode,
        int(max_loop_count),
    )


def render_conversation(
    page_session: dict[str, Any],
) -> None:
    """显示当前批次的对话记录。"""

    if not page_session[
        "turn_records"
    ]:
        st.info(
            "批次已加载，这是一个新的空白会话。"
            "可以询问FeO预测、规则状态、"
            "机理证据、可信度或完整分析。"
        )

    for turn in page_session[
        "turn_records"
    ]:
        with st.chat_message("user"):
            st.markdown(
                turn["user_message"]
            )

        with st.chat_message(
            "assistant"
        ):
            st.markdown(
                turn["assistant_message"]
            )

            render_tool_trace(
                turn.get(
                    "new_tool_trace",
                    [],
                )
            )

            for warning in turn.get(
                "new_warnings",
                [],
            ):
                st.warning(warning)

            for error in turn.get(
                "new_errors",
                [],
            ):
                st.error(error)


def run_question(
    user_message: str,
) -> None:
    """向当前批次对应的LangGraph会话提问。"""

    page_session = (
        st.session_state.page_session
    )

    if not page_session:
        st.error(
            "请先加载批次并创建会话。"
        )
        return

    graph = load_chat_graph()

    config = create_chat_config(
        page_session["thread_id"]
    )

    last_state = page_session[
        "last_state"
    ]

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

    if page_session["first_turn"]:
        graph_input = (
            create_initial_chat_state(
                user_message=user_message,
                batch_data=page_session[
                    "batch_data"
                ],
                max_loop_count=page_session[
                    "max_loop_count"
                ],
            )
        )
    else:
        graph_input = (
            create_follow_up_input(
                user_message=user_message
            )
        )

    with st.spinner(
        "正在分析并调用所需工具……"
    ):
        result = graph.invoke(
            graph_input,
            config=config,
        )

    answer = (
        get_latest_ai_text(result)
        or "本轮没有生成文字回答。"
    )

    new_trace = get_new_items(
        result,
        "tool_trace",
        previous_trace_count,
    )

    new_warnings = get_new_items(
        result,
        "warnings",
        previous_warning_count,
    )

    new_errors = get_new_items(
        result,
        "errors",
        previous_error_count,
    )

    page_session[
        "turn_records"
    ].append(
        {
            "turn_number": (
                len(
                    page_session[
                        "turn_records"
                    ]
                )
                + 1
            ),
            "user_message": (
                user_message
            ),
            "assistant_message": (
                answer
            ),
            "status": result.get(
                "status"
            ),
            "new_tool_trace": (
                new_trace
            ),
            "new_warnings": (
                new_warnings
            ),
            "new_errors": (
                new_errors
            ),
        }
    )

    page_session[
        "first_turn"
    ] = False

    page_session[
        "last_state"
    ] = result

    st.session_state.page_session = (
        page_session
    )

    st.rerun()


def main() -> None:
    """Streamlit页面主函数。"""

    initialize_state()

    st.title(
        "FeO烧结机理多轮问答Agent"
    )

    st.caption(
        "加权KNN案例预测、机理规则、"
        "RAG文献检索与DeepSeek问答"
    )

    try:
        dataframe = (
            load_page_dataframe()
        )
    except Exception as exc:
        st.error(
            "历史数据加载失败："
            f"{type(exc).__name__}: {exc}"
        )
        st.stop()

    (
        source_mode,
        max_loop_count,
    ) = render_sidebar(
        dataframe
    )

    page_session = (
        st.session_state.page_session
    )

    # 尚未创建批次会话时，
    # 根据用户选择显示相应的数据入口
    if not page_session:
        if source_mode == (
            "页面填写新批次"
        ):
            render_direct_batch_form(
                dataframe=dataframe,
                max_loop_count=(
                    max_loop_count
                ),
            )

        elif source_mode == (
            "聊天输入新批次"
        ):
            render_chat_batch_intake(
                max_loop_count=(
                    max_loop_count
                )
            )

        elif source_mode == (
            "上传新增批次"
        ):
            st.warning(
                "请在左侧上传CSV，"
                "选择数据行并点击"
                "“校验新增批次并新建会话”。"
            )

        else:
            st.warning(
                "请在左侧选择历史数据行，"
                "然后点击"
                "“加载历史批次并新建会话”。"
            )

        st.stop()

    last_state = page_session.get(
        "last_state",
        {},
    )

    status = last_state.get(
        "status",
        "ready",
    )

    col1, col2, col3, col4 = (
        st.columns(4)
    )

    col1.metric(
        "当前批次",
        page_session["batch_id"],
    )

    col2.metric(
        "对话轮数",
        len(
            page_session[
                "turn_records"
            ]
        ),
    )

    col3.metric(
        "当前状态",
        status,
    )

    col4.metric(
        "工具结果数",
        len(
            last_state.get(
                "tool_results",
                {},
            )
        ),
    )

    (
        tab_chat,
        tab_batch,
        tab_sources,
        tab_state,
    ) = st.tabs(
        [
            "问答",
            "批次数据",
            "文献证据",
            "运行状态",
        ]
    )

    with tab_chat:
        render_conversation(
            page_session
        )

        prompt = st.chat_input(
            "请输入关于当前烧结批次的问题"
        )

        if (
            prompt
            and prompt.strip()
        ):
            try:
                run_question(
                    prompt.strip()
                )
            except Exception as exc:
                st.error(
                    "问答执行失败："
                    f"{type(exc).__name__}: "
                    f"{exc}"
                )

    with tab_batch:
        st.subheader(
            "当前Agent输入"
        )

        st.caption(
            "下列数据不包含真实FeO目标值。"
        )

        st.json(
            page_session[
                "batch_data"
            ],
            expanded=False,
        )

        st.subheader(
            "图外评价信息"
        )

        st.write(
            "真实FeO：",
            (
                page_session[
                    "actual_feo"
                ]
                if page_session[
                    "actual_feo"
                ]
                is not None
                else "新增批次未提供"
            ),
        )

    with tab_sources:
        sources = (
            extract_evidence_sources(
                last_state.get(
                    "tool_results",
                    {},
                )
            )
        )

        render_sources(sources)

    with tab_state:
        st.write(
            "thread_id：",
            page_session[
                "thread_id"
            ],
        )

        st.write(
            "数据来源：",
            page_session.get(
                "source_type",
                "unknown",
            ),
        )

        st.write(
            "status：",
            last_state.get(
                "status",
                "ready",
            ),
        )

        st.write(
            "loop_count：",
            last_state.get(
                "loop_count",
                0,
            ),
        )

        st.write(
            "warnings：",
            last_state.get(
                "warnings",
                [],
            ),
        )

        st.write(
            "errors：",
            last_state.get(
                "errors",
                [],
            ),
        )

        st.write(
            "tool_trace："
        )

        st.json(
            last_state.get(
                "tool_trace",
                [],
            ),
            expanded=False,
        )


if __name__ == "__main__":
    main()