from __future__ import annotations

from datetime import datetime
from typing import Any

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
from scripts.run_agent_demo import (
    load_demo_dataframe,
)


st.set_page_config(
    page_title="FeO烧结机理问答Agent",
    page_icon="🔬",
    layout="wide",
)


@st.cache_data(
    show_spinner=False
)
def load_page_dataframe():
    """读取并缓存历史数据。"""

    return load_demo_dataframe()


@st.cache_resource(
    show_spinner=False
)
def load_chat_graph():
    """复用问答图和MemorySaver。"""

    return get_chat_graph()


def new_thread_id() -> str:
    """创建页面会话ID。"""

    return (
        "web_"
        + datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )
    )


def initialize_state() -> None:
    """初始化Streamlit页面状态。"""

    st.session_state.setdefault(
        "page_session",
        None,
    )


def render_tool_trace(
    trace: list[Any],
) -> None:
    """展示本轮工具调用记录。"""

    if not trace:
        return

    with st.expander(
        "本轮工具调用",
        expanded=False,
    ):
        for item in trace:
            if isinstance(
                item,
                dict,
            ):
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
                st.write(
                    f"- {item}"
                )


def render_sources(
    sources: list[dict[str, Any]],
) -> None:
    """展示RAG返回的文献来源。"""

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
        distance = source.get(
            "distance"
        )

        label = (
            f"{index}. {rule_id} · "
            f"{title} · {source_id}"
        )

        with st.expander(
            label,
            expanded=False,
        ):
            st.write(
                "页码："
                + (
                    str(page)
                    if page is not None
                    else "未提供"
                )
            )

            st.write(
                "向量距离："
                + (
                    f"{float(distance):.4f}"
                    if distance is not None
                    else "未提供"
                )
            )

            content = str(
                source.get(
                    "content",
                    "",
                )
            ).strip()

            st.write(
                content
                if content
                else "没有返回文献正文。"
            )


def render_sidebar(
    dataframe,
) -> None:
    """展示批次选择和会话信息。"""

    st.sidebar.header(
        "批次与会话"
    )

    row_count = len(dataframe)

    split_index = int(
        row_count
        * (1.0 - TEST_RATIO)
    )

    selected_index = (
        st.sidebar.number_input(
            "历史数据行索引",
            min_value=0,
            max_value=row_count - 1,
            value=row_count - 1,
            step=1,
        )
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
        "加载批次并新建会话",
        type="primary",
        use_container_width=True,
    ):
        st.session_state.page_session = (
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

        st.rerun()

    page_session = (
        st.session_state.page_session
    )

    if not page_session:
        return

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
        "行索引：",
        page_session["row_index"],
    )

    st.sidebar.write(
        f"{TARGET_COLUMN}进入Agent输入：",
        TARGET_COLUMN
        in page_session["batch_data"],
    )

    st.sidebar.write(
        "真实FeO（仅评价）：",
        page_session["actual_feo"],
    )

    payload = build_download_payload(
        page_session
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


def render_conversation(
    page_session: dict[str, Any],
) -> None:
    """展示多轮问答记录。"""

    if not page_session[
        "turn_records"
    ]:
        st.info(
            "批次已加载。可以询问FeO预测、"
            "规则状态、机理证据、可信度"
            "或完整分析。"
        )

    for turn in page_session[
        "turn_records"
    ]:
        with st.chat_message(
            "user"
        ):
            st.markdown(
                turn["user_message"]
            )

        with st.chat_message(
            "assistant"
        ):
            st.markdown(
                turn[
                    "assistant_message"
                ]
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
    """提交一轮问题到问答图。"""

    page_session = (
        st.session_state.page_session
    )

    if not page_session:
        st.error(
            "请先在左侧加载批次并创建会话。"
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
                batch_data=(
                    page_session[
                        "batch_data"
                    ]
                ),
                max_loop_count=(
                    page_session[
                        "max_loop_count"
                    ]
                ),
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
        state=result,
        field_name="tool_trace",
        previous_count=(
            previous_trace_count
        ),
    )

    new_warnings = get_new_items(
        state=result,
        field_name="warnings",
        previous_count=(
            previous_warning_count
        ),
    )

    new_errors = get_new_items(
        state=result,
        field_name="errors",
        previous_count=(
            previous_error_count
        ),
    )

    page_session[
        "turn_records"
    ].append(
        {
            "turn_number": len(
                page_session[
                    "turn_records"
                ]
            ) + 1,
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

    render_sidebar(
        dataframe
    )

    page_session = (
        st.session_state.page_session
    )

    if not page_session:
        st.warning(
            "请先在左侧选择历史数据行，"
            "然后点击“加载批次并新建会话”。"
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
        "批次行索引",
        page_session["row_index"],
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

        if prompt and prompt.strip():
            try:
                run_question(
                    prompt.strip()
                )

            except Exception as exc:
                st.error(
                    "问答执行失败："
                    f"{type(exc).__name__}: {exc}"
                )

    with tab_batch:
        st.subheader(
            "当前Agent输入"
        )

        st.caption(
            "该数据不包含真实FeO目标值。"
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
            page_session[
                "actual_feo"
            ],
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

        render_sources(
            sources
        )

    with tab_state:
        st.write(
            "thread_id：",
            page_session[
                "thread_id"
            ],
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