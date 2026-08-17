from __future__ import annotations

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)


# Python属性名称使用下划线。
# alias保存CSV中的原始字段名称。
PROCESS_FIELD_NAMES = (
    "temp_huan1",

    "temp_24_bellow_sul",
    "temp_23_bellow_sul",
    "temp_22_bellow_sul",
    "temp_21_bellow_sul",
    "temp_20_bellow_sul",

    "temp_24_bellow_nor",
    "temp_23_bellow_nor",
    "temp_22_bellow_nor",
    "temp_21_bellow_nor",
    "temp_20_bellow_nor",

    "prequency_fan_2",
    "prequency_fan_1",

    "pressure_flue_sul",
    "pressure_flue_nor",

    "temp_flue_sul",
    "temp_flue_nor",

    "v_shaojie",
    "thickness",

    "hun2_water",
    "hun2_waterq",
    "hun1_water",

    "zhonghe",
    "jiaofen",
    "shengshihui",
    "fankuang",
    "qingshao",
)


class SinterBatchInput(BaseModel):
    """
    一批烧结过程数据。

    当前所有过程字段均允许为空，因为：
    1. 机理问答可能只输入部分变量；
    2. 不同工具对必要字段的要求不同；
    3. 后续由预测节点和规则节点分别检查必要字段。
    """

    model_config = ConfigDict(
        # 禁止输入Schema中未定义的字段。
        # 这样可以防止FeO_value被误作为模型输入。
        extra="forbid",

        # 允许同时使用Python字段名和CSV原始字段名。
        populate_by_name=True,

        # 去除字符串前后的空格。
        str_strip_whitespace=True,

        # 禁止NaN、正无穷和负无穷。
        allow_inf_nan=False,
    )

    batch_id: str | None = Field(
        default=None,
        description="批次编号或本次分析编号",
    )

    # 环冷机相关温度
    temp_huan1: float | None = Field(
        default=None,
        description="原始字段temp_huan1，具体测点含义需与采集字典核对",
    )

    # 南侧20至24号风箱温度
    temp_24_bellow_sul: float | None = Field(
        default=None,
        alias="temp_24#bellow_sul",
        description="南侧24号风箱下部温度",
    )
    temp_23_bellow_sul: float | None = Field(
        default=None,
        alias="temp_23#bellow_sul",
        description="南侧23号风箱下部温度",
    )
    temp_22_bellow_sul: float | None = Field(
        default=None,
        alias="temp_22#bellow_sul",
        description="南侧22号风箱下部温度",
    )
    temp_21_bellow_sul: float | None = Field(
        default=None,
        alias="temp_21#bellow_sul",
        description="南侧21号风箱下部温度",
    )
    temp_20_bellow_sul: float | None = Field(
        default=None,
        alias="temp_20#bellow_sul",
        description="南侧20号风箱下部温度",
    )

    # 北侧20至24号风箱温度
    temp_24_bellow_nor: float | None = Field(
        default=None,
        alias="temp_24#bellow_nor",
        description="北侧24号风箱下部温度",
    )
    temp_23_bellow_nor: float | None = Field(
        default=None,
        alias="temp_23#bellow_nor",
        description="北侧23号风箱下部温度",
    )
    temp_22_bellow_nor: float | None = Field(
        default=None,
        alias="temp_22#bellow_nor",
        description="北侧22号风箱下部温度",
    )
    temp_21_bellow_nor: float | None = Field(
        default=None,
        alias="temp_21#bellow_nor",
        description="北侧21号风箱下部温度",
    )
    temp_20_bellow_nor: float | None = Field(
        default=None,
        alias="temp_20#bellow_nor",
        description="北侧20号风箱下部温度",
    )

    # 主抽风机
    prequency_fan_2: float | None = Field(
        default=None,
        description="2号风机频率，保留原数据拼写prequency",
    )
    prequency_fan_1: float | None = Field(
        default=None,
        description="1号风机频率，保留原数据拼写prequency",
    )

    # 南北烟道压力
    pressure_flue_sul: float | None = Field(
        default=None,
        description="南侧烟道压力",
    )
    pressure_flue_nor: float | None = Field(
        default=None,
        description="北侧烟道压力",
    )

    # 南北烟道温度
    temp_flue_sul: float | None = Field(
        default=None,
        description="南侧烟道温度",
    )
    temp_flue_nor: float | None = Field(
        default=None,
        description="北侧烟道温度",
    )

    # 烧结机运行参数
    v_shaojie: float | None = Field(
        default=None,
        description="烧结机速度",
    )
    thickness: float | None = Field(
        default=None,
        description="烧结料层厚度",
    )

    # 水分相关字段
    hun2_water: float | None = Field(
        default=None,
        description="原始字段hun2_water，准确含义和单位待采集字典核验",
    )
    hun2_waterq: float | None = Field(
        default=None,
        description="原始字段hun2_waterq，准确含义和单位待采集字典核验",
    )
    hun1_water: float | None = Field(
        default=None,
        description="原始字段hun1_water，准确含义和单位待采集字典核验",
    )

    # 配料相关字段
    zhonghe: float | None = Field(
        default=None,
        description="原始字段zhonghe，准确物理含义待核验",
    )
    jiaofen: float | None = Field(
        default=None,
        description="焦粉比例",
    )
    shengshihui: float | None = Field(
        default=None,
        description="生石灰比例",
    )
    fankuang: float | None = Field(
        default=None,
        description="返矿比例",
    )
    qingshao: float | None = Field(
        default=None,
        description="原始字段qingshao，准确物理含义待核验",
    )

    @model_validator(mode="after")
    def validate_at_least_one_process_value(self) -> "SinterBatchInput":
        """
        至少需要提供一个过程变量。

        这里没有要求所有变量都存在。
        不同工具需要的字段将在相应节点中继续检查。
        """
        has_value = any(
            getattr(self, field_name) is not None
            for field_name in PROCESS_FIELD_NAMES
        )

        if not has_value:
            raise ValueError("至少需要提供一个烧结过程变量")

        return self

    def available_process_fields(self) -> list[str]:
        """返回当前批次中实际提供的过程字段。"""
        return [
            field_name
            for field_name in PROCESS_FIELD_NAMES
            if getattr(self, field_name) is not None
        ]

    def missing_process_fields(self) -> list[str]:
        """返回当前批次中缺失的过程字段。"""
        return [
            field_name
            for field_name in PROCESS_FIELD_NAMES
            if getattr(self, field_name) is None
        ]

    def to_original_column_dict(self) -> dict:
        """
        按原始CSV列名输出字典。

        例如：
        temp_24_bellow_sul
        会输出成：
        temp_24#bellow_sul
        """
        return self.model_dump(
            by_alias=True,
            exclude_none=True,
        )


class AgentRequest(BaseModel):
    """LangGraph接收的一次用户请求。"""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    user_query: str = Field(
        min_length=2,
        description="用户提出的预测、规则检查或机理分析问题",
    )

    batch_data: SinterBatchInput | None = Field(
        default=None,
        description="用户提供的烧结批次过程数据",
    )