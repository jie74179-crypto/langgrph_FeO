"""
FeO案例预测模块的字段配置。

当前文件先记录原始数据结构。
MODEL_FEATURE_COLUMNS将在完成数据审计后确定。
"""


# 预测目标
TARGET_COLUMN = "FeO_value"


# 原始数据中的行序号
ROW_ID_COLUMN = "Frame_index"


# 当前数据中的时间字段
TIME_COLUMN = "jiwei_time"


# 原始CSV应当包含的过程变量
PROCESS_COLUMNS = (
    "temp_huan1",

    "temp_24#bellow_sul",
    "temp_23#bellow_sul",
    "temp_22#bellow_sul",
    "temp_21#bellow_sul",
    "temp_20#bellow_sul",

    "temp_24#bellow_nor",
    "temp_23#bellow_nor",
    "temp_22#bellow_nor",
    "temp_21#bellow_nor",
    "temp_20#bellow_nor",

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
    "meifen",
    "shengshihui",
    "fankuang",
    "qingshao",
)


# 完整预期字段
EXPECTED_COLUMNS = (
    ROW_ID_COLUMN,
    TARGET_COLUMN,
    TIME_COLUMN,
    *PROCESS_COLUMNS,
)


# 明确不能作为KNN输入的字段
FORBIDDEN_MODEL_COLUMNS = (
    TARGET_COLUMN,
    ROW_ID_COLUMN,
    TIME_COLUMN,
)


# 字段语义尚未完全核验
#
# 这些字段暂时保留在审计范围内。
# 最终是否进入模型，要结合采集字典和数据质量决定。
UNVERIFIED_SEMANTIC_COLUMNS = (
    "temp_huan1",
    "hun2_water",
    "hun2_waterq",
    "hun1_water",
    "zhonghe",
    "meifen",
    "qingshao",
)


# 当前已经确认的关键配料字段
CONFIRMED_RATIO_COLUMNS = (
    "jiaofen",
    "shengshihui",
    "fankuang",
)


# 审计结束后再填写。
# 此时保持为空，防止提前锁定错误特征。
# =========================================================
# 加权KNN模型配置
# =========================================================

# KNN实际使用的输入特征。
#
# meifen暂不加入：
# 1. 该字段语义尚未核验；
# 2. 当前SinterBatchInput中没有meifen；
# 3. 加入后会造成训练接口和在线预测接口不一致。
MODEL_FEATURE_COLUMNS = (
    "temp_huan1",

    "temp_24#bellow_sul",
    "temp_23#bellow_sul",
    "temp_22#bellow_sul",
    "temp_21#bellow_sul",
    "temp_20#bellow_sul",

    "temp_24#bellow_nor",
    "temp_23#bellow_nor",
    "temp_22#bellow_nor",
    "temp_21#bellow_nor",
    "temp_20#bellow_nor",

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


# 近邻数量
KNN_K = 5


# 最后10%的数据作为测试集
TEST_RATIO = 0.10


# 防止距离为0时发生除零错误
DISTANCE_EPSILON = 1e-12


# 特征权重。
#
# 当前统一设置为1.0，表示标准化后各变量贡献相同。
# 先完成完整框架，后续再根据机理知识或实验结果修改。
#
# 例如后续如果希望提高焦粉变量在距离中的作用，可以写：
# "jiaofen": 2.0
FEATURE_WEIGHTS = {
    feature_name: 1.0
    for feature_name in MODEL_FEATURE_COLUMNS
}