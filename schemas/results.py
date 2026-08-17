from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

class NeighborCase(BaseModel):
    """加权KNN返回的一条相似历史案例。"""

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
    )

    case_id: str = Field(
        description="历史案例编号",
    )
    distance: float = Field(
        ge=0,
        description="标准化特征空间中的案例距离",
    )
    weight: float = Field(
        ge=0,
        description="该案例参与最终预测的距离权重",
    )
    feo_value: float = Field(
        description="该历史案例的真实FeO化验值",
    )


class PredictionResult(BaseModel):
    """案例预测节点输出。"""

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
    )

    predicted_feo: float = Field(
        description="加权KNN预测得到的FeO",
    )
    k: int = Field(
        ge=1,
        description="实际使用的近邻数量",
    )
    neighbors: list[NeighborCase] = Field(
        default_factory=list,
        description="参与预测的相似历史案例",
    )
    neighbor_feo_std: float | None = Field(
        default=None,
        ge=0,
        description="近邻案例FeO值的标准差",
    )
    mean_neighbor_distance: float | None = Field(
        default=None,
        ge=0,
        description="近邻案例的平均距离",
    )
    out_of_distribution: bool = Field(
        default=False,
        description="当前样本是否明显超出历史数据分布",
    )
    missing_features: list[str] = Field(
        default_factory=list,
        description="预测时缺失的模型输入字段",
    )


class RuleConditionResult(BaseModel):
    """一条规则内部的单个判断条件。"""

    model_config = ConfigDict(extra="forbid")

    variable: str = Field(
        description="参与判断的变量名称",
    )
    operator: str = Field(
        description="比较运算符",
    )
    threshold: float | None = Field(
        default=None,
        description="当前规则阈值",
    )
    observed_value: float | None = Field(
        default=None,
        description="当前批次观测值",
    )
    passed: bool | None = Field(
        default=None,
        description="True表示满足规则条件，None表示无法判断",
    )
    message: str = Field(
        default="",
        description="条件判断说明",
    )


class RuleResult(BaseModel):
    """一条机理规则的判断结果。"""

    model_config = ConfigDict(extra="forbid")

    rule_id: str = Field(
        description="规则编号，例如M003",
    )
    rule_name: str = Field(
        description="规则名称",
    )
    status: Literal[
        "normal",
        "warning",
        "critical",
        "unknown",
    ]
    mechanism_topic: str = Field(
        description="用于后续文献检索的机理主题",
    )
    conditions: list[RuleConditionResult] = Field(
        default_factory=list,
    )
    observed_values: dict[str, float | None] = Field(
        default_factory=dict,
    )
    message: str = Field(
        default="",
    )


class RetrievedEvidence(BaseModel):
    """RAG检索返回的一条文献证据。"""

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
    )

    source_id: str
    title: str
    doi: str
    rule_ids: list[str] = Field(default_factory=list)
    topic: str
    page: int | None = Field(default=None, ge=1)
    section: str | None = None
    content: str
    similarity_score: float | None = Field(
        default=None,
        description="向量检索相似度",
    )
    evidence_type: str | None = None
    applicability_limit: str | None = None


class ConfidenceResult(BaseModel):
    """由程序计算的可信度结果。"""

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
    )

    score: float = Field(
        ge=0,
        le=1,
        description="综合可信度，范围为0至1",
    )
    level: Literal["low", "medium", "high"]
    data_completeness: float = Field(ge=0, le=1)
    case_similarity: float | None = Field(default=None, ge=0, le=1)
    rule_coverage: float | None = Field(default=None, ge=0, le=1)
    evidence_coverage: float | None = Field(default=None, ge=0, le=1)
    reasons: list[str] = Field(default_factory=list)


class FinalReport(BaseModel):
    """智能体最终返回结果。"""

    model_config = ConfigDict(extra="forbid")

    status: Literal[
        "success",
        "warning",
        "error",
    ]
    intent: Literal[
        "prediction",
        "rule_check",
        "mechanism_query",
        "comprehensive_analysis",
        "invalid",
    ]
    summary: str
    prediction: PredictionResult | None = None
    rules: list[RuleResult] = Field(default_factory=list)
    evidence: list[RetrievedEvidence] = Field(default_factory=list)
    confidence: ConfidenceResult | None = None
    observed_facts: list[str] = Field(default_factory=list)
    mechanism_analysis: list[str] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)

class MechanismEvidence(BaseModel):
    rank: int
    content: str
    distance: float

    source_id: str
    source_title: str | None = None
    page: int | None = None

    rule_ids: list[str] = Field(default_factory=list)
    mechanism_topic: str | None = None


class MechanismRetrievalResult(BaseModel):
    query: str
    rule_id: str | None = None
    requested_k: int
    retrieved_count: int
    evidences: list[MechanismEvidence] = Field(default_factory=list)
class ConfidenceResult(BaseModel):
    heuristic_score: float = Field(
        ge=0.0,
        le=1.0,
    )

    level: Literal[
        "high",
        "medium",
        "low",
    ]

    prediction_reliability: float = Field(
        ge=0.0,
        le=1.0,
    )

    mechanism_coverage: float = Field(
        ge=0.0,
        le=1.0,
    )

    rule_completeness: float = Field(
        ge=0.0,
        le=1.0,
    )

    logical_consistency: Literal[
        "supported_by_retrieved_evidence",
        "partially_supported",
        "insufficient_evidence",
        "no_conflict_detected",
        "indeterminate",
    ]

    covered_rule_ids: list[str] = Field(
        default_factory=list,
    )

    uncovered_rule_ids: list[str] = Field(
        default_factory=list,
    )

    reasons: list[str] = Field(
        default_factory=list,
    )

    limitations: list[str] = Field(
        default_factory=list,
    )