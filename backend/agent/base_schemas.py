from datetime import date
from typing import Any, Literal, Mapping, Optional

from pydantic import BaseModel, Field, model_validator


class ResearchPeriod(BaseModel):
    """空间分析所覆盖的数据时间范围，允许仅指定一端。"""

    start: date | None = Field(default=None, description="研究时段的起始日期，含当天。")
    end: date | None = Field(default=None, description="研究时段的结束日期，含当天。")

    @model_validator(mode="after")
    def validate_dates(self) -> "ResearchPeriod":
        if self.start and self.end and self.start > self.end:
            raise ValueError("研究起始日期不能晚于结束日期。")
        return self


class SpatialCoverage(BaseModel):
    """数据实际覆盖范围，用于后续跨证据核验。"""

    bbox: list[float] | None = Field(
        default=None,
        description="覆盖范围边界框 [minx, miny, maxx, maxy]。",
    )
    admin_codes: list[str] = Field(
        default_factory=list,
        description="覆盖范围对应的行政区划代码。",
    )

    @model_validator(mode="after")
    def validate_bbox(self) -> "SpatialCoverage":
        if self.bbox is not None and len(self.bbox) != 4:
            raise ValueError("bbox 必须是 [minx, miny, maxx, maxy] 四元组。")
        return self


def build_spatial_coverage_from_scope(
    analysis_scope: Mapping[str, Any] | None,
) -> SpatialCoverage | None:
    """从任务范围中提取最小可用的覆盖信息。"""
    if not analysis_scope:
        return None

    payload: dict[str, Any] = {}
    bbox = analysis_scope.get("bbox")
    if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        payload["bbox"] = [float(item) for item in bbox]

    raw_codes = (
        analysis_scope.get("admin_codes")
        or analysis_scope.get("admin_code")
        or analysis_scope.get("research_admin_codes")
        or analysis_scope.get("research_admin_code")
    )
    if isinstance(raw_codes, str):
        code = raw_codes.strip()
        if code:
            payload["admin_codes"] = [code]
    elif isinstance(raw_codes, (list, tuple, set)):
        codes = [str(code).strip() for code in raw_codes if str(code).strip()]
        if codes:
            payload["admin_codes"] = codes

    if not payload:
        return None
    return SpatialCoverage.model_validate(payload)


class DataRef(BaseModel):
    """Agent 与 Skill 之间传递的抽象输入数据引用。"""

    data_id: str = Field(
        ..., description="数据的稳定标识，如图层 ID、文件 ID 或结果 ID。"
    )
    data_type: str = Field(
        ..., description="数据类型，如 vector、raster、table、feature_collection。"
    )
    data_path: str = Field(description="数据的相对路径")
    data_name: str = Field(description="数据的名称")
    data_period: ResearchPeriod | None = Field(
        default=None, description="数据实际覆盖的时间范围。"
    )
    spatial_coverage: SpatialCoverage | None = Field(
        default=None,
        description="数据实际覆盖区域，包含 bbox 和行政区划代码。",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="坐标系、字段说明、时间范围等附加信息。"
    )


class BaseTask(BaseModel):
    """
    Agent 或 Skill 执行任务的基础数据结构。

    Task 描述任务目标与约束，不保存执行过程中的中间状态。
    """

    task_id: str = Field(description="任务唯一标识，用于追踪一次完整的任务执行过程")
    objective: str = Field(description="任务目标")
    task_context: dict[str, Any] = Field(
        default_factory=dict,
        description="执行任务所需的外部上下文，例如用户提供的条件、业务背景或上游任务信息",
    )
    input_refs: Optional[list[DataRef]] = Field(
        default_factory=list, description="用户提供的输入数据引用"
    )
    constraints: Optional[dict[str, Any]] = Field(
        default_factory=dict, description="任务执行过程中需要遵守的约束条件"
    )


class BaseSkillTask(BaseTask):
    """
    Skill 所需的输入任务，子Agent发送给skill的任务。

    Skill 输入任务与 Agent 任务类似，
    但 Skill 输入任务不包含任务执行过程中所使用的工具。
    """

    skill_name: str = Field(description="目标 Skill 名称，例如 spatial_skill")
    parent_agent_task_id: str = Field(description="所属 AgentTask 的 task_id")
    allowed_tools: Optional[list[str]] = Field(
        default_factory=list,
        description="该 Skill 本次允许调用的工具名称；为空表示由 Skill 自行决定",
    )
    required_evidence: list[str] = Field(
        default_factory=list,
        description="Skill 必须产出的事实类型，例如 intersects、area、count、risk_level",
    )


class BaseAgentEvidence(BaseModel):
    """子 Agent 汇总多个 SkillEvidence 后交给主 Agent 的证据包。"""

    task_id: str = Field(description="当前 Agent 所属任务的唯一标识")
    source_agent: str = Field(description="产生证据的子 Agent 名称")
    status: Literal["success", "partial", "failed"] = Field(
        description="Agent 执行状态"
    )
    # summary: str = Field(description="当前 Agent 对执行结果的简要概括")
    facts: list[str] = Field(
        default_factory=list, description="当前 Agent 产生的关键事实"
    )
    errors: list[str] = Field(default_factory=list)
