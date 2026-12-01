"""空间子智能体的委托任务、技能计划、私有状态与返回证据。"""

from datetime import date
from graphlib import CycleError, TopologicalSorter
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from backend.agent.base_schemas import BaseAgentEvidence, BaseTask, DataRef


class ResearchPeriod(BaseModel):
    """空间分析所覆盖的数据时间范围，允许仅指定一端。"""

    start: date | None = Field(default=None, description="研究时段的起始日期，含当天。")
    end: date | None = Field(default=None, description="研究时段的结束日期，含当天。")

    @model_validator(mode="after")
    def validate_dates(self) -> "ResearchPeriod":
        if self.start and self.end and self.start > self.end:
            raise ValueError("研究起始日期不能晚于结束日期。")
        return self


class SpatialAgentTask(BaseTask):
    """主智能体委托给空间子智能体的分析任务。"""

    agent_name: Literal["spatial_agent"] = Field(
        default="spatial_agent", description="接收本次委托的空间子智能体名称。"
    )
    analysis_scope: dict[str, Any] = Field(
        default_factory=dict, description="研究区域，例如行政区名称、边界框及其坐标系。"
    )
    constraints: dict[str, Any] = Field(
        default_factory=dict,
        description="分析和数据使用约束，例如允许的数据源、分辨率和精度要求。",
    )
    expected_outputs: list[str] = Field(
        default_factory=list,
        description="主智能体期望收到的结果，例如相交图层或分区面积统计表。",
    )
    research_period: ResearchPeriod | None = Field(
        default=None, description="输入数据和分析结论应覆盖的研究时段。"
    )


class SkillStep(BaseModel):
    """计划中的一次技能调用。"""

    step_id: str = Field(min_length=1, description="计划内唯一的调用步骤标识。")
    skill_name: Literal["spatial_skill", "quantitative_skill"] = Field(description="本步骤要调用的技能名称。")
    objective: str = Field(min_length=1, description="本次技能调用要完成的具体目标。")
    required_evidence: list[str] = Field(
        default_factory=list, description="本步必须返回的结果字段、事实标签或产物名称。"
    )
    depends_on: list[str] = Field(
        default_factory=list,
        description="本步骤依赖的前置步骤标识，空列表表示可独立执行。",
    )


class SkillPlan(BaseModel):
    """空间子智能体为一次委托制定的技能调用计划。"""

    steps: list[SkillStep] = Field(
        min_length=1, description="完成任务所需的技能调用及其依赖关系。"
    )

    @model_validator(mode="after")
    def validate_dependencies(self) -> "SkillPlan":
        dependencies = {step.step_id: step.depends_on for step in self.steps}
        if len(dependencies) != len(self.steps):
            raise ValueError("计划中的步骤标识必须唯一。")
        for step_id, parents in dependencies.items():
            unknown = set(parents).difference(dependencies)
            if unknown:
                raise ValueError(
                    f"步骤 {step_id} 依赖未知步骤：{', '.join(sorted(unknown))}"
                )
        try:
            TopologicalSorter(dependencies).prepare()
        except CycleError as exc:
            raise ValueError("技能调用步骤之间存在循环依赖。") from exc
        return self


class SpatialAgentEvidence(BaseAgentEvidence):
    """空间子智能体汇总技能执行结果后返回主智能体的证据。"""

    source_agent: Literal["spatial_agent"] = Field(
        default="spatial_agent", description="生成证据的空间子智能体名称。"
    )
    status: Literal["success", "partial", "failed"] = Field(
        description="整体执行结果，分别表示成功、部分成功或失败。"
    )
    output_refs: list[DataRef] = Field(
        default_factory=list,
        description="可供主智能体复用的结果图层、栅格或统计表引用。",
    )
    warnings: list[str] = Field(
        default_factory=list, description="影响结果解释或适用范围的告警。"
    )
    errors: list[str] = Field(
        default_factory=list, description="导致任务失败或仅部分完成的错误信息。"
    )
