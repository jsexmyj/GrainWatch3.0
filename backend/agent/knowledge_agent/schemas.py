from typing import Any, Literal

from pydantic import BaseModel, Field

from backend.agent.base_schemas import BaseAgentEvidence, BaseTask, ResearchPeriod


class PolicyAgentTask(BaseTask):
    """主智能体委托给政策子智能体的分析任务。"""

    agent_name: Literal["policy_agent"] = Field(
        default="policy_agent", description="接收本次委托的空间子智能体名称。"
    )
    analysis_scope: dict[str, Any] = Field(
        default_factory=dict,
        description="允许检索的政策来源范围,如网络，通知，政策文件",
    )
    jurisdiction: str | None = Field(default=None, description="政策适用地域或行政层级")
    expected_outputs: list[str] = Field(
        default_factory=list,
        description="预期交付结果，用于检查证据完整性",
    )
    research_period: ResearchPeriod | None = Field(
        default=None, description="需要判断政策效力的基准日期"
    )
    warnings: list[str] = Field(
        default_factory=list, description="影响结果或未经确认的告警"
    )


class PolicyItem(BaseModel):
    """政策原文及其适用信息。"""

    evidence_id: str = Field(description="证据唯一标识")
    document_id: str = Field(description="政策文件在知识库中的稳定标识")
    document_title: str = Field(description="政策文件名称")
    issuing_authority: str | None = Field(default=None, description="发文机关")
    provision: str = Field(description="对应的条、款、项或其他定位信息")
    content: str = Field(description="与当前任务相关的政策原文")
    jurisdiction: str | None = Field(
        default=None, description="政策适用的地域或行政层级（行政代码）"
    )
    effective_status: Literal["effective", "expired", "unknown"] = "unknown"
    period: ResearchPeriod | None = Field(default=None, description="政策有效期")
    source_url: str | None = None


class PolicyAgentEvidence(BaseAgentEvidence):
    """政策子智能体产生的结果。"""

    source_agent: Literal["policy_agent"] = Field(
        default="policy_agent", description="生成证据的政策子智能体名称。"
    )
    evidence_items: list[PolicyItem] = Field(
        default_factory=list, description="筛选后可供监管决策使用的政策依据"
    )
    facts: list[str] = Field(
        default_factory=list,
        description="可被 Supervisor 复核的政策事实或适用性判断。",
    )
    warnings: list[str] = Field(
        default_factory=list, description="影响结果解释或适用范围的告警。"
    )
    errors: list[str] = Field(
        default_factory=list, description="导致任务失败或仅部分完成的错误信息。"
    )
